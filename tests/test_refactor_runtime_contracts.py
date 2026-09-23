"""The reserved runtime boundary never fabricates measurements."""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tilesight_for_tilelang.contracts.identity.workload import (
    build_measurement_evidence_identity,
    build_stable_workload_identity,
)
from tilesight_for_tilelang.contracts.runtime.cupti import CuptiKernelStatistics
from tilesight_for_tilelang.contracts.runtime.requests import RuntimeRequest
from tilesight_for_tilelang.contracts.runtime.results import RuntimeResult
from tilesight_for_tilelang.report.adapters.runtime import build_runtime_report_view
from tilesight_for_tilelang.runtime import NotImplementedRuntime, Runtime


def request():
    identity = build_stable_workload_identity(
        kernel_class="tests.runtime.ExampleKernel", test_id="case.example",
        resolved_specialization={"n": 64}, kernel_config={"threads": 128},
        call_arguments={"positional": [], "keyword": {}},
        semantic_entry_identity={
            "provider_status": "single", "concrete_specialization_status": "complete",
            "entry_id": "tke1:" + "a" * 64,
            "concrete_specialization_id": "tks1:" + "b" * 64,
        },
        gpu_architecture="sm_90a", gpu_device_class="H200",
        model_input_values={"n": 64},
    )
    return RuntimeRequest(
        request_id="request.example", identity=identity, case_id="case.example",
        capture_id="capture.example", input_artifacts=("inputs/example.json",),
        device={"architecture": "sm_90a", "device_class": "H200"},
        timing_scope="kernel_body", warmup=3, repeats=2,
        capture_config={"method": "cupti_activity", "cache_policy": "recorded"},
    )


def complete_result(req=None):
    req = request() if req is None else req
    stats = CuptiKernelStatistics(
        kernel_name="main_kernel", instances=2, mean_s=0.002, median_s=0.002,
        p10_s=0.0012, p90_s=0.0028, minimum_s=0.001, maximum_s=0.003,
        standard_deviation_s=0.001, durations_s=(0.001, 0.003),
        launch_signature=(("Grid X", "1"), ("Block X", "128")),
    )
    measurement = build_measurement_evidence_identity(
        stable_workload_identity_digest=req.identity["identity_digest"],
        compiled_kernel_identity={
            "exact_lowered_symbol": stats.kernel_name, "compiled_artifact_digest": "c" * 64,
        },
        launch_signature=stats.launch_signature, gpu_uuid="GPU-example",
        measurement_contract={"warmup": req.warmup, "repeats": req.repeats},
        run_digest="d" * 64,
    )
    return RuntimeResult(
        request_id=req.request_id, request_digest=req.digest, identity=req.identity,
        case_id=req.case_id, capture_id=req.capture_id, status="complete",
        timing_scope=req.timing_scope,
        environment={
            "device": {"architecture": "sm_90a", "device_class": "H200", "uuid": "GPU-example"},
            "clocks": None, "software": {"capture_tool": "fixture"},
        },
        measurement_method="cupti_activity", statistics_method="trace-statistics/v1",
        statistics=stats, session_id="session.example", artifacts=("capture/trace.csv",),
        correlation_evidence={"measurement_identity": measurement},
    )


class RuntimeContractTest(unittest.TestCase):
    def test_placeholder_only_reports_not_run(self):
        req = request()
        runtime = NotImplementedRuntime()
        self.assertIsInstance(runtime, Runtime)
        result = runtime.run(req)
        result.require_request(req)
        self.assertEqual(result.status, "not_run")
        self.assertEqual(result.reason, "runtime_not_implemented")
        self.assertIsNone(result.statistics)
        self.assertIsNone(result.session_id)
        self.assertIsNone(result.measurement_method)
        self.assertEqual(dict(result.environment), {})
        self.assertEqual(result.artifacts, ())
        self.assertEqual(RuntimeResult.from_payload(json.loads(json.dumps(result.payload()))), result)

    def test_request_json_roundtrip_owns_its_input_and_keeps_stable_identity(self):
        req = request()
        payload = req.payload()
        decoded = RuntimeRequest.from_payload(json.loads(json.dumps(payload)))
        payload["capture_config"]["method"] = "changed"
        self.assertEqual(decoded, req)
        self.assertEqual(decoded.digest, req.digest)
        self.assertEqual(decoded.identity["identity_digest"], req.identity["identity_digest"])
        self.assertEqual(decoded.capture_config["method"], "cupti_activity")

    def test_bad_request_values_and_live_objects_are_rejected(self):
        req = request()
        for changes in (
            {"repeats": 0}, {"warmup": True}, {"timing_scope": "phase"},
            {"capture_config": {"live": object()}},
            {"device": {"architecture": "other", "device_class": "H200"}},
        ):
            with self.subTest(changes=changes), self.assertRaises((TypeError, ValueError)):
                replace(req, **changes)
        corrupted = req.payload()
        corrupted["identity"]["kernel_class"] = "another.Kernel"
        with self.assertRaisesRegex(ValueError, "digest"):
            RuntimeRequest.from_payload(corrupted)

    def test_unknown_payload_fields_and_versions_are_rejected(self):
        for value, owner in ((request().payload(), RuntimeRequest), (complete_result().payload(), RuntimeResult)):
            with self.subTest(owner=owner), self.assertRaises(ValueError):
                owner.from_payload({**value, "schema_version": "future/v99"})
            with self.subTest(owner=owner), self.assertRaises(ValueError):
                owner.from_payload({**value, "unknown": None})

    def test_complete_roundtrip_preserves_all_eleven_cupti_fields(self):
        req = request()
        result = complete_result(req)
        result.require_request(req)
        decoded = RuntimeResult.from_payload(json.loads(json.dumps(result.payload())))
        self.assertEqual(decoded, result)
        self.assertIs(type(decoded.statistics), CuptiKernelStatistics)
        self.assertEqual(decoded.payload()["statistics"], result.payload()["statistics"])

    def test_noncomplete_results_have_reasons_and_no_measurements(self):
        stopped = NotImplementedRuntime().run(request())
        for status in ("failed", "unsupported"):
            value = replace(stopped, status=status, reason="capture_unavailable")
            self.assertIsNone(value.statistics)
            with self.assertRaises(ValueError):
                replace(value, reason=None)
        with self.assertRaisesRegex(ValueError, "cannot claim measurements"):
            replace(stopped, statistics=complete_result().statistics)
        with self.assertRaisesRegex(ValueError, "capture session"):
            replace(stopped, session_id="invented")

    def test_complete_requires_sample_evidence_and_cupti_scope(self):
        result = complete_result()
        for changes in (
            {"artifacts": ()}, {"session_id": None}, {"timing_scope": "wall_time"},
            {"correlation_evidence": {}}, {"environment": {}},
            {"statistics": replace(result.statistics, instances=3)},
            {"statistics": replace(result.statistics, durations_s=(0.001, 0.0))},
        ):
            with self.subTest(changes=changes), self.assertRaises((TypeError, ValueError)):
                replace(result, **changes)

    def test_complete_identity_and_request_pairing_are_checked(self):
        req = request()
        result = complete_result(req)
        with self.assertRaisesRegex(ValueError, "different request"):
            result.require_request(replace(req, capture_id="another-capture"))
        with self.assertRaisesRegex(ValueError, "differs from requested repeats"):
            changed = replace(req, repeats=3)
            replace(result, request_digest=changed.digest).require_request(changed)
        with self.assertRaisesRegex(ValueError, "measurement evidence differs"):
            replace(result, statistics=replace(result.statistics, kernel_name="other_kernel"))
        with self.assertRaisesRegex(ValueError, "UUID"):
            pinned = replace(req, device={**dict(req.device), "uuid": "GPU-other"})
            replace(result, request_digest=pinned.digest).require_request(pinned)

    def test_report_maps_original_samples_statistics_and_identity_without_timeline(self):
        result = complete_result()
        view = build_runtime_report_view(result.payload())
        tables = {table.name: table for table in view.tables}
        summary = dict(tables["summary"].rows)
        self.assertEqual(summary["stable_workload_identity_digest"], result.identity["identity_digest"])
        self.assertEqual(summary["timing_scope"], "kernel_body")
        self.assertEqual(summary["result_kind"], "runtime")
        stats = dict(zip(tables["runtime_statistics"].columns, tables["runtime_statistics"].rows[0]))
        self.assertEqual(stats, result.payload()["statistics"])
        self.assertEqual(tuple(row[4] for row in tables["runtime_samples"].rows), result.statistics.durations_s)
        self.assertEqual(view.timeline, ())

    def test_not_run_report_never_supplies_zero_samples_or_statistics(self):
        view = build_runtime_report_view(NotImplementedRuntime().run(request()))
        tables = {table.name: table for table in view.tables}
        self.assertEqual(view.overall_status, "not_run")
        self.assertEqual(tables["runtime_statistics"].rows, ())
        self.assertEqual(tables["runtime_samples"].rows, ())
        self.assertEqual(dict(tables["summary"].rows)["reason"], "runtime_not_implemented")

    def test_public_html_and_csv_render_not_run_and_complete_evidence(self):
        import csv
        from tempfile import TemporaryDirectory
        from tilesight_for_tilelang.report import render_report_html, render_report_tables

        with TemporaryDirectory(prefix="tilesight-runtime-report-") as directory:
            for result in (NotImplementedRuntime().run(request()), complete_result()):
                with self.subTest(status=result.status):
                    root = Path(directory) / result.status
                    html = render_report_html(result.payload(), root.with_suffix(".html"))
                    tables = render_report_tables(result.payload(), root)
                    page = html.read_text(encoding="utf-8")
                    self.assertIn("Measured evidence", page)
                    self.assertIn("<html lang='en'>", page)
                    self.assertNotIn("Modeled full-kernel duration", page)
                    self.assertNotIn("Modeled full-kernel duration", page)
                    with (tables / "runtime_statistics.csv").open(encoding="utf-8-sig", newline="") as stream:
                        statistics_rows = list(csv.DictReader(stream))
                    with (tables / "runtime_samples.csv").open(encoding="utf-8-sig", newline="") as stream:
                        sample_rows = list(csv.DictReader(stream))
                    if result.status == "not_run":
                        self.assertEqual(statistics_rows, [])
                        self.assertEqual(sample_rows, [])
                        self.assertIn("empty samples do not indicate zero duration", page)
                    else:
                        self.assertEqual(float(statistics_rows[0]["mean_s"]), result.statistics.mean_s)
                        self.assertEqual(tuple(float(row["duration_s"]) for row in sample_rows), result.statistics.durations_s)

    def test_cold_runtime_and_adapter_imports_do_not_load_model_tools_or_backends(self):
        code = """
import sys
sys.path.insert(0, sys.argv[1])
from tilesight_for_tilelang.runtime import NotImplementedRuntime
from tilesight_for_tilelang.report.adapters.runtime import build_runtime_report_view
for name in sys.modules:
    assert not any(name == root or name.startswith(root + '.') for root in (
        'tilesight_for_tilelang.model', 'tools', 'tilelang', 'tvm', 'tilesight',
    )), name
"""
        result = subprocess.run([sys.executable, "-I", "-c", code, str(ROOT / "src")], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
