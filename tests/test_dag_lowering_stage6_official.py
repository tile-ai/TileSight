from __future__ import annotations

import json
import math
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

try:
    import tilelang  # noqa: F401
    import tilesight  # noqa: F401
    import tvm  # noqa: F401

    HAVE_STACK = True
except (ImportError, OSError):
    HAVE_STACK = False


REPO_ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(HAVE_STACK, "TileLang and TileSight are importable")
class DagLoweringStage6OfficialTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tilesight.arch import H200_SXM

        from experiments.reproducers.gate_dag_lowering_stage1_semantics import (
            _primfunc,
            _resolve_symbol,
        )
        from tilesight_for_tilelang.api import analyze_semantic_primfunc_vnext
        from tilesight_for_tilelang.lowering import (
            WorkCostEnvironment,
            build_stage6_lowering_results,
            default_work_cost_profile_path,
            load_work_cost_profile,
        )

        cls.manifest = json.loads(
            (
                REPO_ROOT / "docs/manifests/dag-lowering-anchor-manifest-v1.json"
            ).read_text(encoding="utf-8")
        )
        cls.profile = load_work_cost_profile(default_work_cost_profile_path())
        cls.environment = WorkCostEnvironment(
            target_arch="sm_90a",
            gpu_name="NVIDIA H200",
            sm_clock_mhz=1500,
            clock_lock_state="locked",
            physical_sm_count=132,
            tilelang_version="0.1.12",
        )
        cls.arch = H200_SXM().set_to_microbench()
        cls.semantic = {}
        cls.outputs = {}
        for case in cls.manifest["cases"]:
            builder = _resolve_symbol(case["factory_symbol"])(
                *case["factory_args"], **case["factory_kwargs"]
            )
            prim_func = _primfunc(builder.get_tir(**case["get_tir_kwargs"]))
            _snapshot, _census, bundle = analyze_semantic_primfunc_vnext(
                prim_func,
                kernel_id=case["case_id"],
                target_arch=cls.manifest["environment"]["target_arch"],
                specialization=case["get_tir_kwargs"],
            )
            cls.semantic[case["case_id"]] = bundle.semantic
            cls.outputs[case["case_id"]] = build_stage6_lowering_results(
                bundle.semantic,
                case_id=case["case_id"],
                profile=cls.profile,
                environment=cls.environment,
                arch=cls.arch,
                tilesight_revision=cls.manifest["environment"][
                    "tilesight_revision"
                ],
            )

    def test_gemm_periodic_and_full_native_are_complete(self):
        _analysis, _readiness, suite = self.outputs["gemm_1024_fp16"]
        self.assertEqual(
            set(suite.results), {"periodic.primary", "native.full_kernel"}
        )
        periodic = suite.results["periodic.primary"]
        native = suite.results["native.full_kernel"]
        self.assertEqual(periodic.overall_status, "complete")
        self.assertEqual(periodic.executable_scope, "periodic")
        self.assertEqual(periodic.numeric_scope, "semantic_loop_steady_ii")
        self.assertEqual(len(periodic.artifact.periodic_dags), 1)
        periodic_region_id = next(iter(periodic.artifact.periodic_dags))
        self.assertTrue(periodic_region_id.startswith("schedule.loop."))
        schedule = periodic.artifact.schedules[periodic_region_id]
        self.assertGreater(schedule.selected_ii_s, 0.0)
        self.assertLessEqual(schedule.best_ii_s, schedule.worst_ii_s)
        self.assertEqual(native.overall_status, "complete")
        self.assertEqual(native.executable_scope, "full_native")
        self.assertEqual(native.numeric_scope, "kernel_duration_no_host_dispatch")
        self.assertGreater(native.artifact.kernel_body_s, 0.0)
        self.assertAlmostEqual(native.artifact.total_s, native.artifact.kernel_body_s)
        self.assertTrue(native.cost_resolutions)
        self.assertEqual(
            {item.evidence.estimate_scope for item in native.cost_resolutions},
            {"official_wave"},
        )
        self.assertEqual(
            len({item.evidence.context_digest for item in native.cost_resolutions}),
            1,
        )

    def test_attention_has_fourteen_equal_middle_ii_results(self):
        case_id = "attention_persistent_b1_h32_s2048_d128_fp16"
        _analysis, _readiness, suite = self.outputs[case_id]
        result = suite.results["periodic.primary"]
        self.assertEqual(
            result.numeric_scope,
            "homogeneous_persistent_steady_middle_ii_only",
        )
        self.assertEqual(len(result.artifact.schedules), 14)
        values = {
            round(item.selected_ii_s, 18)
            for item in result.artifact.schedules.values()
        }
        self.assertEqual(len(values), 1)
        self.assertTrue(all(value > 0.0 for value in values))
        self.assertFalse(
            any(
                hasattr(dag, "launches")
                for dag in result.artifact.periodic_dags.values()
            )
        )

    def test_reduce_and_conv_use_full_native(self):
        expected = {
            "reduce_sum_4096x1024_fp16": "native.full_kernel",
            "conv2d_1x1_n1_c128_h64_w64_o256_fp16": "native.full_kernel",
        }
        for case_id, request_id in expected.items():
            with self.subTest(case_id=case_id):
                _analysis, _readiness, suite = self.outputs[case_id]
                result = suite.results[request_id]
                self.assertEqual(result.overall_status, "complete")
                self.assertEqual(result.executable_scope, "full_native")
                self.assertTrue(math.isfinite(result.artifact.total_s))
                self.assertGreater(result.artifact.total_s, 0.0)
                self.assertGreaterEqual(result.artifact.waves, 1)
                contexts = {
                    item.evidence.context_digest for item in result.cost_resolutions
                }
                expected_contexts = 2 if case_id.startswith("reduce_") else 1
                self.assertEqual(len(contexts), expected_contexts)

    def test_numeric_references_contexts_and_consumed_phases_match_manifest(self):
        def context_payload(item):
            return {
                "wave_kind": item.wave_kind,
                "physical_sm_count": item.physical_sm_count,
                "logical_slot_count": item.logical_slot_count,
                "active_physical_sms": item.active_physical_sms,
                "active_logical_slots": item.active_logical_slots,
                "resident_work_units_per_slot": item.resident_work_units_per_slot,
                "work_units": item.work_units,
                "topology": dict(item.topology),
                "estimate_scope": item.estimate_scope,
            }

        cases = {item["case_id"]: item for item in self.manifest["cases"]}
        for case_id, (_analysis, readiness, suite) in self.outputs.items():
            case = cases[case_id]
            for request_id, result in suite.results.items():
                with self.subTest(case_id=case_id, request_id=request_id):
                    expected_phases = {
                        item.phase_id
                        for item in readiness.report(
                            request_id
                        ).calibration_requirements
                    }
                    actual_phases = {
                        item.phase_id for item in result.cost_resolutions
                    }
                    self.assertEqual(actual_phases, expected_phases)
                    expected_key = (
                        "periodic_lowering_expected"
                        if result.request_scope == "periodic_dag"
                        else "full_native_lowering_expected"
                    )
                    expected = case[expected_key]
                    actual_contexts = sorted(
                        json.dumps(
                            context_payload(item),
                            sort_keys=True,
                            separators=(",", ":"),
                        )
                        for item in result.cost_contexts
                    )
                    expected_contexts = sorted(
                        json.dumps(item, sort_keys=True, separators=(",", ":"))
                        for item in expected["cost_contexts"]
                    )
                    self.assertEqual(actual_contexts, expected_contexts)
                    if result.request_scope == "periodic_dag":
                        for schedule in result.artifact.schedules.values():
                            self.assertTrue(
                                math.isclose(
                                    schedule.selected_ii_s,
                                    expected["expected_selected_ii_s"],
                                    rel_tol=expected["relative_tolerance"],
                                    abs_tol=expected["absolute_tolerance_s"],
                                )
                            )
                    else:
                        self.assertTrue(
                            math.isclose(
                                result.artifact.total_s,
                                expected["expected_total_s"],
                                rel_tol=expected["relative_tolerance"],
                                abs_tol=expected["absolute_tolerance_s"],
                            )
                        )

    def test_missing_phase_in_one_wave_context_is_rejected(self):
        from tilesight_for_tilelang.lowering.assembler import (
            _validate_official_cost_consumption,
        )

        case_id = "reduce_sum_4096x1024_fp16"
        request_id = "native.full_kernel"
        _analysis, readiness, suite = self.outputs[case_id]
        result = suite.results[request_id]
        selected_phase_ids = tuple(
            item.phase_id
            for item in readiness.report(request_id).calibration_requirements
        )
        second_context = result.cost_contexts[1]
        from tilesight_for_tilelang.contracts import content_digest

        second_digest = content_digest(second_context)
        victim = next(
            item
            for item in result.cost_resolutions
            if item.evidence is not None
            and item.evidence.context_digest == second_digest
        )
        mutated = tuple(item for item in result.cost_resolutions if item is not victim)
        with self.assertRaisesRegex(ValueError, "Cartesian product"):
            _validate_official_cost_consumption(
                selected_phase_ids,
                mutated,
                result.cost_contexts,
                estimate_scope="official_wave",
            )

    def test_fft_replays_not_ready_and_never_calls_numeric_model(self):
        case_id = "fft_c2c_batch1024_n1024_complex64"
        analysis, readiness, suite = self.outputs[case_id]
        self.assertEqual(analysis.work_status, "opaque")
        self.assertFalse(suite.results)
        self.assertEqual(len(readiness.reports), 1)
        report = next(iter(readiness.reports.values()))
        self.assertEqual(report.readiness, "not_ready")
        self.assertEqual(report.official_probe_status, "not_run")

    def test_incomplete_cost_prevents_official_call(self):
        from tilesight_for_tilelang.lowering import build_stage6_lowering_results

        semantic = self.semantic["gemm_1024_fp16"]
        reduced = replace(
            self.profile,
            models=tuple(
                item
                for item in self.profile.models
                if item.component_id != "tilelang.transfer.copy.v1"
            ),
        )
        with patch(
            "tilesight.fused_op_pipeline_wave.periodic_schedule.schedule_periodic_dag"
        ) as schedule, patch(
            "tilesight.tilesight_new_api.model_native"
        ) as native:
            _analysis, _readiness, suite = build_stage6_lowering_results(
                semantic,
                case_id="gemm_1024_fp16",
                profile=reduced,
                environment=self.environment,
                arch=self.arch,
            )
        self.assertFalse(schedule.called)
        # Stage-4 readiness still performs its sentinel structural probe.  A
        # second call would be the forbidden cost-bearing Stage-6 execution.
        self.assertEqual(native.call_count, 1)
        self.assertEqual(
            {item.cost_status for item in suite.results.values()}, {"partial"}
        )
        self.assertEqual(
            {item.executable_scope for item in suite.results.values()}, {"none"}
        )

    def test_external_periodic_failure_is_a_typed_result(self):
        from tilesight_for_tilelang.lowering import build_stage6_lowering_results

        with patch(
            "tilesight.fused_op_pipeline_wave.periodic_schedule.schedule_periodic_dag",
            side_effect=RuntimeError("synthetic scheduler failure"),
        ):
            _analysis, _readiness, suite = build_stage6_lowering_results(
                self.semantic["gemm_1024_fp16"],
                case_id="gemm_1024_fp16",
                profile=self.profile,
                environment=self.environment,
                arch=self.arch,
            )
        periodic = suite.results["periodic.primary"]
        self.assertEqual(periodic.overall_status, "failed")
        self.assertEqual(periodic.error_code, "EXTERNAL_COMPONENT_FAILED")
        self.assertIsNone(periodic.artifact)
        self.assertTrue(
            any(item.code == "DAG_OFFICIAL_NUMERIC_FAILED" for item in periodic.diagnostics)
        )

    def test_external_native_failure_is_typed_without_preflight_evidence(self):
        from tilesight.tilesight_new_api import model_native as original_model_native

        from tilesight_for_tilelang.lowering import build_stage6_lowering_results

        calls = 0

        def fail_cost_bearing_call(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                # Stage-4 structural sentinel probe; its result is discarded.
                return original_model_native(*args, **kwargs)
            raise RuntimeError("synthetic executor failure before cost resolution")

        with patch(
            "tilesight.tilesight_new_api.model_native",
            side_effect=fail_cost_bearing_call,
        ):
            _analysis, _readiness, suite = build_stage6_lowering_results(
                self.semantic["gemm_1024_fp16"],
                case_id="gemm_1024_fp16",
                profile=self.profile,
                environment=self.environment,
                arch=self.arch,
            )
        native = suite.results["native.full_kernel"]
        self.assertEqual(native.overall_status, "failed")
        self.assertEqual(native.error_code, "EXTERNAL_COMPONENT_FAILED")
        self.assertEqual(native.cost_status, "complete")
        self.assertEqual(native.cost_resolutions, ())
        self.assertEqual(native.cost_contexts, ())
        self.assertIsNone(native.artifact)
        self.assertTrue(
            any(
                item.code == "DAG_OFFICIAL_NUMERIC_FAILED"
                for item in native.diagnostics
            )
        )

    def test_live_numeric_result_is_outside_the_data_only_codec(self):
        from tilesight_for_tilelang.lowering import encode_lowering_contract

        result = self.outputs["gemm_1024_fp16"][2].results["periodic.primary"]
        with self.assertRaises(TypeError):
            encode_lowering_contract(result)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
