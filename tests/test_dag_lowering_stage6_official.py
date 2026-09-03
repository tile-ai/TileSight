from __future__ import annotations

import json
import math
import unittest
from dataclasses import asdict, make_dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

try:
    import tilelang  # noqa: F401
    import tilesight  # noqa: F401
    import tvm  # noqa: F401

    HAVE_STACK = True
except (ImportError, OSError):
    HAVE_STACK = False


REPO_ROOT = Path(__file__).resolve().parents[1]


class PeriodicAssemblyContractTest(unittest.TestCase):
    def test_all_periodic_regions_contribute_to_cost_consumption(self):
        from tilesight_for_tilelang.lowering.assembler import (
            _flatten_periodic_phases,
        )

        phase_a = object()
        phase_b = object()
        phase_c = object()
        periodic = (
            ("region.a", SimpleNamespace(phases=(phase_a, phase_b))),
            ("region.b", SimpleNamespace(phases=(phase_c,))),
        )
        self.assertEqual(
            _flatten_periodic_phases(periodic),
            (phase_a, phase_b, phase_c),
        )

    def test_cost_coverage_deduplicates_shared_persistent_class_phases(self):
        from tilesight_for_tilelang.lowering.assembler import (
            _unique_cost_coverage_phases,
        )

        phase_a_first = SimpleNamespace(name="phase.a")
        phase_b_first = SimpleNamespace(name="phase.b")
        phase_a_second = SimpleNamespace(name="phase.a")
        assembled = SimpleNamespace(
            phases=(phase_a_first, phase_b_first, phase_a_second),
            selected_phase_ids=("phase.a", "phase.b"),
        )
        self.assertEqual(
            _unique_cost_coverage_phases(assembled),
            (phase_a_first, phase_b_first),
        )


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
                REPO_ROOT / "docs/manifests/dag-lowering-anchor-manifest-v2.json"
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
                tilesight_revision=cls.manifest["environment"]["tilesight_revision"],
            )

    def test_gemm_periodic_and_full_native_are_complete(self):
        _analysis, _readiness, suite = self.outputs["gemm_1024_fp16"]
        self.assertEqual(set(suite.results), {"periodic.primary", "native.full_kernel"})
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

    def test_v2_official_artifact_projection_binds_live_structure_and_producer(self):
        from tilesight_for_tilelang.contracts import content_digest
        from tilesight_for_tilelang.coverage_contracts import (
            stage0_baseline_from_payload,
        )
        from tilesight_for_tilelang.lowering.capability import (
            PreflightDecisionV2,
            finalize_result_decision,
            successful_official_outcome,
        )

        baseline_envelope = json.loads(
            (
                REPO_ROOT / "docs/manifests/tileops-latency-stage0-baseline.json"
            ).read_text(encoding="utf-8")
        )
        baseline = stage0_baseline_from_payload(baseline_envelope["payload"])
        native_requests = tuple(
            item
            for item in baseline.requests
            if item.request_scope.value == "full_native"
        )
        periodic_requests = tuple(
            item
            for item in baseline.requests
            if item.request_scope.value == "periodic_dag"
        )

        def ready_preflight(request, artifact, *, periodic=False):
            static_digest = (
                next(iter(artifact.summaries.values())).structure_fingerprint
                if periodic
                else artifact.static_structure_digest
            )
            execution_digest = (
                content_digest("periodic-execution-not-requested")
                if periodic
                else content_digest(asdict(artifact.execution_binding))
            )
            membership_digest = content_digest((request.digest, static_digest))
            assessment_digest = content_digest((request.digest, "assessment"))
            readiness_digest = content_digest((request.digest, "readiness"))
            context_digest = content_digest(
                {
                    "schema_version": "official-artifact-context/v1",
                    "request_content_digest": request.digest,
                    "official_static_structure_digest": static_digest,
                    "execution_binding_digest": execution_digest,
                    "request_membership_digest": membership_digest,
                    "capability_assessment_digest": assessment_digest,
                    "readiness_report_digest": readiness_digest,
                    "projector_id": "tilelang.official-artifact-context",
                    "projector_version": "1",
                }
            )
            return PreflightDecisionV2(
                request_key=request,
                request_scope=request.request_scope.value,
                requested_capability="achievable_latency",
                request_content_digest=request.digest,
                official_static_structure_digest=static_digest,
                execution_binding_digest=execution_digest,
                request_membership_digest=membership_digest,
                artifact_context_projector_id="tilelang.official-artifact-context",
                artifact_context_projector_version="1",
                artifact_context_digest=context_digest,
                decision_status="ready",
                semantic_status="complete",
                work_status="complete",
                service_status="complete",
                topology_status="complete",
                launch_status=(
                    "projected_periodic_container" if periodic else "complete"
                ),
                cost_status="complete",
                execution_status="not_requested" if periodic else "complete",
                capability_assessment_digest=assessment_digest,
                blocking_occurrence_ids=(),
                primary_reason_code="PREFLIGHT_READY",
                readiness_report_digest=readiness_digest,
                readiness_state="complete_except_cost",
                expected_artifact_kind="periodic" if periodic else "full_native",
                official_call_allowed=True,
                error_code=None,
            )

        _analysis, _readiness, legacy_suite = self.outputs["gemm_1024_fp16"]
        legacy_native = legacy_suite.results["native.full_kernel"].artifact
        legacy_periodic = legacy_suite.results["periodic.primary"].artifact
        native_preflight = ready_preflight(native_requests[0], legacy_native)
        periodic_preflight = ready_preflight(
            periodic_requests[0], legacy_periodic, periodic=True
        )
        other_preflight = ready_preflight(native_requests[1], legacy_native)
        for attempted in (native_preflight, other_preflight):
            with (
                self.subTest(raw_rebind_request=attempted.request_key.digest),
                self.assertRaisesRegex(ValueError, "producer identity"),
            ):
                successful_official_outcome(attempted, legacy_native)

        from tilesight_for_tilelang.lowering import build_stage6_lowering_results

        _analysis, _readiness, bound_suite = build_stage6_lowering_results(
            self.semantic["gemm_1024_fp16"],
            case_id="gemm_1024_fp16",
            profile=self.profile,
            environment=self.environment,
            arch=self.arch,
            tilesight_revision=self.manifest["environment"]["tilesight_revision"],
            authorized_preflights={
                "native.full_kernel": native_preflight,
                "periodic.primary": periodic_preflight,
            },
        )
        bound_native = bound_suite.results["native.full_kernel"].artifact
        bound_periodic = bound_suite.results["periodic.primary"].artifact
        native_outcome = successful_official_outcome(native_preflight, bound_native)
        self.assertEqual(
            finalize_result_decision(
                native_preflight, native_outcome, live_artifact=bound_native
            ).overall_status,
            "complete",
        )
        changed_kernel = replace(bound_native.kernel_ir, name="mutated_kernel")
        changed_region = (
            replace(bound_native.region_ir, name="mutated_region")
            if "name" in bound_native.region_ir.__dataclass_fields__
            else replace(bound_native.region_ir, label="mutated_region")
        )
        changed_result = replace(
            bound_native.native_result,
            provenance=(*bound_native.native_result.provenance, ("tamper", True)),
        )
        for changed in (
            replace(bound_native, kernel_ir=changed_kernel),
            replace(bound_native, region_ir=changed_region),
            replace(bound_native, native_result=changed_result),
        ):
            with self.subTest(live_type=type(changed).__name__):
                self.assertEqual(
                    finalize_result_decision(
                        native_preflight, native_outcome, live_artifact=changed
                    ).overall_status,
                    "failed",
                )
        with self.assertRaisesRegex(ValueError, "producer identity"):
            successful_official_outcome(other_preflight, bound_native)

        with self.assertRaisesRegex(ValueError, "producer payload witness"):
            successful_official_outcome(
                native_preflight, replace(bound_native, kernel_ir=changed_kernel)
            )
        FakeKernelIR = make_dataclass("KernelIR", (("name", str),), frozen=True)
        FakeKernelIR.__module__ = "tilesight.tilesight_new_api.ir"
        FakeKernelIR.__qualname__ = "KernelIR"
        with self.assertRaisesRegex(TypeError, "official live object must be"):
            successful_official_outcome(
                native_preflight,
                replace(bound_native, kernel_ir=FakeKernelIR("forged")),
            )

        periodic_outcome = successful_official_outcome(
            periodic_preflight, bound_periodic
        )
        region_id, dag = next(iter(bound_periodic.periodic_dags.items()))
        changed_phase = replace(dag.phases[0], latency=dag.phases[0].latency + 1e-9)
        changed_dag = replace(dag, phases=(changed_phase, *dag.phases[1:]))
        changed_periodic = replace(
            bound_periodic,
            periodic_dags={**bound_periodic.periodic_dags, region_id: changed_dag},
        )
        self.assertEqual(
            finalize_result_decision(
                periodic_preflight,
                periodic_outcome,
                live_artifact=changed_periodic,
            ).overall_status,
            "failed",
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
            round(item.selected_ii_s, 18) for item in result.artifact.schedules.values()
        }
        self.assertEqual(len(values), 1)
        self.assertTrue(all(value > 0.0 for value in values))
        self.assertFalse(
            any(
                hasattr(dag, "launches")
                for dag in result.artifact.periodic_dags.values()
            )
        )

    def test_reduce_and_conv_consume_registered_direct_smem_service(self):
        for case_id in (
            "reduce_sum_4096x1024_fp16",
            "conv2d_1x1_n1_c128_h64_w64_o256_fp16",
        ):
            with self.subTest(case_id=case_id):
                _analysis, readiness, suite = self.outputs[case_id]
                self.assertEqual(set(suite.results), {"native.full_kernel"})
                self.assertTrue(readiness.reports)
                self.assertTrue(
                    all(
                        report.readiness == "complete_except_cost"
                        for report in readiness.reports.values()
                    )
                )
                self.assertNotIn(
                    "DAG_COMPONENT_UNREGISTERED",
                    {
                        item.code
                        for report in readiness.reports.values()
                        for item in report.blockers
                    },
                )
                result = suite.results["native.full_kernel"]
                self.assertEqual(result.overall_status, "complete")
                self.assertEqual(result.executable_scope, "full_native")
                self.assertTrue(result.cost_resolutions)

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
                    actual_phases = {item.phase_id for item in result.cost_resolutions}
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

        case_id = "gemm_1024_fp16"
        request_id = "native.full_kernel"
        _analysis, readiness, suite = self.outputs[case_id]
        result = suite.results[request_id]
        selected_phase_ids = tuple(
            item.phase_id
            for item in readiness.report(request_id).calibration_requirements
        )
        from tilesight_for_tilelang.contracts import content_digest

        second_context = replace(
            result.cost_contexts[0],
            wave_kind="tail",
            work_units=max(1, result.cost_contexts[0].work_units - 1),
        )
        second_digest = content_digest(second_context)
        second_wave = tuple(
            replace(
                item,
                evidence=replace(item.evidence, context_digest=second_digest),
            )
            for item in result.cost_resolutions
        )
        mutated = (*result.cost_resolutions, *second_wave[:-1])
        with self.assertRaisesRegex(ValueError, "Cartesian product"):
            _validate_official_cost_consumption(
                selected_phase_ids,
                mutated,
                (*result.cost_contexts, second_context),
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
        with (
            patch(
                "tilesight.fused_op_pipeline_wave.periodic_schedule.schedule_periodic_dag"
            ) as schedule,
            patch("tilesight.tilesight_new_api.model_native") as native,
        ):
            _analysis, _readiness, suite = build_stage6_lowering_results(
                semantic,
                case_id="gemm_1024_fp16",
                profile=reduced,
                environment=self.environment,
                arch=self.arch,
            )
        self.assertFalse(schedule.called)
        # Readiness is data-only.  Missing cost prevents any numeric execution.
        self.assertEqual(native.call_count, 0)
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
            any(
                item.code == "DAG_OFFICIAL_NUMERIC_FAILED"
                for item in periodic.diagnostics
            )
        )

    def test_external_native_failure_is_typed_without_preflight_evidence(self):
        from tilesight_for_tilelang.lowering import build_stage6_lowering_results

        calls = 0

        def fail_cost_bearing_call(*args, **kwargs):
            nonlocal calls
            calls += 1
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
        self.assertEqual(calls, 1)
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
