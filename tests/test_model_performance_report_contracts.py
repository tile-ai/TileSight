from __future__ import annotations

import copy
import json
import unittest
from dataclasses import replace

from tilesight_for_tilelang.contracts import content_digest
from tilesight_for_tilelang.models import StageResult
from tilesight_for_tilelang.public_contracts import (
    MODEL_REPORT_SCHEMA_VERSION,
    REPORT_SCHEMA_VERSION,
    AdapterProfileReport,
    CacheUtilizationFinding,
    DiagnosisPolicySnapshot,
    EvidenceRecord,
    EvidenceReference,
    ModelCostContextReport,
    ModelPerformanceReport,
    ModelRequestReport,
    NativeEstimate,
    NumericRequestResult,
    OfficialRequestGraphSummary,
    PhasePerformanceReport,
    PhaseResourceServiceReport,
    PhaseTimingReport,
    PhaseWorkBindingReport,
    RegionMembershipReport,
    RequestMemoryAnalysis,
    TileOperationAccessReport,
    TileOperationBufferReport,
    TileOperationReport,
    WholeKernelModelReport,
)
from tilesight_for_tilelang.report_validation import (
    require_valid_model_performance_report_payload,
    require_valid_report,
    require_valid_report_payload,
)
from tilesight_for_tilelang.serialization import dumps


def _memory(request_id: str) -> RequestMemoryAnalysis:
    return RequestMemoryAnalysis(
        request_id=request_id,
        status="cache_fallback",
        used_for_latency=False,
        hierarchy=(),
        phase_bindings=(),
        cache_findings=(
            CacheUtilizationFinding(
                evidence_digest=None,
                access_name=None,
                l2_hit_rate_threshold=0.5,
                observed_l2_hit_rate=None,
                l2_request_bytes=None,
                outcome="insufficient_evidence",
            ),
        ),
        shared_memory_phases=(),
        semantic_shared_bytes_per_cta=None,
        compiled_static_smem_bytes_per_cta=None,
        compiled_dynamic_smem_bytes_per_cta=None,
        capacity_bytes_per_sm=None,
        smem_allocation_basis="unknown",
        smem_only_resident_ctas_per_sm_limit=None,
        reason_code="CACHE_EVIDENCE_UNAVAILABLE",
        reason="test fixture has no cache evidence",
    )


def _report() -> AdapterProfileReport:
    request_id = "request.native"
    context = ModelCostContextReport.create(
        wave_kind="full",
        physical_sm_count=132,
        logical_slot_count=132,
        active_physical_sms=132,
        active_logical_slots=132,
        resident_work_units_per_slot=1,
        work_units=132,
        topology=(("kind", "native"),),
        estimate_scope="official_wave",
    )
    reference = EvidenceReference(
        "calibration", "calibration.test", "a" * 64, "external"
    )
    timing = PhaseTimingReport(
        phase_id="phase.compute",
        context_digest=context.context_digest,
        modeled_latency_s=2.0e-6,
        resources=(PhaseResourceServiceReport("tensor", 2.0e-6),),
        calibration_refs=(reference,),
    )
    phase = PhasePerformanceReport(
        phase_id="phase.compute",
        region_id="region.root",
        actor_id="actor.generic",
        placement="finite",
        semantic_operation_ids=("operation.compute",),
        semantic_operation_kinds=("evaluate",),
        work_kinds=("contraction",),
        timings=(timing,),
        cost_status="complete",
    )
    workload = {
        "schema_version": "tl.work/v1",
        "kind": "contraction",
        "flops": 1024,
        "bytes": 0,
        "attrs": {"tensor_flops": 1024},
        "source_operation_ids": ("operation.compute",),
    }
    graph = OfficialRequestGraphSummary(
        request_id=request_id,
        selected_phase_ids=(phase.phase_id,),
        phase_operation_bindings=((phase.phase_id, phase.semantic_operation_ids),),
        operation_kind_bindings=(("operation.compute", "evaluate"),),
        phase_work_bindings=(
            PhaseWorkBindingReport(
                phase.phase_id,
                "contraction",
                "tl.work/v1",
                content_digest(workload),
                workload,
            ),
        ),
        actor_ownership=((phase.phase_id, "actor.generic"),),
        actor_sequences=(("actor.generic", (phase.phase_id,)),),
        region_memberships=(
            RegionMembershipReport("region.root", "native_root", (phase.phase_id,)),
        ),
        dependencies=(),
        carries=(),
        pipeline_buffers=(),
        resource_orders=(),
        static_structure_digest="b" * 64,
        producer_request_digest="c" * 64,
        result_artifact_digest="d" * 64,
    )
    memory = _memory(request_id)
    whole = WholeKernelModelReport(
        kernel_body_s=2.0e-6,
        launch_s=1.0e-6,
        host_dispatch_s=0.0,
        total_s=3.0e-6,
        per_work_unit_s=2.0e-6,
        resident_group_s=2.0e-6,
        sm_count=132,
        work_units=132,
        physical_programs=132,
        active_work_units=132,
        active_physical_ctas=132,
        resident_ctas_per_sm=1,
        effective_resident_ctas_per_sm=1,
        wave_capacity=132,
        waves=1,
        full_waves=1,
        tail_work_units=0,
        tail_factor=0.0,
        tail_wave_s=0.0,
        evidence_refs=(reference,),
    )
    request = ModelRequestReport(
        request_id=request_id,
        request_scope="full_native",
        executable_scope="full_native",
        numeric_scope="full_native_grid",
        status="complete",
        error_code=None,
        official_graph=graph,
        cost_contexts=(context,),
        tile_operations=(
            TileOperationReport(
                operation_id="operation.compute",
                stable_id="operation.compute.stable",
                kind="evaluate",
                region_id="region.root",
                domain_id="domain.compute",
                source_kind="semantic_tir",
                source_extractor_id="test.extractor",
                source_checkpoint="get_tir",
                source_confidence="exact",
                source_ref="test.py:1",
                source_extractor_version="1",
                primitive_identity="tl.tileop.gemm",
                call_identity="tl.tileop.gemm",
                side_effect_status="read_write",
                occurrence_ids=("occurrence.compute",),
                control_ids=(),
                accesses=(
                    TileOperationAccessReport(
                        "access.a",
                        "buffer.a",
                        "read",
                        "tma",
                        (16, 16),
                    ),
                ),
                buffers=(
                    TileOperationBufferReport(
                        "buffer.a",
                        "buffer.a.stable",
                        "A",
                        (16, 16),
                        "float16",
                        "global",
                        "input",
                        ("access.a",),
                    ),
                ),
                logical_shape=(16, 16, 16),
                layout_kinds=("row_major",),
                tile_shapes=((16, 16),),
                phase_ids=("phase.compute",),
                phase_relation="one_to_one",
                work_kinds=("contraction",),
                resource_kinds=("tensor",),
                cost_attribution="exact_phase_binding",
            ),
        ),
        phases=(phase,),
        periodic_regions=(),
        whole_kernel=whole,
        memory=memory,
        diagnosis_ids=(),
    )
    policy = DiagnosisPolicySnapshot.create(
        policy_id="model-diagnosis.default",
        policy_version="1",
        thresholds=(),
        resource_taxonomy_version="1",
    )
    model = ModelPerformanceReport.create(
        schema_version=MODEL_REPORT_SCHEMA_VERSION,
        status="complete",
        request_reports=(request,),
        diagnoses=(),
        diagnosis_policy=policy,
        evidence_inventory=(
            EvidenceRecord(
                reference.kind,
                reference.evidence_id,
                reference.digest,
                reference.locality,
            ),
        ),
        semantic_facts_digest="e" * 64,
    )
    numeric = NumericRequestResult(
        request_id=request_id,
        request_scope="full_native",
        numeric_scope="full_native_grid",
        overall_status="complete",
        executable_scope="full_native",
        error_code=None,
        native=NativeEstimate(2.0e-6, 3.0e-6, 2.0e-6, 1, 1, 1),
        phase_cost_count=1,
        context_count=1,
        memory_analysis=memory,
    )
    return AdapterProfileReport(
        None,
        None,
        None,
        None,
        numeric_results=(numeric,),
        model_performance=model,
        stages=(
            StageResult("model", "complete"),
            StageResult("model_report", "complete"),
        ),
    )


class ModelPerformanceReportContractsTest(unittest.TestCase):
    def test_standalone_scan_payload_uses_the_same_digest_validation(self):
        report = _report()
        payload = require_valid_report(report)["model_performance"]
        self.assertEqual(
            require_valid_model_performance_report_payload(payload), payload
        )
        corrupted = copy.deepcopy(payload)
        corrupted["request_reports"][0]["phases"][0]["timings"][0][
            "modeled_latency_s"
        ] *= 2.0
        with self.assertRaisesRegex(ValueError, "digest"):
            require_valid_model_performance_report_payload(corrupted)

    def test_complete_report_round_trips_through_strict_payload_validator(self):
        report = _report()
        payload = require_valid_report(report)
        self.assertEqual(payload["schema_version"], REPORT_SCHEMA_VERSION)
        self.assertEqual(payload["model_performance"]["status"], "complete")
        self.assertEqual(len(payload["model_performance"]["request_reports"]), 1)

    def test_payload_context_digest_is_recomputed(self):
        payload = json.loads(dumps(_report()))
        payload["model_performance"]["request_reports"][0]["cost_contexts"][0][
            "work_units"
        ] = 64
        with self.assertRaisesRegex(Exception, "context digest"):
            require_valid_report_payload(payload)

    def test_payload_report_digest_is_recomputed(self):
        payload = json.loads(dumps(_report()))
        payload["model_performance"]["status"] = "partial"
        with self.assertRaisesRegex(Exception, "digest"):
            require_valid_report_payload(payload)

    def test_nested_model_schema_is_frozen(self):
        report = _report()
        model = report.model_performance
        assert model is not None
        with self.assertRaisesRegex(ValueError, "unsupported model performance"):
            replace(model, schema_version="totally-unsupported/999")

    def test_work_digest_is_recomputed_from_public_workload(self):
        report = _report()
        model = report.model_performance
        assert model is not None
        graph = model.request_reports[0].official_graph
        assert graph is not None
        binding = graph.phase_work_bindings[0]
        with self.assertRaisesRegex(ValueError, "work digest differs"):
            replace(binding, work_digest="f" * 64)

    def test_public_phase_must_match_official_graph(self):
        report = _report()
        model = report.model_performance
        assert model is not None
        request = model.request_reports[0]
        mutations = (
            replace(request.phases[0], actor_id="actor.wrong"),
            replace(
                request.phases[0],
                semantic_operation_ids=("operation.wrong",),
            ),
            replace(
                request.phases[0],
                semantic_operation_kinds=("totally.wrong",),
            ),
            replace(request.phases[0], work_kinds=("pointwise",)),
            replace(request.phases[0], region_id="region.wrong"),
        )
        for phase in mutations:
            with self.subTest(phase=phase), self.assertRaisesRegex(
                ValueError, "official graph"
            ):
                replace(request, phases=(phase,))

    def test_actor_sequence_must_agree_with_ownership(self):
        report = _report()
        model = report.model_performance
        assert model is not None
        graph = model.request_reports[0].official_graph
        assert graph is not None
        with self.assertRaisesRegex(ValueError, "actor sequence differs"):
            replace(graph, actor_sequences=(("actor.wrong", ("phase.compute",)),))

    def test_workload_sources_must_match_graph_operations(self):
        report = _report()
        model = report.model_performance
        assert model is not None
        request = model.request_reports[0]
        graph = request.official_graph
        assert graph is not None
        binding = graph.phase_work_bindings[0]
        workload = dict(binding.workload)
        workload["source_operation_ids"] = ("operation.WRONG",)
        binding = replace(
            binding,
            workload=workload,
            work_digest=content_digest(workload),
        )
        graph = replace(graph, phase_work_bindings=(binding,))
        with self.assertRaisesRegex(ValueError, "workload sources"):
            replace(request, official_graph=graph)

    def test_evidence_inventory_must_close(self):
        report = _report()
        model = report.model_performance
        assert model is not None
        with self.assertRaisesRegex(ValueError, "inventory"):
            ModelPerformanceReport.create(
                schema_version=model.schema_version,
                status=model.status,
                request_reports=model.request_reports,
                diagnoses=model.diagnoses,
                diagnosis_policy=model.diagnosis_policy,
                evidence_inventory=(),
                semantic_facts_digest=model.semantic_facts_digest,
            )

    def test_old_schema_is_rejected_without_silent_migration(self):
        payload = json.loads(dumps(_report()))
        payload["schema_version"] = "tilesight-for-tilelang-profile/1.2"
        with self.assertRaisesRegex(Exception, "unsupported report schema"):
            require_valid_report_payload(payload)

    def test_unrequested_report_stage_cannot_carry_model_report(self):
        report = _report()
        with self.assertRaisesRegex(ValueError, "inactive model_report"):
            AdapterProfileReport(
                report.census,
                report.semantic_plan,
                report.semantic_analysis,
                report.readiness,
                numeric_results=report.numeric_results,
                model_performance=report.model_performance,
                stages=(
                    StageResult("model", "complete"),
                    StageResult("model_report", "skipped", requested=False),
                ),
            )

    def test_cli_payload_is_not_mutated_by_validation(self):
        payload = json.loads(dumps(_report()))
        before = copy.deepcopy(payload)
        require_valid_report_payload(payload)
        self.assertEqual(payload, before)


if __name__ == "__main__":
    unittest.main()
