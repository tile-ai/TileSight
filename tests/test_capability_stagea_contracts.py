from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from dataclasses import asdict, replace
from pathlib import Path

from tilesight_for_tilelang.contracts import byte_digest, content_digest
from tilesight_for_tilelang.coverage_contracts import stage0_baseline_from_payload
from tilesight_for_tilelang.coverage_stagea import (
    stagea_capability_baseline_from_payload,
    verify_stagea_capability_payload,
)
from tilesight_for_tilelang.lowering.capability import (
    AccessDemandMembership,
    AccessServiceView,
    AlternativeOccurrenceKey,
    AxisStatusObservation,
    CapabilityAssessmentInputs,
    DiagnosticOccurrence,
    GuardedAccessOccurrenceKey,
    ModeledServiceFacet,
    OfficialArtifactMetadata,
    OfficialCallOutcome,
    PlanningAuthoritySnapshot,
    PlanningTokenReceipt,
    PreflightDecisionV2,
    PreflightValidationContext,
    RequestMembershipLedger,
    ResultObservationsV2,
    ServiceConsumptionEntry,
    ServiceDemandKey,
    SymbolicExpr,
    build_capability_assessment,
    canonical_request_id,
    capability_contract_snapshot,
    derive_preflight,
    finalize_result_decision,
    not_run_outcome,
    static_observation_digest,
    support_disposition,
    validate_capability_assessment,
    wrap_readiness_report,
)
from tilesight_for_tilelang.lowering.codec import (
    decode_lowering_contract,
    encode_lowering_contract,
)
from tilesight_for_tilelang.lowering.contracts import (
    LoweringEvidence,
    NativeExecutionBinding,
    TileSightReadinessReport,
)
from tilesight_for_tilelang.lowering.results import FullNativeArtifact
from tilesight_for_tilelang.models import Diagnostic

REPO_ROOT = Path(__file__).resolve().parents[1]
BASELINE_PATH = REPO_ROOT / "docs/manifests/tileops-latency-stage0-baseline.json"
STAGEA_PATH = REPO_ROOT / "docs/manifests/tileops-latency-stagea-capability.json"
CAPTURE_A = Path(tempfile.gettempdir()) / "stage0-capture-bound-a.json"
CAPTURE_B = Path(tempfile.gettempdir()) / "stage0-capture-bound-b.json"
CALIBRATION_PATH = (
    REPO_ROOT / "docs/manifests/tileops-global-fragment-calibration-summary.json"
)
GENERATOR_SOURCES = (
    "src/tilesight_for_tilelang/lowering/capability.py",
    "src/tilesight_for_tilelang/lowering/codec.py",
    "src/tilesight_for_tilelang/lowering/results.py",
    "src/tilesight_for_tilelang/lowering/assembler.py",
    "src/tilesight_for_tilelang/coverage_stagea.py",
    "tools/build_tileops_latency_stagea_capability.py",
)


class CapabilityStageAContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        envelope = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
        cls.baseline = stage0_baseline_from_payload(envelope["payload"])
        conflicts = set(cls.baseline.cost_closed_result_conflict_request_digests)
        cls.requests = tuple(
            item for item in cls.baseline.requests if item.digest in conflicts
        )
        assert len(cls.requests) == 19

    def _keys(self, request_index: int = 0):
        request = self.requests[request_index]
        alternative = AlternativeOccurrenceKey(
            kernel=request.kernel,
            operation_id="operation:0001",
            guard_path=(),
        )
        access = GuardedAccessOccurrenceKey(
            kernel=request.kernel,
            semantic_access_id="access:0002",
            alternative_key=alternative,
        )
        demand = ServiceDemandKey(
            access_key=access,
            scope_side_id="value.fragment.0",
            direction="read",
            side_ordinal=0,
        )
        return request, alternative, access, demand

    def _view(self, request_index: int = 0) -> AccessServiceView:
        _request, _alternative, access, demand = self._keys(request_index)
        return AccessServiceView(
            access_key=access,
            demand_key=demand,
            direction="read",
            side_role="value",
            side_scope="fragment",
            source_scope="fragment",
            target_scope="fragment",
            logical_elements=None,
            logical_bytes=None,
            request_status="unresolved",
            service_resource="fragment_read",
            transport="intra_actor",
            address_mapping="unresolved",
            service_assumption="component_internal",
            assumption_ids=("achievable.component-internal.v1",),
            evidence_ids=("work.access.evidence.operation.0001",),
        )

    def _diagnostic(self, request_index: int = 0) -> DiagnosticOccurrence:
        request, _alternative, access, _demand = self._keys(request_index)
        return DiagnosticOccurrence.build(
            kernel=request.kernel,
            owner_axis="work",
            diagnostic=Diagnostic(
                "DAG_WORK_POINTWISE_ADDRESS_NONINJECTIVE",
                "error",
                "address map is not proved injective over Work axes",
                category="unsupported",
                stage="work_interpret",
                boundary="adapter.lowering.work",
            ),
            origin_operation_ids=("operation:0001",),
            origin_phase_ids=("phase.operation.0001",),
            subject_access_keys=(access,),
            subject_effect_ids=(),
            subject_topology_occurrence_ids=(),
            subject_launch_ids=(),
            subject_component_ids=(),
            subject_cost_ids=(),
            subject_execution_ids=(),
            evidence_ids=("work.access.evidence.operation.0001",),
        )

    def _inputs(self, *, consumed: bool = False) -> CapabilityAssessmentInputs:
        request = self.requests[0]
        view = self._view()
        diagnostic = self._diagnostic()
        axes = tuple(
            (axis, (f"axis:{axis}",))
            for axis in (
                "semantic",
                "work",
                "service",
                "topology",
                "launch",
                "cost",
                "execution",
            )
        )
        membership = RequestMembershipLedger(
            request_key=request,
            projector_id="tilelang.request-membership",
            projector_version="1",
            root_subject_ids=("region:root",),
            phase_occurrence_ids=("phase.operation.0001",),
            call_occurrence_ids=(),
            access_memberships=(
                AccessDemandMembership(
                    access_key=view.access_key,
                    raw_access_digest=content_digest("raw:access:0002"),
                    demand_keys=(view.demand_key,),
                    evidence_ids=("semantic-access:access:0002",),
                ),
            ),
            diagnostic_occurrence_ids=(diagnostic.occurrence_id,),
            axis_occurrence_ids=axes,
            static_structure_digest=content_digest("static-structure"),
            evidence_ids=("request-membership:fixture",),
        )
        receipt = PlanningTokenReceipt(
            request_key=request,
            descriptor_snapshot_digest=content_digest("descriptor"),
            component_registry_digest=content_digest("registry"),
            prerequisite_digest=content_digest("prerequisites"),
            demand_membership_digest=membership.digest,
            planner_id="tilelang.service-planner",
            planner_version="1",
            evidence_ids=("planning:fixture",),
        )
        authority = PlanningAuthoritySnapshot(
            descriptor_snapshot_digest=receipt.descriptor_snapshot_digest,
            component_registry_digest=receipt.component_registry_digest,
            prerequisite_digest=receipt.prerequisite_digest,
            authority_id=receipt.planner_id,
            authority_version=receipt.planner_version,
            evidence_ids=("planning-authority:fixture",),
        )
        ledger = (
            ServiceConsumptionEntry.from_view(
                view,
                origin_phase_id="phase.operation.0001",
                status="unresolved",
                owner_id=None,
                owner_kind="unresolved",
                planning_token=None,
                evidence_ids=("service-unresolved:pointwise",),
            ),
        )
        receipts = ()
        if consumed:
            ledger = (
                ServiceConsumptionEntry.from_view(
                    view,
                    origin_phase_id="phase.operation.0001",
                    status="consumed_by_origin_component",
                    owner_id="tilelang.pointwise.generic.v2",
                    owner_kind="origin_component",
                    planning_token=receipt,
                    evidence_ids=("component-consumption:pointwise",),
                ),
            )
            receipts = (receipt,)
        return CapabilityAssessmentInputs(
            request_key=request,
            membership_ledger=membership,
            diagnostic_occurrences=(diagnostic,),
            service_views=(view,),
            service_ledger=ledger,
            planning_authority=authority if consumed else None,
            planning_receipts=receipts,
            typed_effect_owners=(),
            topology_issue_owner_ids=("axis:topology",),
            launch_observation_owner_ids=("axis:launch",),
            cost_observation_owner_ids=("axis:cost",),
            execution_observation_owner_ids=("axis:execution",),
        )

    @staticmethod
    def _not_ready_report() -> TileSightReadinessReport:
        return TileSightReadinessReport(
            request_id="legacy.request",
            readiness="not_ready",
            request_template=None,
            requested_scope=None,
            selected_region_ids=(),
            static_assembly_status="not_run",
            official_probe_status="not_run",
            calibration_requirements=(),
            non_executable_summary=None,
            probe_receipt=None,
            static_closure_receipt=None,
            evidence=LoweringEvidence(),
            blockers=(
                Diagnostic(
                    "DAG_SERVICE_PLANNING_TOKEN_MISSING",
                    "error",
                    "service planning token has not been produced",
                    category="unsupported",
                    stage="service_projection",
                    boundary="adapter.lowering.service",
                ),
            ),
        )

    def _axis_observations(self, *, service: str = "partial"):
        request = self.requests[0]
        scope = request.request_scope.value
        launch = (
            "complete" if scope == "full_native" else "projected_periodic_container"
        )
        execution = "complete" if scope == "full_native" else "not_requested"
        statuses = {
            "semantic": "complete",
            "work": "complete",
            "service": service,
            "topology": "complete",
            "launch": launch,
            "cost": "complete",
            "execution": execution,
        }
        return tuple(
            AxisStatusObservation(
                axis=axis,
                status=status,
                reason_code=(
                    "SERVICE_PLANNING_TOKEN_MISSING"
                    if axis == "service" and status != "complete"
                    else f"{axis.upper()}_{status.upper()}"
                ),
                occurrence_ids=(f"axis:{axis}",),
            )
            for axis, status in statuses.items()
        )

    def _observations(self, *, service: str = "partial", consumed: bool = False):
        inputs = self._inputs(consumed=consumed)
        assessment = build_capability_assessment(inputs)
        axes = self._axis_observations(service=service)
        envelope = wrap_readiness_report(
            inputs.request_key,
            self._not_ready_report(),
            consumed_static_observation_digest=static_observation_digest(axes),
            membership_ledger=inputs.membership_ledger,
        )
        observations = ResultObservationsV2(
            request_key=inputs.request_key,
            request_scope=inputs.request_key.request_scope.value,
            axis_observations=axes,
            capability_assessment=assessment,
            readiness_report=envelope,
            readiness_report_digest=envelope.digest,
            readiness_postcondition="passed",
            readiness_postcondition_reason=None,
            failure_error_code=None,
        )
        context = PreflightValidationContext(
            membership_ledger=inputs.membership_ledger,
            request_content_digest=inputs.request_key.digest,
            official_static_structure_digest=inputs.membership_ledger.static_structure_digest,
            execution_binding_digest=content_digest("execution-binding"),
            artifact_context_projector_id="tilelang.official-artifact-context",
            artifact_context_projector_version="1",
        )
        return inputs, observations, context

    def test_stage0_conflict_request_set_is_exact(self):
        self.assertEqual(len(self.requests), 19)
        self.assertTrue(
            all(item.request_scope.value == "full_native" for item in self.requests)
        )

    def test_published_stagea_manifest_round_trips_and_binds_generators(self):
        envelope = json.loads(STAGEA_PATH.read_text(encoding="utf-8"))
        self.assertEqual(
            envelope["payload_digest"], content_digest(envelope["payload"])
        )
        baseline = stagea_capability_baseline_from_payload(
            envelope["payload"], stage0=self.baseline
        )
        self.assertEqual(len(baseline.records), 19)
        self.assertEqual(envelope["payload"]["counts"]["diagnostic_subjects"], 22)
        self.assertEqual(envelope["payload"]["counts"]["guarded_accesses"], 64)
        for relative, digest in baseline.generator_source_digests:
            self.assertEqual(
                digest,
                hashlib.sha256((REPO_ROOT / relative).read_bytes()).hexdigest(),
            )
        calibration = json.loads(CALIBRATION_PATH.read_text(encoding="utf-8"))
        capture_a = CAPTURE_A.read_bytes()
        capture_b = CAPTURE_B.read_bytes()
        verified = verify_stagea_capability_payload(
            envelope["payload"],
            stage0=self.baseline,
            stage0_payload_digest=content_digest(
                json.loads(BASELINE_PATH.read_text(encoding="utf-8"))["payload"]
            ),
            primary_capture=json.loads(capture_a),
            repeat_capture=json.loads(capture_b),
            primary_capture_byte_digest=byte_digest(capture_a),
            repeat_capture_byte_digest=byte_digest(capture_b),
            conflict_classes=tuple(
                calibration["cost_closed_result_contract_failure"]["kernel_classes"]
            ),
            generator_source_digests=tuple(
                (relative, byte_digest((REPO_ROOT / relative).read_bytes()))
                for relative in GENERATOR_SOURCES
            ),
        )
        self.assertEqual(len(verified.records), 19)
        self.assertTrue(all(item.service_demand_count > 0 for item in verified.records))

    def test_trusted_loader_cannot_replace_capture_replay(self):
        envelope = json.loads(STAGEA_PATH.read_text(encoding="utf-8"))
        decoded = stagea_capability_baseline_from_payload(
            envelope["payload"], stage0=self.baseline
        )
        forged_record = replace(
            decoded.records[0],
            request_membership_digest=decoded.records[1].request_membership_digest,
        )
        records = (forged_record, *decoded.records[1:])
        forged = replace(
            decoded,
            records=records,
            capture_projection_digest=content_digest(
                tuple(sorted(item.digest for item in records))
            ),
        )
        forged_payload = forged.to_payload()
        stagea_capability_baseline_from_payload(forged_payload, stage0=self.baseline)
        calibration = json.loads(CALIBRATION_PATH.read_text(encoding="utf-8"))
        capture_a = CAPTURE_A.read_bytes()
        capture_b = CAPTURE_B.read_bytes()
        with self.assertRaisesRegex(ValueError, "replayed raw captures"):
            verify_stagea_capability_payload(
                forged_payload,
                stage0=self.baseline,
                stage0_payload_digest=content_digest(
                    json.loads(BASELINE_PATH.read_text(encoding="utf-8"))["payload"]
                ),
                primary_capture=json.loads(capture_a),
                repeat_capture=json.loads(capture_b),
                primary_capture_byte_digest=byte_digest(capture_a),
                repeat_capture_byte_digest=byte_digest(capture_b),
                conflict_classes=tuple(
                    calibration["cost_closed_result_contract_failure"]["kernel_classes"]
                ),
                generator_source_digests=tuple(
                    (relative, byte_digest((REPO_ROOT / relative).read_bytes()))
                    for relative in GENERATOR_SOURCES
                ),
            )

    def test_stagea_manifest_rejects_access_owner_or_digest_tamper(self):
        envelope = json.loads(STAGEA_PATH.read_text(encoding="utf-8"))
        payload = json.loads(json.dumps(envelope["payload"]))
        access = payload["records"][0]["subjects"][0]["guarded_accesses"][0]
        access["semantic_access_id"] = "access:forged"
        with self.assertRaisesRegex(ValueError, "digest is stale"):
            stagea_capability_baseline_from_payload(payload, stage0=self.baseline)
        self.assertEqual(
            {item.digest for item in self.requests},
            set(self.baseline.cost_closed_result_conflict_request_digests),
        )

    def test_access_key_rejects_cross_kernel_alternative(self):
        request, _alternative, _access, _demand = self._keys()
        other_request, other_alternative, _other_access, _other_demand = self._keys(1)
        self.assertNotEqual(request.kernel, other_request.kernel)
        with self.assertRaisesRegex(ValueError, "different owners"):
            GuardedAccessOccurrenceKey(
                kernel=request.kernel,
                semantic_access_id="access:0002",
                alternative_key=other_alternative,
            )

    def test_scope_side_table_rejects_resource_and_transport_forgery(self):
        view = self._view()
        with self.assertRaisesRegex(ValueError, "scope-side table"):
            replace(view, service_resource="hbm_read")
        with self.assertRaisesRegex(ValueError, "external transport"):
            replace(view, transport="tma", service_assumption="exact_logical_request")

    def test_ordinary_global_many_to_one_uses_ideal_coalesced_not_tma(self):
        _request, _alternative, access, _demand = self._keys()
        demand = ServiceDemandKey(access, "source.global.0", "read", 0)
        view = AccessServiceView(
            access_key=access,
            demand_key=demand,
            direction="read",
            side_role="source",
            side_scope="global",
            source_scope="global",
            target_scope=None,
            logical_elements=2048,
            logical_bytes=4096,
            request_status="complete",
            service_resource="hbm_read",
            transport="vector_ldst",
            address_mapping="proved_many_to_one",
            service_assumption="ideal_coalesced",
            assumption_ids=("achievable.ideal-coalesced.v1",),
            evidence_ids=("semantic-access:access:0002",),
        )
        self.assertEqual(view.transport, "vector_ldst")
        with self.assertRaisesRegex(ValueError, "role/direction"):
            replace(
                view,
                direction="write",
                demand_key=ServiceDemandKey(access, "source.global.0", "write", 0),
                service_resource="hbm_write",
                transport="tma",
                service_assumption="exact_logical_request",
            )

    def test_symbolic_modeled_service_retains_request_without_work(self):
        view = self._view()
        symbolic = replace(
            view,
            side_scope="global",
            source_scope="global",
            target_scope=None,
            logical_elements=SymbolicExpr("symbol", ("N",)),
            logical_bytes=SymbolicExpr("mul", (2, "N")),
            request_status="symbolic",
            service_resource="hbm_read",
            transport="vector_ldst",
            service_assumption="ideal_coalesced",
        )
        facet = ModeledServiceFacet(
            status="symbolic",
            request=(symbolic,),
            value=None,
            evidence_ids=("symbolic:N",),
            diagnostics=(
                Diagnostic(
                    "DAG_SERVICE_BYTES_SYMBOLIC",
                    "error",
                    "logical service bytes remain symbolic",
                ),
            ),
        )
        self.assertIsNone(facet.value)
        with self.assertRaisesRegex(ValueError, "requires a projection"):
            replace(facet, status="complete", diagnostics=())

    def test_raw_error_remains_blocking_without_typed_consumption(self):
        inputs = self._inputs(consumed=False)
        assessment = build_capability_assessment(inputs)
        self.assertFalse(assessment.achievable_latency_ready)
        self.assertEqual(inputs.diagnostic_occurrences[0].diagnostic.severity, "error")
        self.assertIn("achievable_latency", assessment.resolved_impacts[0].blocks)

    def test_demand_universe_cannot_be_omitted_by_caller(self):
        inputs = self._inputs()
        with self.assertRaisesRegex(
            ValueError, "exactly cover request demand universe"
        ):
            replace(inputs, service_views=())
        with self.assertRaisesRegex(ValueError, "exactly cover demand universe"):
            replace(inputs, service_ledger=())

    def test_arbitrary_digest_is_not_a_planning_token(self):
        view = self._view()
        with self.assertRaisesRegex(TypeError, "PlanningTokenReceipt"):
            ServiceConsumptionEntry.from_view(
                view,
                origin_phase_id="phase.operation.0001",
                status="consumed_by_origin_component",
                owner_id="tilelang.pointwise.generic.v2",
                owner_kind="origin_component",
                planning_token=content_digest("arbitrary"),  # type: ignore[arg-type]
                evidence_ids=("forged:planning",),
            )

    def test_typed_origin_consumption_resolves_only_achievable_block(self):
        with self.assertRaisesRegex(
            ValueError, "Stage P/C planning authority is not active"
        ):
            self._inputs(consumed=True)

    def test_planning_receipt_must_match_current_authority(self):
        with self.assertRaisesRegex(
            ValueError, "Stage P/C planning authority is not active"
        ):
            self._inputs(consumed=True)

    def test_assessment_rejects_stale_or_partial_ledger(self):
        inputs = self._inputs()
        assessment = build_capability_assessment(inputs)
        validate_capability_assessment(assessment, inputs)
        with self.assertRaisesRegex(ValueError, "exactly cover demand universe"):
            replace(inputs, service_ledger=())

    def test_stage_a_preflight_stops_at_service_before_readiness_or_cost(self):
        inputs, observations, context = self._observations(service="partial")
        preflight = derive_preflight(
            observations,
            assessment_inputs=inputs,
            context=context,
        )
        self.assertEqual(preflight.decision_status, "service_incomplete")
        self.assertFalse(preflight.official_call_allowed)
        self.assertEqual(preflight.expected_artifact_kind, "none")
        decision = finalize_result_decision(preflight, not_run_outcome(preflight))
        self.assertEqual(decision.overall_status, "service_incomplete")
        self.assertEqual(support_disposition(decision), "partial")
        with self.assertRaisesRegex(ValueError, "total function"):
            replace(
                preflight,
                decision_status="ready",
                official_call_allowed=True,
                expected_artifact_kind="full_native",
            )
        with self.assertRaisesRegex(ValueError, "overall status"):
            replace(decision, overall_status="invented")

    def test_complete_service_with_unresolved_assessment_is_capability_unresolved(self):
        inputs, observations, context = self._observations(service="complete")
        preflight = derive_preflight(
            observations,
            assessment_inputs=inputs,
            context=context,
        )
        self.assertEqual(preflight.decision_status, "capability_unresolved")
        self.assertEqual(
            preflight.blocking_occurrence_ids,
            (self._diagnostic().occurrence_id,),
        )

    def test_axis_membership_and_static_observation_tamper_are_rejected(self):
        inputs, observations, context = self._observations()
        forged_axes = (
            replace(
                observations.axis_observations[0], occurrence_ids=("axis:foreign",)
            ),
            *observations.axis_observations[1:],
        )
        forged = replace(observations, axis_observations=forged_axes)
        with self.assertRaisesRegex(ValueError, "stale static observations"):
            derive_preflight(forged, assessment_inputs=inputs, context=context)
        stale_envelope = replace(
            observations.readiness_report,
            consumed_static_observation_digest=content_digest("stale"),
        )
        stale = replace(
            observations,
            readiness_report=stale_envelope,
            readiness_report_digest=stale_envelope.digest,
        )
        with self.assertRaisesRegex(ValueError, "stale static observations"):
            derive_preflight(stale, assessment_inputs=inputs, context=context)

    def test_service_ledger_mirror_cannot_be_changed_with_outer_digest(self):
        inputs = self._inputs()
        entry = inputs.service_ledger[0]
        forged = replace(entry, source_scope="global")
        with self.assertRaisesRegex(ValueError, "does not mirror"):
            replace(inputs, service_ledger=(forged,))

    def test_readiness_matrix_rejects_not_run(self):
        _inputs, observations, _context = self._observations()
        with self.assertRaisesRegex(ValueError, "combination is illegal"):
            replace(observations, readiness_postcondition="not_run")

    def test_v2_codec_round_trips_assessment_and_preflight(self):
        inputs, observations, context = self._observations()
        preflight = derive_preflight(
            observations,
            assessment_inputs=inputs,
            context=context,
        )
        for value in (observations.capability_assessment, observations, preflight):
            self.assertEqual(
                decode_lowering_contract(encode_lowering_contract(value)),
                value,
            )

    def test_cross_request_outcome_is_rejected(self):
        inputs, observations, context = self._observations()
        preflight = derive_preflight(
            observations,
            assessment_inputs=inputs,
            context=context,
        )
        other = self.requests[1]
        foreign = replace(not_run_outcome(preflight), request_key=other)
        with self.assertRaisesRegex(ValueError, "another preflight"):
            finalize_result_decision(preflight, foreign)

    def test_ready_finalize_requires_matching_live_artifact(self):
        request = self.requests[0]
        binding = NativeExecutionBinding(
            ii_mode=None,
            unroll_threshold=None,
            max_inline_iterations=None,
            max_finite_iterations=None,
            cost_source=None,
            launch_name=None,
            launch_topology=None,
            multi_cta_policy=None,
            resident_schedule=None,
            resident_ctas_per_sm=None,
            boundary_policy=None,
            wave_policy=None,
            liveness_policy=None,
            small_tile=None,
            kernel_launch_s=None,
            host_dispatch_s=None,
            reject_proven_infeasible=None,
            provenance=(),
        )
        execution_digest = content_digest(asdict(binding))
        static_digest = content_digest("structure")
        membership_digest = content_digest("membership")
        assessment_digest = content_digest("assessment")
        readiness_digest = content_digest("readiness")
        artifact_context = content_digest(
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
        preflight = PreflightDecisionV2(
            request_key=request,
            request_scope="full_native",
            requested_capability="achievable_latency",
            request_content_digest=request.digest,
            official_static_structure_digest=static_digest,
            execution_binding_digest=execution_digest,
            request_membership_digest=membership_digest,
            artifact_context_projector_id="tilelang.official-artifact-context",
            artifact_context_projector_version="1",
            artifact_context_digest=artifact_context,
            decision_status="ready",
            semantic_status="complete",
            work_status="complete",
            service_status="complete",
            topology_status="complete",
            launch_status="complete",
            cost_status="complete",
            execution_status="complete",
            capability_assessment_digest=assessment_digest,
            blocking_occurrence_ids=(),
            primary_reason_code="PREFLIGHT_READY",
            readiness_report_digest=readiness_digest,
            readiness_state="complete_except_cost",
            expected_artifact_kind="full_native",
            official_call_allowed=True,
            error_code=None,
        )
        with self.assertRaisesRegex(
            ValueError, "artifact context digest is not canonical"
        ):
            replace(preflight, artifact_context_digest=content_digest("forged-context"))
        artifact = FullNativeArtifact(
            kernel_ir=object(),
            region_ir=object(),
            execution_binding=binding,
            native_result=object(),
            static_structure_digest=static_digest,
            kernel_body_s=1e-6,
            total_s=2e-6,
            per_work_unit_s=1e-6,
            resident_ctas_per_sm=1,
            effective_resident_ctas_per_sm=1,
            waves=1,
            producer_request_digest=request.digest,
            producer_artifact_context_digest=preflight.artifact_context_digest,
            producer_live_payload_digest=content_digest("fake-live-payload"),
        )
        metadata = OfficialArtifactMetadata(
            artifact_kind="full_native",
            artifact_digest=content_digest("fabricated-artifact"),
            artifact_digest_schema_version="official-artifact/v2",
            artifact_digest_projector_id="tilelang.official-artifact",
            artifact_digest_projector_version="2",
            request_key=request,
            artifact_context_digest=preflight.artifact_context_digest,
            evidence_ids=("fabricated:metadata",),
        )
        outcome = OfficialCallOutcome(
            request_key=request,
            authorized_preflight_digest=preflight.digest,
            performed=True,
            status="succeeded",
            candidate_artifact=metadata,
            artifact_postcondition="passed",
            primary_reason_code="FABRICATED_SUCCESS",
            error_code=None,
            evidence_ids=("fabricated:outcome",),
        )
        with self.assertRaisesRegex(ValueError, "unknown official call status"):
            replace(outcome, status="invented")  # type: ignore[arg-type]
        missing = finalize_result_decision(preflight, outcome)
        self.assertEqual(missing.overall_status, "failed")
        self.assertEqual(missing.error_code, "ARTIFACT_INVALID")
        rejected = finalize_result_decision(preflight, outcome, live_artifact=artifact)
        self.assertEqual(rejected.error_code, "ARTIFACT_INVALID")

    def test_capability_contract_snapshot_is_self_bound(self):
        snapshot = capability_contract_snapshot()
        digest = snapshot.pop("snapshot_digest")
        self.assertEqual(digest, content_digest(snapshot))
        self.assertEqual(
            canonical_request_id(self.requests[0]).split(".")[-1],
            self.requests[0].digest,
        )


if __name__ == "__main__":
    unittest.main()
