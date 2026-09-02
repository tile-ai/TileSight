"""Stage-A evidence projection for the 19 frozen result-conflict requests."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

from .contracts import content_digest
from .coverage_contracts import LoweringRequestKey, RequestRole, Stage0Baseline
from .lowering.capability import (
    AccessDemandMembership,
    AccessServiceView,
    AlternativeOccurrenceKey,
    AxisStatusObservation,
    CapabilityAssessmentInputs,
    DiagnosticOccurrence,
    GuardedAccessOccurrenceKey,
    PreflightValidationContext,
    RequestMembershipLedger,
    ResultObservationsV2,
    ServiceConsumptionEntry,
    ServiceDemandKey,
    build_capability_assessment,
    capability_contract_snapshot,
    derive_preflight,
    finalize_result_decision,
    not_run_outcome,
    static_observation_digest,
    wrap_readiness_report,
)
from .lowering.contracts import LoweringEvidence, TileSightReadinessReport
from .models import Diagnostic

STAGEA_BASELINE_SCHEMA_VERSION = "tileops-latency-stagea-capability/v1"
POINTWISE_DIAGNOSTIC = "DAG_WORK_POINTWISE_ADDRESS_NONINJECTIVE"


def _require_text(label: str, value: str) -> None:
    if type(value) is not str or not value or value.strip() != value:
        raise ValueError(f"{label} must be a non-empty normalized string")


def _require_digest(label: str, value: str) -> None:
    if (
        type(value) is not str
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{label} must be a lowercase SHA-256 digest")


@dataclass(frozen=True)
class StageAConflictSubject:
    operation_id: str
    diagnostic_code: str
    raw_access_status: str
    guarded_access_keys: tuple[GuardedAccessOccurrenceKey, ...]
    access_scopes: tuple[str, ...]
    evidence_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        _require_text("conflict operation ID", self.operation_id)
        if self.diagnostic_code != POINTWISE_DIAGNOSTIC:
            raise ValueError("Stage A conflict subject has an unexpected diagnostic")
        if self.raw_access_status != "unsupported":
            raise ValueError("Stage A must retain the raw unsupported proof status")
        if not self.guarded_access_keys:
            raise ValueError("conflict subject requires guarded access keys")
        access_ids = tuple(item.semantic_access_id for item in self.guarded_access_keys)
        if len(access_ids) != len(set(access_ids)):
            raise ValueError("conflict subject contains duplicate access IDs")
        if any(
            item.alternative_key.operation_id != self.operation_id
            or item.alternative_key.guard_path
            for item in self.guarded_access_keys
        ):
            raise ValueError(
                "Stage A conflict access is not the observed unconditional operation"
            )
        if not self.access_scopes or len(self.access_scopes) != len(
            set(self.access_scopes)
        ):
            raise ValueError("conflict access scopes must be a unique non-empty tuple")
        if not self.evidence_ids or len(self.evidence_ids) != len(
            set(self.evidence_ids)
        ):
            raise ValueError("conflict evidence IDs must be a unique non-empty tuple")

    @property
    def digest(self) -> str:
        return content_digest(asdict(self))


@dataclass(frozen=True)
class StageAConflictRecord:
    request: LoweringRequestKey
    subjects: tuple[StageAConflictSubject, ...]
    expected_service_status: str = "partial"
    expected_preflight_status: str = "service_incomplete"
    official_call_allowed: bool = False
    request_membership_digest: str = ""
    capability_assessment_digest: str = ""
    preflight_digest: str = ""
    result_decision_digest: str = ""
    service_demand_count: int = 0

    def __post_init__(self) -> None:
        if self.request.request_role is not RequestRole.KERNEL_LATENCY:
            raise ValueError("Stage A conflict must bind a kernel-latency request")
        if not self.subjects:
            raise ValueError("Stage A conflict record requires diagnostic subjects")
        subject_ids = tuple(item.digest for item in self.subjects)
        if len(subject_ids) != len(set(subject_ids)):
            raise ValueError("Stage A conflict record contains duplicate subjects")
        if any(
            access.kernel != self.request.kernel
            for subject in self.subjects
            for access in subject.guarded_access_keys
        ):
            raise ValueError(
                "Stage A conflict subject belongs to another request kernel"
            )
        expected = ("partial", "service_incomplete", False)
        observed = (
            self.expected_service_status,
            self.expected_preflight_status,
            self.official_call_allowed,
        )
        if observed != expected:
            raise ValueError(
                "Stage A must fail closed before P/C planning tokens exist"
            )
        for label in (
            "request_membership_digest",
            "capability_assessment_digest",
            "preflight_digest",
            "result_decision_digest",
        ):
            _require_digest(label, getattr(self, label))
        if type(self.service_demand_count) is not int or self.service_demand_count <= 0:
            raise ValueError("Stage A requires a positive real service demand count")

    @property
    def digest(self) -> str:
        return content_digest(
            {
                "request_digest": self.request.digest,
                "subjects": tuple(item.digest for item in self.subjects),
                "expected_service_status": self.expected_service_status,
                "expected_preflight_status": self.expected_preflight_status,
                "official_call_allowed": self.official_call_allowed,
                "request_membership_digest": self.request_membership_digest,
                "capability_assessment_digest": self.capability_assessment_digest,
                "preflight_digest": self.preflight_digest,
                "result_decision_digest": self.result_decision_digest,
                "service_demand_count": self.service_demand_count,
            }
        )


@dataclass(frozen=True)
class StageACapabilityBaseline:
    source_stage0_payload_digest: str
    primary_capture_byte_digest: str
    repeat_capture_byte_digest: str
    capture_projection_digest: str
    capability_contract_snapshot_digest: str
    generator_source_digests: tuple[tuple[str, str], ...]
    records: tuple[StageAConflictRecord, ...]

    def __post_init__(self) -> None:
        for label in (
            "source_stage0_payload_digest",
            "primary_capture_byte_digest",
            "repeat_capture_byte_digest",
            "capture_projection_digest",
            "capability_contract_snapshot_digest",
        ):
            _require_digest(label, getattr(self, label))
        if (
            self.capability_contract_snapshot_digest
            != capability_contract_snapshot()["snapshot_digest"]
        ):
            raise ValueError("Stage A baseline uses a foreign capability contract")
        paths = tuple(item[0] for item in self.generator_source_digests)
        if not paths or len(paths) != len(set(paths)):
            raise ValueError(
                "Stage A generator source paths must be unique and non-empty"
            )
        for path, digest in self.generator_source_digests:
            _require_text("Stage A generator source path", path)
            _require_digest("Stage A generator source digest", digest)
        if len(self.records) != 19:
            raise ValueError("Stage A baseline requires exactly 19 conflict requests")
        request_ids = tuple(item.request.digest for item in self.records)
        if len(request_ids) != len(set(request_ids)):
            raise ValueError("Stage A baseline contains duplicate requests")

    def to_payload(self) -> dict[str, Any]:
        records = []
        for record in sorted(self.records, key=lambda item: item.request.digest):
            subjects = []
            for subject in sorted(record.subjects, key=lambda item: item.operation_id):
                subjects.append(
                    {
                        "operation_id": subject.operation_id,
                        "diagnostic_code": subject.diagnostic_code,
                        "raw_access_status": subject.raw_access_status,
                        "guarded_accesses": [
                            {
                                "semantic_access_id": item.semantic_access_id,
                                "access_key_digest": item.digest,
                                "alternative_key_digest": item.alternative_key.digest,
                            }
                            for item in sorted(
                                subject.guarded_access_keys,
                                key=lambda value: value.semantic_access_id,
                            )
                        ],
                        "access_scopes": list(subject.access_scopes),
                        "evidence_ids": list(subject.evidence_ids),
                        "subject_digest": subject.digest,
                    }
                )
            records.append(
                {
                    "request_digest": record.request.digest,
                    "kernel_class": record.request.kernel.entry_attempt.kernel_class,
                    "compiled_kernel_digest": record.request.kernel.digest,
                    "subjects": subjects,
                    "expected_service_status": record.expected_service_status,
                    "expected_preflight_status": record.expected_preflight_status,
                    "official_call_allowed": record.official_call_allowed,
                    "request_membership_digest": record.request_membership_digest,
                    "capability_assessment_digest": record.capability_assessment_digest,
                    "preflight_digest": record.preflight_digest,
                    "result_decision_digest": record.result_decision_digest,
                    "service_demand_count": record.service_demand_count,
                    "record_digest": record.digest,
                }
            )
        return {
            "schema_version": STAGEA_BASELINE_SCHEMA_VERSION,
            "source_stage0_payload_digest": self.source_stage0_payload_digest,
            "primary_capture_byte_digest": self.primary_capture_byte_digest,
            "repeat_capture_byte_digest": self.repeat_capture_byte_digest,
            "capture_projection_digest": self.capture_projection_digest,
            "capability_contract_snapshot_digest": self.capability_contract_snapshot_digest,
            "generator_source_digests": [
                list(item) for item in self.generator_source_digests
            ],
            "records": records,
            "counts": {
                "requests": len(records),
                "diagnostic_subjects": sum(len(item.subjects) for item in self.records),
                "guarded_accesses": sum(
                    len(subject.guarded_access_keys)
                    for item in self.records
                    for subject in item.subjects
                ),
                "official_calls_allowed": sum(
                    item.official_call_allowed for item in self.records
                ),
                "service_demands": sum(
                    item.service_demand_count for item in self.records
                ),
            },
        }


def _stagea_v2_chain(
    request: LoweringRequestKey,
    subjects: tuple[StageAConflictSubject, ...],
    raw_accesses: Mapping[str, Mapping[str, Any]],
) -> tuple[str, str, str, str, int]:
    """Execute the real Stage-A V2 path without inventing a planning token."""

    diagnostics = []
    views = []
    memberships = []
    phase_ids = []
    for subject in subjects:
        phase_id = f"phase.{subject.operation_id}"
        phase_ids.append(phase_id)
        diagnostics.append(
            DiagnosticOccurrence.build(
                kernel=request.kernel,
                owner_axis="work",
                diagnostic=Diagnostic(
                    POINTWISE_DIAGNOSTIC,
                    "error",
                    "address map is not proved injective over Work axes",
                    category="unsupported",
                    stage="work_interpret",
                    boundary="adapter.lowering.work",
                ),
                origin_operation_ids=(subject.operation_id,),
                origin_phase_ids=(phase_id,),
                subject_access_keys=subject.guarded_access_keys,
                subject_effect_ids=(),
                subject_topology_occurrence_ids=(),
                subject_launch_ids=(),
                subject_component_ids=(),
                subject_cost_ids=(),
                subject_execution_ids=(),
                evidence_ids=subject.evidence_ids,
            )
        )
        for ordinal, access_key in enumerate(subject.guarded_access_keys):
            raw = raw_accesses[access_key.semantic_access_id]
            direction = str(raw["access_kind"])
            raw_scope = str(raw["buffer_scope"])
            scope = "shared" if raw_scope in {"shared", "dynamic_shared"} else raw_scope
            if scope not in {"global", "shared", "fragment", "local", "scalar_state"}:
                scope = "unknown"
            demand = ServiceDemandKey(
                access_key=access_key,
                scope_side_id=f"value.{scope}.{ordinal}",
                direction=direction,
                side_ordinal=ordinal,
            )
            if scope == "global":
                transport, assumption = "vector_ldst", "ideal_coalesced"
            elif scope == "shared":
                transport, assumption = "vector_ldst", "ideal_bank_conflict_free"
            elif scope in {"fragment", "local", "scalar_state"}:
                transport, assumption = "intra_actor", "component_internal"
            else:
                transport, assumption = "unresolved", "unresolved"
            evidence_ids = (
                f"semantic-access:{access_key.semantic_access_id}",
                *subject.evidence_ids,
            )
            view = AccessServiceView(
                access_key=access_key,
                demand_key=demand,
                direction=direction,
                side_role="value",
                side_scope=scope,
                source_scope=scope if direction == "read" else None,
                target_scope=scope if direction == "write" else None,
                logical_elements=None,
                logical_bytes=None,
                request_status="unresolved",
                service_resource={
                    ("global", "read"): "hbm_read",
                    ("global", "write"): "hbm_write",
                    ("shared", "read"): "smem_read",
                    ("shared", "write"): "smem_write",
                    ("fragment", "read"): "fragment_read",
                    ("fragment", "write"): "fragment_write",
                    ("local", "read"): "local_read",
                    ("local", "write"): "local_write",
                    ("scalar_state", "read"): "scalar_state_read",
                    ("scalar_state", "write"): "scalar_state_write",
                    ("unknown", "read"): "unresolved",
                    ("unknown", "write"): "unresolved",
                }[(scope, direction)],
                transport=transport,
                address_mapping="unresolved",
                service_assumption=assumption,
                assumption_ids=(f"achievable.{assumption}.v1",)
                if assumption != "unresolved"
                else (),
                evidence_ids=tuple(dict.fromkeys(evidence_ids)),
            )
            views.append(view)
            memberships.append(
                AccessDemandMembership(
                    access_key=access_key,
                    raw_access_digest=content_digest(dict(raw)),
                    demand_keys=(demand,),
                    evidence_ids=(f"semantic-access:{access_key.semantic_access_id}",),
                )
            )
    axis_ids = tuple(
        (axis, (f"stagea-axis:{axis}:{request.digest}",))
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
        root_subject_ids=(request.subject_selector_key,),
        phase_occurrence_ids=tuple(sorted(set(phase_ids))),
        call_occurrence_ids=(),
        access_memberships=tuple(
            sorted(memberships, key=lambda item: item.access_key.digest)
        ),
        diagnostic_occurrence_ids=tuple(
            sorted(item.occurrence_id for item in diagnostics)
        ),
        axis_occurrence_ids=axis_ids,
        static_structure_digest=content_digest(
            {
                "request": request.digest,
                "phases": tuple(sorted(set(phase_ids))),
                "accesses": tuple(sorted(raw_accesses)),
            }
        ),
        evidence_ids=("stagea:real-capture-membership",),
    )
    ledger = tuple(
        ServiceConsumptionEntry.from_view(
            view,
            origin_phase_id=f"phase.{view.access_key.alternative_key.operation_id}",
            status="unresolved",
            owner_id=None,
            owner_kind="unresolved",
            planning_token=None,
            evidence_ids=(f"service-unresolved:{view.demand_key.digest}",),
        )
        for view in views
    )
    axis_map = membership.axis_map
    inputs = CapabilityAssessmentInputs(
        request_key=request,
        membership_ledger=membership,
        diagnostic_occurrences=tuple(diagnostics),
        service_views=tuple(views),
        service_ledger=ledger,
        planning_authority=None,
        planning_receipts=(),
        typed_effect_owners=(),
        topology_issue_owner_ids=axis_map["topology"],
        launch_observation_owner_ids=axis_map["launch"],
        cost_observation_owner_ids=axis_map["cost"],
        execution_observation_owner_ids=axis_map["execution"],
    )
    assessment = build_capability_assessment(inputs)
    statuses = {
        "semantic": "complete",
        "work": "complete",
        "service": "partial",
        "topology": "complete",
        "launch": "complete",
        "cost": "complete",
        "execution": "complete",
    }
    axes = tuple(
        AxisStatusObservation(
            axis=axis,
            status=status,
            reason_code=(
                "SERVICE_PLANNING_TOKEN_MISSING"
                if axis == "service"
                else f"{axis.upper()}_{status.upper()}"
            ),
            occurrence_ids=axis_map[axis],
        )
        for axis, status in statuses.items()
    )
    report = TileSightReadinessReport(
        request_id="stagea.replaced-by-wrapper",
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
    envelope = wrap_readiness_report(
        request,
        report,
        consumed_static_observation_digest=static_observation_digest(axes),
        membership_ledger=membership,
    )
    observations = ResultObservationsV2(
        request_key=request,
        request_scope="full_native",
        axis_observations=axes,
        capability_assessment=assessment,
        readiness_report=envelope,
        readiness_report_digest=envelope.digest,
        readiness_postcondition="passed",
        readiness_postcondition_reason=None,
        failure_error_code=None,
    )
    context = PreflightValidationContext(
        membership_ledger=membership,
        request_content_digest=request.digest,
        official_static_structure_digest=membership.static_structure_digest,
        execution_binding_digest=content_digest(
            (request.digest, "stagea.execution-binding")
        ),
        artifact_context_projector_id="tilelang.official-artifact-context",
        artifact_context_projector_version="1",
    )
    preflight = derive_preflight(
        observations, assessment_inputs=inputs, context=context
    )
    if (
        preflight.decision_status != "service_incomplete"
        or preflight.official_call_allowed
    ):
        raise ValueError("real Stage-A request did not stop at service_incomplete")
    decision = finalize_result_decision(preflight, not_run_outcome(preflight))
    if decision.overall_status != "service_incomplete":
        raise ValueError("real Stage-A result did not preserve service_incomplete")
    return (
        membership.digest,
        assessment.digest,
        preflight.digest,
        decision.digest,
        len(views),
    )


def _capture_projection(
    baseline: Stage0Baseline,
    capture: Mapping[str, Any],
    conflict_classes: tuple[str, ...],
) -> tuple[StageAConflictRecord, ...]:
    if capture.get("stage0_environment_identity_digest") != baseline.environment.digest:
        raise ValueError("Stage A capture uses a foreign Stage-0 environment")
    observations = capture.get("profile_observations")
    if not isinstance(observations, list):
        raise TypeError("Stage A capture lacks profile observations")
    by_class = {item.get("kernel_class"): item for item in observations}
    if len(by_class) != len(observations):
        raise ValueError("Stage A capture contains duplicate kernel observations")
    product_by_class = {
        item.kernel.entry_attempt.kernel_class: item
        for item in baseline.requests
        if item.request_role is RequestRole.KERNEL_LATENCY
    }
    records = []
    for kernel_class in conflict_classes:
        request = product_by_class.get(kernel_class)
        observation = by_class.get(kernel_class)
        if request is None or observation is None:
            raise ValueError(f"Stage A conflict identity is missing for {kernel_class}")
        work = observation.get("work_facet_audit")
        access_audit = observation.get("semantic_access_audit")
        semantic = observation.get("stage0_semantic_universe")
        if (
            not isinstance(work, Mapping)
            or not isinstance(access_audit, Mapping)
            or not isinstance(semantic, Mapping)
        ):
            raise TypeError(f"Stage A evidence is incomplete for {kernel_class}")
        semantic_access_ids = {
            item["id"]
            for item in semantic.get("accesses", ())
            if isinstance(item, Mapping)
        }
        access_by_operation = {
            item["operation_id"]: {
                access["access_id"]: access
                for access in item.get("accesses", ())
                if isinstance(access, Mapping)
            }
            for item in access_audit.get("operations", ())
            if isinstance(item, Mapping)
        }
        subjects = []
        for item in work.get("operations", ()):
            access = item.get("access", {})
            codes = tuple(access.get("diagnostic_codes", ()))
            if POINTWISE_DIAGNOSTIC not in codes:
                continue
            operation_id = str(item["operation_id"])
            unproved_ids = tuple(access.get("value", {}).get("unproved_access_ids", ()))
            if not unproved_ids or not set(unproved_ids) <= semantic_access_ids:
                raise ValueError("Stage A diagnostic lost its semantic access subjects")
            operation_accesses = access_by_operation.get(operation_id, {})
            if not set(unproved_ids) <= set(operation_accesses):
                raise ValueError(
                    "Stage A diagnostic subjects belong to another operation"
                )
            alternative = AlternativeOccurrenceKey(
                kernel=request.kernel,
                operation_id=operation_id,
                guard_path=(),
            )
            keys = tuple(
                GuardedAccessOccurrenceKey(
                    kernel=request.kernel,
                    semantic_access_id=access_id,
                    alternative_key=alternative,
                )
                for access_id in sorted(unproved_ids)
            )
            scopes = tuple(
                sorted(
                    {
                        str(operation_accesses[item]["buffer_scope"])
                        for item in unproved_ids
                    }
                )
            )
            subjects.append(
                StageAConflictSubject(
                    operation_id=operation_id,
                    diagnostic_code=POINTWISE_DIAGNOSTIC,
                    raw_access_status=str(access.get("status")),
                    guarded_access_keys=keys,
                    access_scopes=scopes,
                    evidence_ids=tuple(sorted(access.get("evidence_ids", ()))),
                )
            )
        if not subjects:
            raise ValueError(
                f"Stage A conflict has no pointwise diagnostic subjects: {kernel_class}"
            )
        selected_raw_accesses = {
            access.semantic_access_id: access_by_operation[subject.operation_id][
                access.semantic_access_id
            ]
            for subject in subjects
            for access in subject.guarded_access_keys
        }
        chain = _stagea_v2_chain(
            request,
            tuple(subjects),
            selected_raw_accesses,
        )
        records.append(
            StageAConflictRecord(
                request=request,
                subjects=tuple(subjects),
                request_membership_digest=chain[0],
                capability_assessment_digest=chain[1],
                preflight_digest=chain[2],
                result_decision_digest=chain[3],
                service_demand_count=chain[4],
            )
        )
    expected = set(baseline.cost_closed_result_conflict_request_digests)
    actual = {item.request.digest for item in records}
    if actual != expected:
        raise ValueError(
            "Stage A request set differs from the frozen Stage-0 conflict set"
        )
    return tuple(records)


def build_stagea_capability_baseline(
    *,
    stage0: Stage0Baseline,
    stage0_payload_digest: str,
    primary_capture: Mapping[str, Any],
    repeat_capture: Mapping[str, Any],
    primary_capture_byte_digest: str,
    repeat_capture_byte_digest: str,
    conflict_classes: tuple[str, ...],
    generator_source_digests: tuple[tuple[str, str], ...],
) -> StageACapabilityBaseline:
    primary = _capture_projection(stage0, primary_capture, conflict_classes)
    repeat = _capture_projection(stage0, repeat_capture, conflict_classes)
    if primary != repeat:
        raise ValueError("Stage A conflict projection is not repeatable")
    projection_digest = content_digest(tuple(sorted(item.digest for item in primary)))
    return StageACapabilityBaseline(
        source_stage0_payload_digest=stage0_payload_digest,
        primary_capture_byte_digest=primary_capture_byte_digest,
        repeat_capture_byte_digest=repeat_capture_byte_digest,
        capture_projection_digest=projection_digest,
        capability_contract_snapshot_digest=capability_contract_snapshot()[
            "snapshot_digest"
        ],
        generator_source_digests=generator_source_digests,
        records=primary,
    )


def stagea_capability_baseline_from_payload(
    payload: Mapping[str, Any], *, stage0: Stage0Baseline
) -> StageACapabilityBaseline:
    """Decode a trusted payload and validate its internal canonical form.

    This does not prove capture provenance.  Publication/tests must use
    :func:`verify_stagea_capability_payload` with the two raw captures.
    """

    if payload.get("schema_version") != STAGEA_BASELINE_SCHEMA_VERSION:
        raise ValueError("unsupported Stage-A capability baseline schema")
    request_by_digest = {item.digest: item for item in stage0.requests}
    records = []
    for value in payload.get("records", ()):
        if not isinstance(value, Mapping):
            raise TypeError("Stage-A record must be an object")
        request = request_by_digest.get(value.get("request_digest"))
        if request is None:
            raise ValueError("Stage-A record references a foreign request")
        if (
            value.get("kernel_class") != request.kernel.entry_attempt.kernel_class
            or value.get("compiled_kernel_digest") != request.kernel.digest
        ):
            raise ValueError("Stage-A record changed its compiled owner")
        subjects = []
        for subject_value in value.get("subjects", ()):
            if not isinstance(subject_value, Mapping):
                raise TypeError("Stage-A conflict subject must be an object")
            operation_id = str(subject_value["operation_id"])
            alternative = AlternativeOccurrenceKey(
                kernel=request.kernel,
                operation_id=operation_id,
                guard_path=(),
            )
            accesses = []
            for access_value in subject_value.get("guarded_accesses", ()):
                access = GuardedAccessOccurrenceKey(
                    kernel=request.kernel,
                    semantic_access_id=str(access_value["semantic_access_id"]),
                    alternative_key=alternative,
                )
                if (
                    access_value.get("access_key_digest") != access.digest
                    or access_value.get("alternative_key_digest") != alternative.digest
                ):
                    raise ValueError("Stage-A guarded access digest is stale")
                accesses.append(access)
            subject = StageAConflictSubject(
                operation_id=operation_id,
                diagnostic_code=str(subject_value["diagnostic_code"]),
                raw_access_status=str(subject_value["raw_access_status"]),
                guarded_access_keys=tuple(accesses),
                access_scopes=tuple(subject_value.get("access_scopes", ())),
                evidence_ids=tuple(subject_value.get("evidence_ids", ())),
            )
            if subject_value.get("subject_digest") != subject.digest:
                raise ValueError("Stage-A conflict subject digest is stale")
            subjects.append(subject)
        record = StageAConflictRecord(
            request=request,
            subjects=tuple(subjects),
            expected_service_status=str(value["expected_service_status"]),
            expected_preflight_status=str(value["expected_preflight_status"]),
            official_call_allowed=value["official_call_allowed"],
            request_membership_digest=str(value["request_membership_digest"]),
            capability_assessment_digest=str(value["capability_assessment_digest"]),
            preflight_digest=str(value["preflight_digest"]),
            result_decision_digest=str(value["result_decision_digest"]),
            service_demand_count=value["service_demand_count"],
        )
        if value.get("record_digest") != record.digest:
            raise ValueError("Stage-A conflict record digest is stale")
        records.append(record)
    baseline = StageACapabilityBaseline(
        source_stage0_payload_digest=str(payload["source_stage0_payload_digest"]),
        primary_capture_byte_digest=str(payload["primary_capture_byte_digest"]),
        repeat_capture_byte_digest=str(payload["repeat_capture_byte_digest"]),
        capture_projection_digest=str(payload["capture_projection_digest"]),
        capability_contract_snapshot_digest=str(
            payload["capability_contract_snapshot_digest"]
        ),
        generator_source_digests=tuple(
            tuple(item) for item in payload.get("generator_source_digests", ())
        ),
        records=tuple(records),
    )
    if baseline.capture_projection_digest != content_digest(
        tuple(sorted(item.digest for item in baseline.records))
    ):
        raise ValueError("Stage-A capture projection digest is stale")
    if {item.request.digest for item in baseline.records} != set(
        stage0.cost_closed_result_conflict_request_digests
    ):
        raise ValueError("Stage-A request set differs from the Stage-0 conflict set")
    if baseline.to_payload() != dict(payload):
        raise ValueError("Stage-A derived counts or canonical ordering are stale")
    return baseline


def verify_stagea_capability_payload(
    payload: Mapping[str, Any],
    *,
    stage0: Stage0Baseline,
    stage0_payload_digest: str,
    primary_capture: Mapping[str, Any],
    repeat_capture: Mapping[str, Any],
    primary_capture_byte_digest: str,
    repeat_capture_byte_digest: str,
    conflict_classes: tuple[str, ...],
    generator_source_digests: tuple[tuple[str, str], ...],
) -> StageACapabilityBaseline:
    """Replay both captures and require byte-for-byte canonical payload equality."""

    stagea_capability_baseline_from_payload(payload, stage0=stage0)
    rebuilt = build_stagea_capability_baseline(
        stage0=stage0,
        stage0_payload_digest=stage0_payload_digest,
        primary_capture=primary_capture,
        repeat_capture=repeat_capture,
        primary_capture_byte_digest=primary_capture_byte_digest,
        repeat_capture_byte_digest=repeat_capture_byte_digest,
        conflict_classes=conflict_classes,
        generator_source_digests=generator_source_digests,
    )
    if rebuilt.to_payload() != dict(payload):
        raise ValueError("Stage-A payload differs from replayed raw captures")
    return rebuilt


__all__ = [
    "POINTWISE_DIAGNOSTIC",
    "STAGEA_BASELINE_SCHEMA_VERSION",
    "StageACapabilityBaseline",
    "StageAConflictRecord",
    "StageAConflictSubject",
    "build_stagea_capability_baseline",
    "stagea_capability_baseline_from_payload",
    "verify_stagea_capability_payload",
]
