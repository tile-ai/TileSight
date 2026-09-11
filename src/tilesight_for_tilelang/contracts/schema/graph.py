"""Canonical contracts schema graph definitions."""
from __future__ import annotations

from dataclasses import dataclass
from dataclasses import field
from dataclasses import fields
from tilesight_for_tilelang.contracts.core import Diagnostic
from tilesight_for_tilelang.contracts.core import FactSource
from tilesight_for_tilelang.contracts.schema.common import CoverageState
from tilesight_for_tilelang.contracts.schema.common import _deep_immutable
from tilesight_for_tilelang.contracts.schema.common import _duplicate_ids
from tilesight_for_tilelang.contracts.schema.common import _require_choice
from tilesight_for_tilelang.contracts.schema.common import _require_instance_tuple
from tilesight_for_tilelang.contracts.schema.physical import SemanticPhysicalBinding
from tilesight_for_tilelang.contracts.schema.semantic import SemanticDependencyKind
from typing import Literal


CompletionSemantics = Literal[
    "synchronous", "issue", "async_completion", "barrier_completion", "unknown"
]


ResolvedActorRole = Literal["producer", "consumer", "mixed", "generic"]


ResolvedRegionKind = Literal[
    "kernel",
    "sequence",
    "loop",
    "periodic_loop",
    "persistent_loop",
    "branch",
    "actor",
    "native",
    "operation",
    "physical_only",
    "unknown",
]


GraphHintKind = Literal[
    "periodic_region",
    "actor_binding",
    "phase_grouping",
    "boundary_anchor",
    "resource_order",
]


GraphHintPolicy = Literal["require", "prefer"]


ResolvedResourceKind = Literal[
    "tensor_core",
    "cuda_core",
    "sfu",
    "tma",
    "shared_memory",
    "tensor_memory",
    "l2",
    "dram",
    "barrier",
]


ResolvedResourceOrderPolicy = Literal["fixed", "selected", "preferred"]


DerivedEvidenceStatus = Literal["exact", "symbolic", "unknown"]


PhaseGroupingRationale = Literal[
    "shared_iteration",
    "producer_consumer_pipeline",
    "explicit_sequence",
    "physical_fusion_candidate",
    "unknown",
]


def _require_derived_status(value: DerivedEvidenceStatus) -> None:
    _require_choice("derived evidence status", value, {"exact", "symbolic", "unknown"})


def _known_extent(value: int | str) -> bool:
    return (type(value) is int and value > 0) or (
        type(value) is str
        and bool(value.strip())
        and value.strip().lower() != "unknown"
    )


@dataclass(frozen=True)
class LogicalMultiplicityEvidence:
    logical_shape: tuple[int | str, ...]
    logical_count: int | str
    operation_ids: tuple[str, ...]
    axis_ids: tuple[str, ...]
    status: DerivedEvidenceStatus
    kind: Literal["logical_multiplicity"] = field(
        init=False, default="logical_multiplicity"
    )

    def __post_init__(self) -> None:
        _require_derived_status(self.status)
        if not self.logical_shape or not self.operation_ids:
            raise ValueError("logical multiplicity requires shape and operations")
        if _duplicate_ids(self.operation_ids) or _duplicate_ids(self.axis_ids):
            raise ValueError("logical multiplicity operation/axis ids must be unique")
        if not all(
            _known_extent(item) for item in self.logical_shape
        ) or not _known_extent(self.logical_count):
            raise ValueError(
                "logical multiplicity cannot encode unknown/non-positive work"
            )
        if self.status == "exact" and (
            not all(type(item) is int for item in self.logical_shape)
            or type(self.logical_count) is not int
        ):
            raise ValueError(
                "exact logical multiplicity requires concrete integer work"
            )
        if (
            all(type(item) is int for item in self.logical_shape)
            and type(self.logical_count) is int
        ):
            product = 1
            for item in self.logical_shape:
                product *= item
            if product != self.logical_count:
                raise ValueError("logical multiplicity count must equal shape product")


@dataclass(frozen=True)
class AccessCanonicalizationEvidence:
    access_id: str
    canonical_buffer_id: str
    canonical_index_expr_ids: tuple[str, ...]
    status: DerivedEvidenceStatus
    kind: Literal["access_canonicalization"] = field(
        init=False, default="access_canonicalization"
    )

    def __post_init__(self) -> None:
        _require_derived_status(self.status)
        if not self.access_id or not self.canonical_buffer_id:
            raise ValueError("access canonicalization requires access and buffer")
        if _duplicate_ids(self.canonical_index_expr_ids):
            raise ValueError("canonical index expression ids must be unique")


@dataclass(frozen=True)
class ContractionDomainEvidence:
    operation_id: str
    operand_access_ids: tuple[str, ...]
    result_access_ids: tuple[str, ...]
    batch_axis_ids: tuple[str, ...]
    free_axis_ids: tuple[str, ...]
    reduction_axis_ids: tuple[str, ...]
    status: DerivedEvidenceStatus
    kind: Literal["contraction_domain"] = field(
        init=False, default="contraction_domain"
    )

    def __post_init__(self) -> None:
        _require_derived_status(self.status)
        if not self.operation_id or not self.operand_access_ids:
            raise ValueError("contraction domain requires operation and operands")
        if not self.free_axis_ids or not self.reduction_axis_ids:
            raise ValueError("contraction domain requires free and reduction axes")
        for label, values in (
            ("operand access", self.operand_access_ids),
            ("result access", self.result_access_ids),
            ("batch axis", self.batch_axis_ids),
            ("free axis", self.free_axis_ids),
            ("reduction axis", self.reduction_axis_ids),
        ):
            if _duplicate_ids(values):
                raise ValueError(f"contraction {label} ids must be unique")
        axis_sets = (
            set(self.batch_axis_ids),
            set(self.free_axis_ids),
            set(self.reduction_axis_ids),
        )
        if any(
            left & right
            for index, left in enumerate(axis_sets)
            for right in axis_sets[index + 1 :]
        ):
            raise ValueError("contraction batch/free/reduction axes must be disjoint")


@dataclass(frozen=True)
class ActorIntentEvidence:
    region_id: str
    control_id: str
    mode_expr_id: str
    role: ResolvedActorRole
    status: DerivedEvidenceStatus
    kind: Literal["actor_intent"] = field(init=False, default="actor_intent")

    def __post_init__(self) -> None:
        _require_derived_status(self.status)
        _require_choice(
            "derived actor role",
            self.role,
            {"producer", "consumer", "mixed", "generic"},
        )


@dataclass(frozen=True)
class MmaLoweringPolicyEvidence:
    operation_id: str
    thread_axis_ids: tuple[str, ...]
    target_arch: str
    instruction_identity: str
    warp_tile: tuple[int, int, int]
    thread_count: int
    status: DerivedEvidenceStatus
    kind: Literal["mma_lowering_policy"] = field(
        init=False, default="mma_lowering_policy"
    )

    def __post_init__(self) -> None:
        _require_derived_status(self.status)
        if (
            not self.operation_id
            or not self.target_arch
            or not self.instruction_identity
        ):
            raise ValueError(
                "MMA lowering policy evidence requires normalized identities"
            )
        if any(
            not item or item.strip() != item
            for item in (self.target_arch, self.instruction_identity)
        ):
            raise ValueError("MMA lowering policy identities must be normalized")
        if len(self.warp_tile) != 3 or any(item <= 0 for item in self.warp_tile):
            raise ValueError("MMA lowering policy requires a positive rank-3 warp tile")
        if self.thread_count <= 0:
            raise ValueError("MMA lowering policy requires a positive thread count")
        if not self.thread_axis_ids or _duplicate_ids(self.thread_axis_ids):
            raise ValueError("MMA lowering policy requires unique thread axes")
        if self.status != "exact":
            raise ValueError("registered lowering-policy evidence must be exact")


@dataclass(frozen=True)
class DependencyDerivationEvidence:
    source_fact_ids: tuple[str, ...]
    target_fact_ids: tuple[str, ...]
    dependency_kind: SemanticDependencyKind
    iteration_distance: int
    status: DerivedEvidenceStatus
    kind: Literal["dependency"] = field(init=False, default="dependency")

    def __post_init__(self) -> None:
        _require_derived_status(self.status)
        _require_choice(
            "derived dependency kind",
            self.dependency_kind,
            {
                "read_after_write",
                "write_after_read",
                "write_after_write",
                "control",
                "token",
                "barrier",
                "loop_carried",
                "program_order",
            },
        )
        if not self.source_fact_ids or not self.target_fact_ids:
            raise ValueError("derived dependency requires source and target facts")
        if _duplicate_ids(self.source_fact_ids) or _duplicate_ids(self.target_fact_ids):
            raise ValueError("derived dependency endpoint ids must be unique")
        if self.dependency_kind == "loop_carried":
            if self.iteration_distance <= 0:
                raise ValueError(
                    "loop-carried derived dependency requires positive distance"
                )
        elif self.iteration_distance != 0:
            raise ValueError("non-loop derived dependency requires zero distance")


@dataclass(frozen=True)
class CompletionDerivationEvidence:
    target_fact_ids: tuple[str, ...]
    semantics: CompletionSemantics
    status: DerivedEvidenceStatus
    kind: Literal["completion"] = field(init=False, default="completion")

    def __post_init__(self) -> None:
        _require_derived_status(self.status)
        _require_choice(
            "derived completion semantics",
            self.semantics,
            {
                "synchronous",
                "issue",
                "async_completion",
                "barrier_completion",
                "unknown",
            },
        )
        if not self.target_fact_ids:
            raise ValueError("derived completion requires target facts")
        if _duplicate_ids(self.target_fact_ids):
            raise ValueError("derived completion target ids must be unique")
        if self.semantics == "unknown" and self.status != "unknown":
            raise ValueError("unknown completion semantics requires unknown status")


@dataclass(frozen=True)
class StateDerivationEvidence:
    state_access_ids: tuple[str, ...]
    semantic_loop_ids: tuple[str, ...]
    status: DerivedEvidenceStatus
    kind: Literal["state"] = field(init=False, default="state")

    def __post_init__(self) -> None:
        _require_derived_status(self.status)
        if not self.state_access_ids:
            raise ValueError("derived state requires semantic accesses")
        if _duplicate_ids(self.state_access_ids) or _duplicate_ids(
            self.semantic_loop_ids
        ):
            raise ValueError("derived state access/loop ids must be unique")


@dataclass(frozen=True)
class UnknownDerivedEvidence:
    reason: str
    status: Literal["unknown"] = field(init=False, default="unknown")
    kind: Literal["unknown"] = field(init=False, default="unknown")

    def __post_init__(self) -> None:
        if not self.reason:
            raise ValueError("unknown derived evidence requires a reason")


DerivedEvidencePayload = (
    LogicalMultiplicityEvidence
    | AccessCanonicalizationEvidence
    | ContractionDomainEvidence
    | ActorIntentEvidence
    | MmaLoweringPolicyEvidence
    | DependencyDerivationEvidence
    | CompletionDerivationEvidence
    | StateDerivationEvidence
    | UnknownDerivedEvidence
)


@dataclass(frozen=True)
class DerivedEvidenceRecord:
    id: str
    producer_id: str
    producer_version: str
    input_fact_ids: tuple[str, ...]
    payload: DerivedEvidencePayload
    confidence: float

    def __post_init__(self) -> None:
        if not self.id or not self.input_fact_ids:
            raise ValueError("derived evidence requires id and input facts")
        if _duplicate_ids(self.input_fact_ids):
            raise ValueError("derived evidence input fact ids must be unique")
        if not self.producer_id or not self.producer_version:
            raise ValueError("derived evidence requires producer identity and version")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("derived evidence confidence must be in [0, 1]")
        allowed_payload_types = (
            LogicalMultiplicityEvidence,
            AccessCanonicalizationEvidence,
            ContractionDomainEvidence,
            ActorIntentEvidence,
            MmaLoweringPolicyEvidence,
            DependencyDerivationEvidence,
            CompletionDerivationEvidence,
            StateDerivationEvidence,
            UnknownDerivedEvidence,
        )
        if type(self.payload) not in allowed_payload_types:
            raise TypeError("derived evidence requires a frozen typed payload")
        object.__setattr__(self, "payload", _deep_immutable(self.payload))

    @property
    def kind(self) -> str:
        return self.payload.kind


@dataclass(frozen=True)
class CandidateScheduleAction:
    id: str
    semantic_region_ids: tuple[str, ...]
    operation_ids: tuple[str, ...] = ()
    access_ids: tuple[str, ...] = ()
    control_ids: tuple[str, ...] = ()
    requested_completion_semantics: CompletionSemantics = "unknown"
    candidate_actor_ids: tuple[str, ...] = ()
    evidence_ids: tuple[str, ...] = ()
    producer_id: str = ""
    producer_version: str = ""

    def __post_init__(self) -> None:
        _require_choice(
            "candidate completion semantics",
            self.requested_completion_semantics,
            {
                "synchronous",
                "issue",
                "async_completion",
                "barrier_completion",
                "unknown",
            },
        )
        if not self.producer_id or not self.producer_version:
            raise ValueError("candidate action requires producer identity and version")
        if not (
            self.semantic_region_ids
            or self.operation_ids
            or self.access_ids
            or self.control_ids
        ):
            raise ValueError("candidate action requires at least one semantic origin")
        for label, values in (
            ("semantic region", self.semantic_region_ids),
            ("operation", self.operation_ids),
            ("access", self.access_ids),
            ("control", self.control_ids),
            ("actor", self.candidate_actor_ids),
            ("evidence", self.evidence_ids),
        ):
            if _duplicate_ids(values):
                raise ValueError(f"candidate action {label} ids must be unique")


@dataclass(frozen=True)
class PhaseGroupingEvidence:
    id: str
    action_ids: tuple[str, ...]
    semantic_fact_ids: tuple[str, ...]
    derived_evidence_ids: tuple[str, ...]
    rationale: PhaseGroupingRationale
    source: FactSource
    producer_id: str
    producer_version: str
    physical_binding_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require_choice(
            "phase grouping rationale",
            self.rationale,
            {
                "shared_iteration",
                "producer_consumer_pipeline",
                "explicit_sequence",
                "physical_fusion_candidate",
                "unknown",
            },
        )
        if not self.id or len(self.action_ids) < 2:
            raise ValueError("phase grouping evidence requires id and multiple actions")
        if not (
            self.semantic_fact_ids
            or self.derived_evidence_ids
            or self.physical_binding_ids
        ):
            raise ValueError("phase grouping evidence requires supporting facts")
        if not self.producer_id or not self.producer_version:
            raise ValueError(
                "phase grouping evidence requires producer identity/version"
            )
        for label, values in (
            ("action", self.action_ids),
            ("semantic fact", self.semantic_fact_ids),
            ("derived evidence", self.derived_evidence_ids),
            ("physical binding", self.physical_binding_ids),
        ):
            if _duplicate_ids(values):
                raise ValueError(f"phase grouping {label} ids must be unique")


@dataclass(frozen=True)
class GraphConstructionHint:
    id: str
    kind: GraphHintKind
    target_semantic_fact_ids: tuple[str, ...]
    source: FactSource
    ordered_target_ids: tuple[str, ...] = ()
    resource: ResolvedResourceKind | None = None
    policy: GraphHintPolicy | None = None

    def __post_init__(self) -> None:
        _require_choice(
            "graph hint kind",
            self.kind,
            {
                "periodic_region",
                "actor_binding",
                "phase_grouping",
                "boundary_anchor",
                "resource_order",
            },
        )
        if not self.target_semantic_fact_ids:
            raise ValueError("graph construction hint requires semantic targets")
        if self.kind == "resource_order":
            if (
                not self.ordered_target_ids
                or self.resource is None
                or self.policy is None
            ):
                raise ValueError(
                    "resource-order hint requires ordered targets, resource, and policy"
                )
            _require_choice(
                "graph hint resource",
                self.resource,
                {
                    "tensor_core",
                    "cuda_core",
                    "sfu",
                    "tma",
                    "shared_memory",
                    "tensor_memory",
                    "l2",
                    "dram",
                    "barrier",
                },
            )
            _require_choice("graph hint policy", self.policy, {"require", "prefer"})
        elif (
            self.ordered_target_ids
            or self.resource is not None
            or self.policy is not None
        ):
            raise ValueError(
                "only resource-order hints may carry order/resource/policy fields"
            )
        object.__setattr__(self, "source", _deep_immutable(self.source))


@dataclass(frozen=True)
class AcceptedGraphConstructionHints:
    hints: tuple[GraphConstructionHint, ...] = ()
    rejected_hint_ids: tuple[str, ...] = ()
    diagnostics: tuple[Diagnostic, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "hints", _deep_immutable(self.hints))
        object.__setattr__(
            self, "rejected_hint_ids", _deep_immutable(self.rejected_hint_ids)
        )
        object.__setattr__(self, "diagnostics", _deep_immutable(self.diagnostics))
        _require_instance_tuple(
            "AcceptedGraphConstructionHints.hints", self.hints, GraphConstructionHint
        )
        _require_instance_tuple(
            "AcceptedGraphConstructionHints.diagnostics", self.diagnostics, Diagnostic
        )


@dataclass(frozen=True)
class ResolvedActor:
    id: str
    role: ResolvedActorRole
    binding_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require_choice(
            "resolved actor role",
            self.role,
            {"producer", "consumer", "mixed", "generic"},
        )


@dataclass(frozen=True)
class ResolvedPhase:
    id: str
    actor_id: str
    semantic_region_ids: tuple[str, ...]
    candidate_action_ids: tuple[str, ...] = ()
    physical_group_ids: tuple[str, ...] = ()
    binding_ids: tuple[str, ...] = ()
    grouping_evidence_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.candidate_action_ids and not self.physical_group_ids:
            raise ValueError(
                "resolved phase requires candidate-action or physical-group origin"
            )
        for label, values in (
            ("semantic region", self.semantic_region_ids),
            ("candidate action", self.candidate_action_ids),
            ("physical group", self.physical_group_ids),
            ("binding", self.binding_ids),
            ("grouping evidence", self.grouping_evidence_ids),
        ):
            if _duplicate_ids(values):
                raise ValueError(f"resolved phase {label} ids must be unique")


@dataclass(frozen=True)
class ResolvedDependency:
    id: str
    source_phase_id: str
    target_phase_id: str
    kind: SemanticDependencyKind
    evidence_ids: tuple[str, ...]
    iteration_distance: int = 0

    def __post_init__(self) -> None:
        _require_choice(
            "resolved dependency kind",
            self.kind,
            {
                "read_after_write",
                "write_after_read",
                "write_after_write",
                "control",
                "token",
                "barrier",
                "loop_carried",
                "program_order",
            },
        )
        if not self.evidence_ids:
            raise ValueError("resolved dependency requires input evidence")
        if self.kind == "loop_carried":
            if self.iteration_distance <= 0:
                raise ValueError("loop-carried dependency requires positive distance")
        elif self.iteration_distance != 0:
            raise ValueError("non-loop-carried dependency requires zero distance")
        if self.source_phase_id == self.target_phase_id and self.kind != "loop_carried":
            raise ValueError("only loop-carried dependencies may be self edges")


@dataclass(frozen=True)
class ResolvedState:
    id: str
    region_id: str
    phase_ids: tuple[str, ...]
    semantic_fact_ids: tuple[str, ...]
    evidence_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.phase_ids or not self.semantic_fact_ids or not self.evidence_ids:
            raise ValueError(
                "resolved state requires phases, semantic facts, and evidence"
            )
        for values in (self.phase_ids, self.semantic_fact_ids, self.evidence_ids):
            if _duplicate_ids(values):
                raise ValueError("resolved state references must be unique")


@dataclass(frozen=True)
class ResolvedCarry:
    id: str
    state_id: str
    source_phase_id: str
    target_phase_id: str
    iteration_distance: int
    evidence_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.iteration_distance <= 0 or not self.evidence_ids:
            raise ValueError("resolved carry requires positive distance and evidence")
        if _duplicate_ids(self.evidence_ids):
            raise ValueError("resolved carry evidence must be unique")


@dataclass(frozen=True)
class ResolvedPipelineBuffer:
    id: str
    semantic_buffer_ids: tuple[str, ...]
    producer_phase_ids: tuple[str, ...]
    consumer_phase_ids: tuple[str, ...]
    capacity: int | str | None
    evidence_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        if not (
            self.semantic_buffer_ids
            and self.producer_phase_ids
            and self.consumer_phase_ids
            and self.evidence_ids
        ):
            raise ValueError(
                "resolved pipeline buffer requires buffers, producers, consumers, and evidence"
            )
        if type(self.capacity) is int and self.capacity <= 0:
            raise ValueError("resolved pipeline buffer capacity must be positive")
        for values in (
            self.semantic_buffer_ids,
            self.producer_phase_ids,
            self.consumer_phase_ids,
            self.evidence_ids,
        ):
            if _duplicate_ids(values):
                raise ValueError("resolved pipeline buffer references must be unique")


@dataclass(frozen=True)
class ResolvedResourceOrder:
    id: str
    resource: ResolvedResourceKind
    phase_ids: tuple[str, ...]
    policy: ResolvedResourceOrderPolicy
    evidence_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        _require_choice(
            "resolved resource",
            self.resource,
            {
                "tensor_core",
                "cuda_core",
                "sfu",
                "tma",
                "shared_memory",
                "tensor_memory",
                "l2",
                "dram",
                "barrier",
            },
        )
        _require_choice(
            "resolved resource order policy",
            self.policy,
            {"fixed", "selected", "preferred"},
        )
        if not self.phase_ids or not self.evidence_ids:
            raise ValueError("resolved resource order requires phases and evidence")
        if _duplicate_ids(self.phase_ids) or _duplicate_ids(self.evidence_ids):
            raise ValueError("resolved resource order phases/evidence must be unique")


@dataclass(frozen=True)
class ResolvedCompiledConstraintWitness:
    id: str
    compiled_constraint_id: str
    phase_ids: tuple[str, ...]
    outcome: Literal["preserved", "selected"]
    supporting_dependency_ids: tuple[str, ...] = ()
    supporting_binding_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require_choice(
            "compiled constraint witness outcome",
            self.outcome,
            {"preserved", "selected"},
        )
        if not self.id or not self.compiled_constraint_id or not self.phase_ids:
            raise ValueError("compiled constraint witness requires ids and phases")
        for label, values in (
            ("phase", self.phase_ids),
            ("dependency", self.supporting_dependency_ids),
            ("binding", self.supporting_binding_ids),
        ):
            if _duplicate_ids(values):
                raise ValueError(
                    f"compiled constraint witness {label} ids must be unique"
                )


@dataclass(frozen=True)
class PeriodicRegionAnnotation:
    id: str
    resolved_region_id: str
    semantic_loop_ids: tuple[str, ...]
    iterations: int | None
    iterations_expr_id: str | None = None
    stages: int | None = None
    boundary_anchor_phase_id: str | None = None
    selection_evidence_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if _duplicate_ids(self.semantic_loop_ids):
            raise ValueError("periodic semantic loop IDs must be unique")
        if _duplicate_ids(self.selection_evidence_ids):
            raise ValueError("periodic selection evidence IDs must be unique")
        if self.iterations is not None and self.iterations_expr_id is not None:
            raise ValueError(
                "periodic annotation cannot have both an iteration count and expression"
            )
        if self.iterations is not None and self.iterations <= 0:
            raise ValueError("periodic annotation iterations must be positive")
        if self.stages is not None and self.stages <= 0:
            raise ValueError("periodic annotation stages must be positive")


@dataclass(frozen=True)
class ResolvedExecutionRegion:
    id: str
    kind: ResolvedRegionKind
    parent_id: str | None
    child_ids: tuple[str, ...] = ()
    semantic_region_ids: tuple[str, ...] = ()
    phase_ids: tuple[str, ...] = ()
    physical_group_ids: tuple[str, ...] = ()
    periodic_annotation_id: str | None = None

    def __post_init__(self) -> None:
        _require_choice(
            "resolved execution region kind",
            self.kind,
            {
                "kernel",
                "sequence",
                "loop",
                "periodic_loop",
                "persistent_loop",
                "branch",
                "actor",
                "native",
                "operation",
                "physical_only",
                "unknown",
            },
        )


@dataclass(frozen=True)
class ResolvedScheduleGraph:
    schema_version: str
    resolver_id: str
    resolver_version: str
    semantic_root_region_id: str
    root_execution_region_id: str
    execution_regions: tuple[ResolvedExecutionRegion, ...] = ()
    periodic_annotations: tuple[PeriodicRegionAnnotation, ...] = ()
    phases: tuple[ResolvedPhase, ...] = ()
    actors: tuple[ResolvedActor, ...] = ()
    dependencies: tuple[ResolvedDependency, ...] = ()
    states: tuple[ResolvedState, ...] = ()
    carries: tuple[ResolvedCarry, ...] = ()
    pipeline_buffers: tuple[ResolvedPipelineBuffer, ...] = ()
    resource_orders: tuple[ResolvedResourceOrder, ...] = ()
    compiled_constraint_witnesses: tuple[ResolvedCompiledConstraintWitness, ...] = ()
    bindings: tuple[SemanticPhysicalBinding, ...] = ()
    consumed_action_ids: tuple[str, ...] = ()
    unresolved_action_ids: tuple[str, ...] = ()
    consumed_grouping_evidence_ids: tuple[str, ...] = ()
    unresolved_grouping_evidence_ids: tuple[str, ...] = ()
    consumed_physical_group_ids: tuple[str, ...] = ()
    unknown_physical_group_ids: tuple[str, ...] = ()
    unresolved_thread_group_ids: tuple[str, ...] = ()
    unresolved_binding_candidate_ids: tuple[str, ...] = ()
    unresolved_carry_fact_ids: tuple[str, ...] = ()
    consumed_internal_dependency_evidence_ids: tuple[str, ...] = ()
    unresolved_dependency_evidence_ids: tuple[str, ...] = ()
    unresolved_graph_hint_ids: tuple[str, ...] = ()
    unresolved_periodic_loop_ids: tuple[str, ...] = ()
    unresolved_state_evidence_ids: tuple[str, ...] = ()
    unresolved_compiled_constraint_ids: tuple[str, ...] = ()
    coverage_state: CoverageState = "partial"
    diagnostics: tuple[Diagnostic, ...] = ()

    def __post_init__(self) -> None:
        _require_choice(
            "resolved graph coverage state",
            self.coverage_state,
            {"complete", "partial", "failed"},
        )
        if not self.resolver_id or not self.resolver_version:
            raise ValueError("resolved graph requires resolver identity and version")
        for label, values in (
            ("consumed action", self.consumed_action_ids),
            ("unresolved action", self.unresolved_action_ids),
            ("consumed grouping evidence", self.consumed_grouping_evidence_ids),
            ("unresolved grouping evidence", self.unresolved_grouping_evidence_ids),
            ("consumed physical group", self.consumed_physical_group_ids),
            ("unknown physical group", self.unknown_physical_group_ids),
            ("unresolved thread group", self.unresolved_thread_group_ids),
            (
                "unresolved binding candidate",
                self.unresolved_binding_candidate_ids,
            ),
            ("unresolved carry fact", self.unresolved_carry_fact_ids),
            (
                "consumed internal dependency evidence",
                self.consumed_internal_dependency_evidence_ids,
            ),
            (
                "unresolved dependency evidence",
                self.unresolved_dependency_evidence_ids,
            ),
            ("unresolved graph hint", self.unresolved_graph_hint_ids),
            ("unresolved periodic loop", self.unresolved_periodic_loop_ids),
            ("unresolved state evidence", self.unresolved_state_evidence_ids),
            (
                "unresolved compiled constraint",
                self.unresolved_compiled_constraint_ids,
            ),
        ):
            if _duplicate_ids(values):
                raise ValueError(f"resolved {label} ids must be unique")
        for item in fields(self):
            if item.name not in {
                "schema_version",
                "resolver_id",
                "resolver_version",
                "semantic_root_region_id",
                "root_execution_region_id",
                "coverage_state",
            }:
                object.__setattr__(
                    self, item.name, _deep_immutable(getattr(self, item.name))
                )
        type_contracts = (
            ("execution_regions", self.execution_regions, ResolvedExecutionRegion),
            (
                "periodic_annotations",
                self.periodic_annotations,
                PeriodicRegionAnnotation,
            ),
            ("phases", self.phases, ResolvedPhase),
            ("actors", self.actors, ResolvedActor),
            ("dependencies", self.dependencies, ResolvedDependency),
            ("states", self.states, ResolvedState),
            ("carries", self.carries, ResolvedCarry),
            ("pipeline_buffers", self.pipeline_buffers, ResolvedPipelineBuffer),
            ("resource_orders", self.resource_orders, ResolvedResourceOrder),
            (
                "compiled_constraint_witnesses",
                self.compiled_constraint_witnesses,
                ResolvedCompiledConstraintWitness,
            ),
            ("bindings", self.bindings, SemanticPhysicalBinding),
            ("diagnostics", self.diagnostics, Diagnostic),
        )
        for label, value, expected in type_contracts:
            _require_instance_tuple(f"ResolvedScheduleGraph.{label}", value, expected)
