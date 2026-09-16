"""Canonical source bindings and execution-region data."""
from __future__ import annotations
from dataclasses import asdict, dataclass
from typing import Any, Literal
from .. import content_digest
from .partition import ParameterizedSelectorProof

@dataclass(frozen=True)
class SourceBinding:
    name: str
    value: int | float | bool | str
    source: str
    evidence_ids: tuple[str, ...]


@dataclass(frozen=True)
class PositionalScalarBinding:
    """One scalar runtime argument, indexed in the original PrimFunc ABI."""

    parameter_index: int
    name: str
    dtype: str
    value: int | float | bool
    evidence_ids: tuple[str, ...]


@dataclass(frozen=True)
class BufferShapeBinding:
    buffer_fact_id: str
    shape: tuple[int, ...]
    dtype: str
    source: str
    evidence_ids: tuple[str, ...]


@dataclass(frozen=True)
class ScalarBufferValueBinding:
    buffer_fact_id: str
    value: int | bool
    source: str
    evidence_ids: tuple[str, ...]
    fidelity: Literal["exact", "declared_scenario"] = "exact"


@dataclass(frozen=True)
class BranchDecision:
    control_fact_id: str
    outcome: Literal["true", "false", "unresolved"]
    source: str
    evidence_ids: tuple[str, ...]


@dataclass(frozen=True)
class SourceBindingContext:
    scalar_parameters: tuple[SourceBinding, ...]
    buffer_shapes: tuple[BufferShapeBinding, ...]
    scalar_buffer_values: tuple[ScalarBufferValueBinding, ...] = ()
    loop_variables: tuple[SourceBinding, ...] = ()
    branch_decisions: tuple[BranchDecision, ...] = ()
    evidence_ids: tuple[str, ...] = ()
    positional_scalars: tuple[PositionalScalarBinding, ...] = ()

    @property
    def scalar_values(self) -> dict[str, int | float | bool | str]:
        return {item.name: item.value for item in self.scalar_parameters}


@dataclass(frozen=True)
class PhaseOccurrence:
    occurrence_id: str
    phase_id: str
    parent_region_node_id: str
    source_region_ids: tuple[str, ...]


@dataclass(frozen=True)
class ExecutionRegionNode:
    node_id: str
    kind: Literal[
        "sequence",
        "phase",
        "finite_loop",
        "conditional",
        "periodic_loop",
        "persistent_loop",
    ]
    child_ids: tuple[str, ...]
    trip_count: int | None
    trip_count_expr_id: str | None
    source_region_ids: tuple[str, ...]
    source_phase_id: str | None = None


@dataclass(frozen=True)
class IterationRange:
    start: int
    stop_exclusive: int
    step: int
    source_loop_id: str
    equivalence_proof_ids: tuple[str, ...]

    @property
    def cardinality(self) -> int:
        return len(range(self.start, self.stop_exclusive, self.step))


@dataclass(frozen=True)
class ExecutionSegment:
    segment_id: str
    owner_axis_id: str
    parent_region_node_id: str
    predicate_expr_id: str | None
    iteration_domain: IterationRange
    trip_count: int
    work_timing_key: str
    equivalence_proof_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.iteration_domain.step == 0:
            raise ValueError("execution segment step cannot be zero")
        if self.trip_count != self.iteration_domain.cardinality:
            raise ValueError("execution segment trip count differs from its range")


@dataclass(frozen=True)
class ExecutionScenario:
    scenario_id: str
    predicate_control_ids: tuple[str, ...]
    active_region_ids: tuple[str, ...]
    active_phase_ids: tuple[str, ...]
    binding_evidence_ids: tuple[str, ...]
    mutual_exclusion_proof_ids: tuple[str, ...]
    exhaustive_proof_ids: tuple[str, ...]


@dataclass(frozen=True)
class TopologyDisposition:
    source_fact_id: str
    source_kind: Literal["dependency", "carry", "pipeline_buffer", "control"]
    disposition: Literal[
        "periodic_dependency",
        "periodic_token_or_lifetime",
        "region_source_order",
        "scenario_predicate",
        "segment_boundary",
        "structurally_redundant",
    ]
    source_phase_ids: tuple[str, ...]
    target_phase_ids: tuple[str, ...]
    source_event_kind: Literal["start", "done", "none"]
    target_event_kind: Literal["start", "done", "none"]
    iteration_distance: int
    capacity: int | str | None
    evidence_ids: tuple[str, ...]
    proof: str
    condition_expr_id: str | None = None
    condition_dependency_kinds: tuple[
        Literal["parameter", "axis", "memory_state", "effect", "unresolved"],
        ...,
    ] = ()
    launch_invariance_proof_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class ExecutionRegionPlan:
    root_region_id: str
    nodes: tuple[ExecutionRegionNode, ...]
    occurrences: tuple[PhaseOccurrence, ...]
    multiplicity_entry_ids: tuple[str, ...]
    multiplicity_digest: str
    finite_region_axis_ids: tuple[str, ...]
    periodic_axis_ids: tuple[str, ...]
    segments: tuple[ExecutionSegment, ...]
    scenarios: tuple[ExecutionScenario, ...]
    topology: tuple[TopologyDisposition, ...]
    topology_expected_fact_ids: tuple[str, ...]
    topology_digest: str
    serial_policy_reasons: tuple[str, ...]
    assumptions: tuple[str, ...]
    persistent_policy: Literal[
        "not_applicable", "native_assignment", "serial_source"
    ] = "not_applicable"
    persistent_policy_evidence_ids: tuple[str, ...] = ()
    persistent_policy_reason: str | None = None
    branch_partition_proofs: tuple[ParameterizedSelectorProof, ...] = ()

    def __post_init__(self) -> None:
        actual = tuple(item.source_fact_id for item in self.topology)
        if len(actual) != len(set(actual)):
            raise ValueError("topology disposition contains duplicate source facts")
        if set(actual) != set(self.topology_expected_fact_ids):
            raise ValueError("topology disposition is not an exact source-fact cover")

    def digest(self) -> str:
        return content_digest(asdict(self))

