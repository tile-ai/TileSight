"""Versioned adapter-owned data contracts.

No type in this module stores a TileLang builder object or a TileSight model
object. That separation is the core maintenance boundary of the project.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal


SCHEMA_VERSION = "0.2"
PLAN_BUNDLE_SCHEMA_VERSION = "0.3"


@dataclass(frozen=True)
class Diagnostic:
    code: str
    severity: Literal["info", "warning", "error"]
    message: str
    source_path: str | None = None
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Provenance:
    tilelang_version: str
    tilelang_commit: str | None
    target_arch: str
    checkpoint: str
    specialization: dict[str, Any]
    structural_hash: str
    source_ref: str | None = None


@dataclass(frozen=True)
class IRComponentOccurrence:
    source_path: str
    node_type: str
    op_name: str | None
    field_summary: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CensusReport:
    schema_version: str
    node_type_counts: dict[str, int]
    call_op_counts: dict[str, int]
    annotation_key_counts: dict[str, int]
    memory_scope_counts: dict[str, int]
    occurrences: tuple[IRComponentOccurrence, ...]


@dataclass(frozen=True)
class IRSnapshot:
    prim_func: Any = field(repr=False, compare=False)
    entry_name: str = "main"
    provenance: Provenance | None = None
    script: str = ""


@dataclass(frozen=True)
class BufferPlan:
    id: str
    name: str
    shape: tuple[int | str, ...]
    dtype: str
    scope: str
    role: Literal["input", "output", "workspace", "unknown"]
    stable_id: str | None = None


@dataclass(frozen=True)
class LaunchPlan:
    grid: tuple[int | str, int | str, int | str]
    block: tuple[int | str, int | str, int | str]
    cluster: tuple[int | str, int | str, int | str] | None = None


@dataclass(frozen=True)
class LoopPlan:
    id: str
    parent_id: str | None
    kind: str
    extent: int | str
    thread_tag: str | None
    annotations: dict[str, Any]
    stable_id: str | None = None


@dataclass(frozen=True)
class RegionPlan:
    buffer_id: str
    ranges: tuple[tuple[int | str, int | str], ...]


@dataclass(frozen=True)
class FillOp:
    id: str
    source_path: str
    loop_ids: tuple[str, ...]
    destination: RegionPlan
    value: int | float | str
    stable_id: str | None = None
    kind: str = field(default="fill", init=False)


@dataclass(frozen=True)
class CopyOp:
    id: str
    source_path: str
    loop_ids: tuple[str, ...]
    source: RegionPlan
    destination: RegionPlan
    annotations: dict[str, Any]
    stable_id: str | None = None
    kind: str = field(default="copy", init=False)


@dataclass(frozen=True)
class MatmulOp:
    id: str
    source_path: str
    loop_ids: tuple[str, ...]
    lhs: RegionPlan
    rhs: RegionPlan
    accumulator: RegionPlan
    m: int
    n: int
    k: int
    tile_m: int
    tile_n: int
    tile_k: int
    warp_m: int
    warp_n: int
    warp_k: int
    transpose_a: bool
    transpose_b: bool
    stage_num: int
    mma_type: str
    stable_id: str | None = None
    kind: str = field(default="matmul", init=False)


@dataclass(frozen=True)
class ElementwiseOp:
    """A pointwise expression group recovered from one store expression."""

    id: str
    source_path: str
    loop_ids: tuple[str, ...]
    inputs: tuple[RegionPlan, ...]
    output: RegionPlan
    expression_ops: tuple[str, ...]
    element_count: int | str
    scalar_flops_per_element: float = 0.0
    sfu_ops_per_element: float = 0.0
    attributes: dict[str, Any] = field(default_factory=dict)
    stable_id: str | None = None
    kind: str = field(default="elementwise", init=False)


@dataclass(frozen=True)
class ReductionOp:
    """A reduction primitive without assigning it to a kernel family."""

    id: str
    source_path: str
    loop_ids: tuple[str, ...]
    source: RegionPlan
    destination: RegionPlan
    reducer: str
    reduction_extent: int | str
    output_elements: int | str
    cross_thread: bool | None = None
    reads_destination: bool = False
    attributes: dict[str, Any] = field(default_factory=dict)
    stable_id: str | None = None
    kind: str = field(default="reduction", init=False)


@dataclass(frozen=True)
class OpaqueOp:
    id: str
    source_path: str
    loop_ids: tuple[str, ...]
    original_op_name: str
    raw_summary: dict[str, Any]
    side_effects_known: bool = False
    referenced_buffer_ids: tuple[str, ...] = ()
    stable_id: str | None = None
    kind: str = field(default="opaque", init=False)


OperationPlan = FillOp | CopyOp | MatmulOp | ElementwiseOp | ReductionOp | OpaqueOp


@dataclass(frozen=True)
class DependencyEdge:
    source_op_id: str
    destination_op_id: str
    reason: Literal["raw", "war", "waw", "control", "opaque_barrier"]
    buffer_id: str | None = None


@dataclass(frozen=True)
class CoverageReport:
    total_components: int
    decoded_components: int
    opaque_components: int
    unsupported_components: int
    unknown_op_names: tuple[str, ...]
    unconsumed_annotations: tuple[str, ...]
    semantic_complete: bool
    dependency_complete: bool


@dataclass(frozen=True)
class KernelPlan:
    schema_version: str
    kernel_id: str
    provenance: Provenance
    launch: LaunchPlan
    buffers: tuple[BufferPlan, ...]
    loops: tuple[LoopPlan, ...]
    operations: tuple[OperationPlan, ...]
    dependencies: tuple[DependencyEdge, ...]
    schedule_attributes: dict[str, Any]
    coverage: CoverageReport
    diagnostics: tuple[Diagnostic, ...]


@dataclass(frozen=True)
class GemmModelInput:
    op_shape: tuple[int, int, int]
    tb_shape: tuple[int, int, int]
    wp_shape: tuple[int, int, int]
    stage_num: int
    mem_levels: dict[str, list[int | float]]
    mma_type: str
    batch: int = 1
    row_panel: int = 1
    column_panel: int | None = None
    raster_axis: str = "legacy"


# ---------------------------------------------------------------------------
# Extensible new-API analysis plan
# ---------------------------------------------------------------------------


FactSourceKind = Literal[
    "semantic_tir",
    "lowering_checkpoint",
    "generated_cuda",
    "binary_metadata",
    "runtime_query",
    "user_override",
    "decoded_fact",
    "enriched_fact",
    "compiled_fact",
    "user_assertion",
    "model_estimate",
    "conservative_fallback",
]


@dataclass(frozen=True)
class FactSource:
    kind: FactSourceKind
    extractor_id: str
    checkpoint: str | None = None
    confidence: Literal["exact", "high", "medium", "low"] = "high"
    details: dict[str, Any] = field(default_factory=dict)
    source_ref: str | None = None
    extractor_version: str | None = None


@dataclass(frozen=True)
class ExecutionDomainPlan:
    scope: str
    instances_per_cta: int = 1
    members_per_instance: int = 1
    provenance: str = "decoded"


@dataclass(frozen=True)
class WorkPlan:
    """Architecture-independent semantic work performed by one phase."""

    kind: str
    flops: float = 0.0
    bytes: float = 0.0
    engine: str | None = None
    attributes: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ScheduleBufferPlan:
    id: str
    scope: str
    shape: tuple[int | str, ...]
    dtype: str
    slots: int = 1
    execution_scope: str = "cta"
    semantic_buffer_id: str | None = None
    alias_group: str | None = None


@dataclass(frozen=True)
class SchedulePhasePlan:
    id: str
    actor_id: str
    work: WorkPlan
    read_buffer_ids: tuple[str, ...] = ()
    write_buffer_ids: tuple[str, ...] = ()
    semantic_op_ids: tuple[str, ...] = ()
    source_path: str | None = None


@dataclass(frozen=True)
class PhaseOccurrencePlan:
    phase_id: str
    window_offset: int = 0


@dataclass(frozen=True)
class ScheduleActorPlan:
    id: str
    role: str
    execution_scope: str = "unspecified"
    execution_domain: ExecutionDomainPlan | None = None
    phase_ids: tuple[str, ...] = ()
    sequence: tuple[PhaseOccurrencePlan, ...] = ()
    sequence_order: Literal["issue", "completion"] = "issue"


@dataclass(frozen=True)
class EventRefPlan:
    phase_id: str
    kind: Literal["start", "done"]


@dataclass(frozen=True)
class EventDependencyPlan:
    source: EventRefPlan
    target: EventRefPlan
    iteration_distance: int = 0
    lag_s: float = 0.0
    reason: str = "explicit"
    source_path: str | None = None


@dataclass(frozen=True)
class ScheduleStatePlan:
    id: str
    storage_buffer_id: str | None = None


@dataclass(frozen=True)
class StateCarryPlan:
    state_id: str
    source: EventRefPlan
    target: EventRefPlan
    iteration_distance: int
    lag_s: float = 0.0
    source_path: str | None = None


@dataclass(frozen=True)
class PipelineBufferPlan:
    buffer_id: str
    acquire: EventRefPlan
    release: EventRefPlan
    capacity: int
    minimum_residence_s: float = 0.0
    source_path: str | None = None


@dataclass(frozen=True)
class ResourceOrderPlan:
    """A source-defined cyclic hardware arbitration order.

    Actor program order is represented by ``ScheduleActorPlan.sequence``.
    Keeping this separate prevents a source statement order from silently
    becoming a fixed hardware resource order.
    """

    resource: str
    sequence: tuple[PhaseOccurrencePlan, ...]
    source: FactSource
    mode: Literal["fixed", "partial", "free"] = "fixed"


@dataclass(frozen=True)
class PeriodicLoopPlan:
    id: str
    iterations: int | str
    stages: int | None
    buffers: tuple[ScheduleBufferPlan, ...]
    actors: tuple[ScheduleActorPlan, ...]
    phases: tuple[SchedulePhasePlan, ...]
    dependencies: tuple[EventDependencyPlan, ...] = ()
    states: tuple[ScheduleStatePlan, ...] = ()
    carries: tuple[StateCarryPlan, ...] = ()
    pipeline_buffers: tuple[PipelineBufferPlan, ...] = ()
    fixed_resource_orders: tuple[ResourceOrderPlan, ...] = ()
    semantic_loop_id: str | None = None


@dataclass(frozen=True)
class PeriodicAxisPlan:
    loop_id: str
    ii_mode: Literal["resource_ii", "periodic_best", "periodic_worst"] = (
        "periodic_best"
    )
    summary_policy: Literal["auto", "inline", "macro"] = "auto"
    boundary_anchor_phase_id: str | None = None


@dataclass(frozen=True)
class PhaseRegionPlan:
    id: str
    phase_id: str
    label: str = ""
    kind: str = field(default="phase", init=False)


@dataclass(frozen=True)
class SequenceRegionPlan:
    id: str
    children: tuple["RegionTreePlan", ...]
    kind: str = field(default="sequence", init=False)


@dataclass(frozen=True)
class LoopRegionPlan:
    id: str
    trip_count: int | str
    body: "RegionTreePlan"
    prologue: "RegionTreePlan | None" = None
    epilogue: "RegionTreePlan | None" = None
    periodic_axis: PeriodicAxisPlan | None = None
    kind: str = field(default="loop", init=False)


RegionTreePlan = PhaseRegionPlan | SequenceRegionPlan | LoopRegionPlan


@dataclass(frozen=True)
class ScheduleCoverageReport:
    total_phases: int
    decoded_phases: int
    dependency_complete: bool
    buffer_lifetime_complete: bool
    resource_order_status: Literal[
        "fixed", "partially_fixed", "unconstrained", "unknown"
    ]
    unknown_phase_ids: tuple[str, ...] = ()
    diagnostics: tuple[Diagnostic, ...] = ()


@dataclass(frozen=True)
class SchedulePlan:
    """TileSight-independent temporal and recursive execution description."""

    schema_version: str
    launch_name: str
    work_grid: tuple[int | str, ...]
    scheduler: str
    cluster: tuple[int, ...]
    periodic_loops: tuple[PeriodicLoopPlan, ...]
    root_region: RegionTreePlan
    standalone_phases: tuple[SchedulePhasePlan, ...] = ()
    swizzle: dict[str, Any] = field(default_factory=dict)
    coverage: ScheduleCoverageReport | None = None
    extensions: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PhysicalThreadGroupPlan:
    role: str
    threads: int
    warps: int
    registers_per_thread: int | None
    register_allocation_kind: Literal["uniform", "setmaxnreg", "unknown"]
    source: FactSource


@dataclass(frozen=True)
class PhysicalInstructionGroupPlan:
    """A compiler-emitted instruction-family fingerprint, not a DAG node."""

    operation: str
    operand_mode: str
    instruction_shape: tuple[int, int, int]
    input_dtypes: tuple[str, ...]
    accumulator_dtype: str
    wait_group: int | None
    source_occurrences: int
    source: FactSource


@dataclass(frozen=True)
class PhysicalLaunchFacts:
    physical_grid: tuple[int | str, ...] | None
    physical_block: tuple[int, int, int] | None
    thread_groups: tuple[PhysicalThreadGroupPlan, ...] = ()
    instruction_groups: tuple[PhysicalInstructionGroupPlan, ...] = ()
    static_smem_bytes: int | None = None
    dynamic_smem_bytes: int | None = None
    cluster: tuple[int, ...] | None = None
    sources: tuple[FactSource, ...] = ()
    diagnostics: tuple[Diagnostic, ...] = ()
    extensions: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class OccupancyEstimate:
    resident_ctas_per_sm: int
    limiting_resources: tuple[str, ...]
    resource_limits: dict[str, int]
    source: FactSource


@dataclass(frozen=True)
class RealizedScheduleFacts:
    """Orders and synchronization recovered from a compiled implementation."""

    resource_orders: tuple[ResourceOrderPlan, ...] = ()
    synchronization_patterns: tuple[str, ...] = ()
    sources: tuple[FactSource, ...] = ()
    diagnostics: tuple[Diagnostic, ...] = ()
    extensions: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class AnalysisPlanBundle:
    schema_version: str
    semantic: KernelPlan
    schedule: SchedulePlan | None = None
    physical: PhysicalLaunchFacts | None = None
    occupancy: OccupancyEstimate | None = None
    realized_schedule: RealizedScheduleFacts | None = None
    diagnostics: tuple[Diagnostic, ...] = ()
    extensions: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ScheduleWitnessRecord:
    ii_s: float
    phase_starts_s: dict[str, float]
    resource_orders: dict[str, tuple[str, ...]]


@dataclass(frozen=True)
class OrderEnvelopeRecord:
    loop_id: str
    optimistic: ScheduleWitnessRecord
    pessimistic: ScheduleWitnessRecord
    resource_lower_bound_s: float
    recurrence_lower_bound_s: float
    credit_lower_bound_s: float
    search_complete: bool
    orderings_explored: int


@dataclass(frozen=True)
class EstimateRecord:
    scope: str
    order_policy: Literal["model_best", "model_worst", "fixed", "realized"]
    value_s: float


@dataclass(frozen=True)
class ProfileOutcome:
    """Serializable adapter result; never silently selects an interval midpoint."""

    status: Literal["complete", "incomplete", "invalid"]
    model_semantics: Literal[
        "model_feasible_order_envelope",
        "fixed_schedule_estimate",
        "structure_only",
    ]
    physical_attainability_validated: bool
    estimates: tuple[EstimateRecord, ...] = ()
    order_envelopes: tuple[OrderEnvelopeRecord, ...] = ()
    coverage: dict[str, Any] = field(default_factory=dict)
    assumptions: tuple[str, ...] = ()
    diagnostics: tuple[Diagnostic, ...] = ()
    provenance: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class AdapterProfileReport:
    census: CensusReport
    plan: AnalysisPlanBundle
    outcome: ProfileOutcome
    lowering_summary: dict[str, Any] = field(default_factory=dict)
