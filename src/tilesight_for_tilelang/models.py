"""Versioned adapter-owned data contracts.

No type in this module stores a TileLang builder object or a TileSight model
object. That separation is the core maintenance boundary of the project.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any, Literal


SCHEMA_VERSION = "0.2"
PLAN_BUNDLE_SCHEMA_VERSION = "0.3"
REPORT_SCHEMA_VERSION = "0.3"


@dataclass(frozen=True)
class Diagnostic:
    code: str
    severity: Literal["info", "warning", "error"]
    message: str
    source_path: str | None = None
    details: dict[str, Any] = field(default_factory=dict)
    category: Literal[
        "user",
        "environment",
        "compilation",
        "unsupported",
        "internal",
    ] | None = None
    stage: str | None = None
    suggestion: str | None = None
    boundary: str | None = None

    def __post_init__(self) -> None:
        if self.boundary is not None:
            if not self.boundary or self.boundary.strip() != self.boundary:
                raise ValueError("diagnostic boundary must be a non-empty normalized string")
            if re.fullmatch(r"[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+)*", self.boundary) is None:
                raise ValueError("diagnostic boundary must be a dotted namespace")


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
class SourceReferencePlan:
    """Serializable source location for one extracted fact.

    Runtime TIR/CUDA parser objects are deliberately excluded.  An artifact
    digest plus an optional textual span remains meaningful after the compiler
    process exits and after a report is moved to another machine.
    """

    kind: FactSourceKind
    artifact_digest: str | None = None
    symbol: str | None = None
    source_path: str | None = None
    line_start: int | None = None
    line_end: int | None = None
    column_start: int | None = None
    column_end: int | None = None
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ActorDomainPlan:
    """Physical execution domain associated with a schedule phase."""

    execution_scope: Literal["thread", "warp", "warpgroup", "cta", "cluster", "unknown"]
    actor_count: int
    roles: tuple[str, ...] = ()
    partition_kind: str = "uniform"

    def __post_init__(self) -> None:
        if self.actor_count <= 0:
            raise ValueError("actor_count must be positive")
        if self.roles and len(self.roles) != self.actor_count:
            raise ValueError("actor roles must be empty or match actor_count")


@dataclass(frozen=True)
class PhasePhysicalBinding:
    """Evidence-backed association between a schedule phase and lowered work."""

    phase_id: str
    physical_op_ids: tuple[str, ...]
    actor_domain: ActorDomainPlan
    evidence: tuple[SourceReferencePlan, ...]
    confidence: Literal["exact", "partial", "ambiguous"] = "exact"
    diagnostics: tuple[Diagnostic, ...] = ()
    extensions: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PhysicalThreadGroupPlan:
    role: str
    threads: int
    warps: int
    registers_per_thread: int | None
    register_allocation_kind: Literal["uniform", "setmaxnreg", "unknown"]
    source: FactSource
    stable_id: str | None = None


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
    stable_id: str | None = None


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
    phase_bindings: tuple[PhasePhysicalBinding, ...] = ()
    diagnostics: tuple[Diagnostic, ...] = ()
    extensions: dict[str, Any] = field(default_factory=dict)
    facts_digest: str = field(init=False)

    def __post_init__(self) -> None:
        # Diagnostics describe extraction quality but are not program facts.
        # Excluding them keeps the digest stable when wording or remediation
        # advice changes while still binding both model branches to identical
        # semantic/schedule/physical inputs.
        from .contracts import content_digest
        from .serialization import to_jsonable

        facts = {
            "schema_version": self.schema_version,
            "semantic": self.semantic,
            "schedule": self.schedule,
            "physical": self.physical,
            "occupancy": self.occupancy,
            "realized_schedule": self.realized_schedule,
            "phase_bindings": self.phase_bindings,
            "extensions": self.extensions,
        }
        object.__setattr__(self, "facts_digest", content_digest(to_jsonable(facts)))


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


StageStatus = Literal["complete", "partial", "skipped", "failed"]


@dataclass(frozen=True)
class StageResult:
    stage: str
    status: StageStatus
    requested: bool = True
    coverage: dict[str, Any] = field(default_factory=dict)
    diagnostics: tuple[Diagnostic, ...] = ()
    duration_s: float | None = None
    artifact_hashes: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.duration_s is not None and self.duration_s < 0.0:
            raise ValueError("stage duration cannot be negative")
        if not self.requested and self.status not in ("skipped", "complete"):
            raise ValueError("an unrequested stage must be skipped or complete")


@dataclass(frozen=True)
class KernelEntry:
    file: str
    function: str
    factory_args: dict[str, Any] = field(default_factory=dict)
    specialization: dict[str, Any] = field(default_factory=dict)
    prim_func_name: str | None = None
    source_root: str | None = None


@dataclass(frozen=True)
class EntryArtifact:
    canonical_file: str
    source_file_hash: str
    function_qualname: str
    factory_args_hash: str
    specialization_hash: str
    prim_func_name: str
    prim_func_structural_hash: str
    selection: Literal["direct", "named", "implicit_singleton"]
    module_name: str


@dataclass(frozen=True)
class CompilationCacheKey:
    prim_func_structural_hash: str
    target_kind: str
    target_arch: str
    tilelang_version: str
    tilelang_commit: str | None
    tvm_version: str
    cuda_toolkit_version: str | None
    normalized_compile_options: tuple[tuple[str, Any], ...] = ()


@dataclass(frozen=True)
class CompilationArtifact:
    target_kind: str
    target_arch: str
    generated_device_source: str | None
    source_hash: str | None
    binary_hash: str | None = None
    binary_storage: Literal["none", "external"] = "none"
    binary_path: str | None = None
    binary_format: Literal["cubin", "shared_library"] | None = None
    binary_provenance: Literal[
        "ptxas_from_exported_ptx",
        "tilelang_export_library",
    ] | None = None
    function_attributes: dict[str, Any] | None = None
    compile_log: str | None = None
    tilelang_version: str = "unknown"
    tilelang_commit: str | None = None
    tvm_version: str = "unknown"
    cuda_toolkit_version: str | None = None
    cache_key_digest: str | None = None
    cache_hit: bool = False

    def __post_init__(self) -> None:
        if self.binary_storage == "none" and self.binary_path is not None:
            raise ValueError("non-persistent binary cannot expose a temporary path")
        if self.binary_storage == "external" and self.binary_path is None:
            raise ValueError("external binary storage requires a persistent path")
        if self.binary_hash is None and (self.binary_format is not None or self.binary_provenance is not None):
            raise ValueError("binary format/provenance requires a binary hash")


@dataclass(frozen=True)
class DeviceInfo:
    ordinal: int
    name: str
    compute_capability: tuple[int, int]
    sm_count: int
    total_memory_bytes: int
    uuid: str | None = None
    driver_version: str | None = None


@dataclass(frozen=True)
class CalibrationSelection:
    requested: str | None
    pack_id: str | None
    manifest_digest: str | None
    entry_digests: tuple[str, ...] = ()
    fallback_policy: Literal["capacity", "strict"] = "capacity"
    match_summary: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class AnalysisProvenance:
    adapter_version: str
    entry_hash: str | None = None
    tilelang_version: str | None = None
    tilelang_commit: str | None = None
    tvm_version: str | None = None
    cuda_toolkit_version: str | None = None
    tilesight_version: str | None = None
    tilesight_commit: str | None = None
    target_kind: str | None = None
    target_arch: str | None = None
    gpu_profile: str | None = None
    gpu_profile_overrides: dict[str, Any] = field(default_factory=dict)
    stage_artifact_hashes: dict[str, dict[str, str]] = field(default_factory=dict)
    analysis_timestamp_utc: str | None = None
    analysis_duration_s: float | None = None


@dataclass(frozen=True)
class AdapterProfileReport:
    census: CensusReport | None
    plan: AnalysisPlanBundle | None
    outcome: ProfileOutcome | None
    lowering_summary: dict[str, Any] = field(default_factory=dict)
    schema_version: str = REPORT_SCHEMA_VERSION
    stages: tuple[StageResult, ...] = ()
    entry: EntryArtifact | None = None
    compilation: CompilationArtifact | None = None
    device: DeviceInfo | None = None
    calibration: CalibrationSelection | None = None
    analysis_provenance: AnalysisProvenance | None = None
    overall_status: Literal["complete", "partial", "failed"] = field(init=False)

    def __post_init__(self) -> None:
        by_stage = {item.stage: item for item in self.stages}
        if len(by_stage) != len(self.stages):
            raise ValueError("stage names must be unique")
        critical_failed = any(
            by_stage.get(name) is not None
            and by_stage[name].status == "failed"
            for name in ("entry", "semantic")
        )
        if critical_failed:
            status = "failed"
        elif self.stages:
            requested = tuple(item for item in self.stages if item.requested)
            status = (
                "partial"
                if any(item.status in ("partial", "failed") for item in requested)
                else "complete"
            )
        elif self.outcome is None or self.outcome.status == "invalid":
            status = "failed"
        elif self.outcome.status == "incomplete":
            status = "partial"
        else:
            status = "complete"
        object.__setattr__(self, "overall_status", status)
