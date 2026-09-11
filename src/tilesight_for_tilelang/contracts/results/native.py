"""Serializable native-model evidence, without official execution objects."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Literal


NATIVE_PROJECTION_SCHEMA_VERSION = "tilesight-h200-source-native/v2"


NativeProjectionStatus = Literal["complete", "unsupported"]


@dataclass(frozen=True)
class AxisMultiplicityEvidence:
    """The sole consumer of one semantic axis multiplicity."""

    axis_fact_id: str
    extent: int | str
    owner: Literal[
        "work", "work_grid", "finite_region", "periodic", "persistent", "non_work"
    ]
    source: str


@dataclass(frozen=True)
class SourceRegionEvidence:
    """One source region selected for finite execution."""

    region_id: str
    kind: Literal[
        "sequence",
        "finite_loop",
        "conditional",
        "periodic_loop",
        "persistent_loop",
        "phase",
    ]
    child_ids: tuple[str, ...]
    source_region_ids: tuple[str, ...]
    source_phase_id: str | None = None
    occurrence_id: str | None = None
    trip_count: int | None = None


@dataclass(frozen=True)
class PhaseTimingBinding:
    """Serializable binding that exactly matches one official phase Timing."""

    source_phase_id: str
    occurrence_id: str
    role: Literal[
        "prologue",
        "periodic",
        "epilogue",
        "first",
        "middle",
        "last",
        "finalize",
        "cta_boundary",
        "assignment_boundary",
        "serialized",
    ]
    latency_s: float
    resources: tuple[tuple[str, float, float], ...]
    operation_status: str
    memory_status: str


@dataclass(frozen=True)
class SourceRegionProjection:
    """Complete static-grid region projection with explicit multiplicity owners."""

    root_region_id: str
    regions: tuple[SourceRegionEvidence, ...]
    phase_ids: tuple[str, ...]
    periodic_region_ids: tuple[str, ...]
    axis_ownership: tuple[AxisMultiplicityEvidence, ...]
    multiplicity_entry_ids: tuple[str, ...] = ()
    multiplicity_digest: str | None = None
    topology_disposition_ids: tuple[str, ...] = ()
    topology_digest: str | None = None


@dataclass(frozen=True)
class ScenarioLatencyResult:
    """One mutually exclusive whole-kernel scenario submitted to TileSight."""

    scenario_id: str
    selected_scenario_ids: tuple[str, ...]
    active_phase_ids: tuple[str, ...]
    kernel_body_s: float
    region_digest: str
    submitted_timing_digest: str
    official_callable: str


@dataclass(frozen=True)
class PersistentAssignmentEvidence:
    assignment_id: int
    physical_cta_id: int
    wave_index: int
    subwork_loop_ranges: tuple[int, ...]


@dataclass(frozen=True)
class GuardedAlternativeEvidence:
    """One proved equivalent branch collapsed to one cost-bearing phase."""

    control_fact_id: str
    representative_phase_id: str
    excluded_phase_ids: tuple[str, ...]
    source_operation_ids: tuple[str, ...]
    proof_evidence_ids: tuple[str, ...]


@dataclass(frozen=True)
class PersistentCompositionEvidence:
    """Typed proof/policy for one persistent sequential composition boundary."""

    scope: Literal["subwork", "assignment"]
    policy: Literal["drained_serial"]
    semantic_loop_ids: tuple[str, ...]
    completion_source: str
    proof_fact_ids: tuple[str, ...]
    evidence_scope: Literal["local_tensor_queue", "source_control_order"]
    source_proves_full_drain: bool


@dataclass(frozen=True)
class PersistentAssignmentProjection:
    physical_cta_count: int
    logical_assignment_count: int
    subworks_per_assignment: int
    work_class_values: tuple[int, ...]
    class_multiplicities: tuple[int, ...]
    cta_assignment_sequences: tuple[tuple[PersistentAssignmentEvidence, ...], ...]
    persistent_loop_ids: tuple[str, ...]
    subwork_loop_ids: tuple[str, ...]
    iteration_loop_ids: tuple[str, ...]
    externally_iterated_axis_ids: tuple[str, ...]
    guarded_alternatives: tuple[GuardedAlternativeEvidence, ...] = ()
    composition_evidence: tuple[PersistentCompositionEvidence, ...] = ()


@dataclass(frozen=True)
class PersistentClassTiming:
    loop_range: int
    first_phase_ids: tuple[str, ...]
    middle_phase_ids: tuple[str, ...]
    last_phase_ids: tuple[str, ...]
    finalize_phase_ids: tuple[str, ...]
    middle_iterations: int
    best_subwork_s: float
    worst_subwork_s: float
    best_middle_ii_s: float | None
    worst_middle_ii_s: float | None
    official_callable: str
    assumptions: tuple[str, ...]
    boundary_anchor_phase_ids: tuple[str, ...] = ()
    search_config: tuple[tuple[str, int | str], ...] = ()
    search_complete: bool | None = None
    best_resource_orders: tuple[tuple[str, tuple[str, ...]], ...] = ()
    worst_resource_orders: tuple[tuple[str, tuple[str, ...]], ...] = ()
    best_segment_resource_orders: tuple[
        tuple[str, tuple[tuple[str, tuple[str, ...]], ...]], ...
    ] = ()
    worst_segment_resource_orders: tuple[
        tuple[str, tuple[tuple[str, tuple[str, ...]], ...]], ...
    ] = ()

