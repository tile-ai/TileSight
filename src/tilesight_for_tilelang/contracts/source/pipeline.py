"""Finite phase instances and their dependency records."""
from dataclasses import dataclass

@dataclass(frozen=True)
class PipelineInstance:
    """One backend phase instance, referencing rather than owning source Work."""

    id: str
    source_phase_id: str
    source_fact_id: str
    actor_id: str
    kind: str
    iteration_coordinates: tuple[tuple[str, int], ...]
    source_event_ids: tuple[str, ...]
    workload_owner: bool


@dataclass(frozen=True)
class PipelineInstanceEdge:
    """An actual prerequisite; start is zero lag, done uses source latency."""

    source_id: str
    source_endpoint: str
    target_id: str
    reason: str
    evidence_ids: tuple[str, ...]


@dataclass(frozen=True)
class SourceEventPhaseProjection:
    """Finite endpoint projection only; data and periodic readiness are separate."""

    semantic_digest: str
    schedule_digest: str
    synchronization_digest: str
    instances: tuple[PipelineInstance, ...]
    edges: tuple[PipelineInstanceEdge, ...]
    internal_lifecycle_event_pairs: tuple[tuple[str, str], ...]
    data_version_status: str = "pending"
    periodic_status: str = "pending"


@dataclass(frozen=True)
class SourcePhaseCoverage:
    """Disposition and multiplicity of one canonical source phase."""

    phase_id: str
    disposition: str
    instance_ids: tuple[str, ...]
    evidence_ids: tuple[str, ...]

