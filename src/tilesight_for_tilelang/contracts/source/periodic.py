"""Finite-pipeline folding evidence; no schedule construction."""
from dataclasses import dataclass

@dataclass(frozen=True)
class PipelineCoordinate:
    actor_id: str
    axis_id: str
    offset: int
    barrier_identity: str
    generation_ids: tuple[str, ...]


@dataclass(frozen=True)
class FoldedPipelineNode:
    id: str
    source_phase_id: str
    actor_id: str
    kind: str
    position: int
    workload_owner: bool
    representative_instance_id: str


@dataclass(frozen=True)
class FoldedPipelineEdge:
    source_id: str
    source_endpoint: str
    target_id: str
    iteration_distance: int
    reason: str
    evidence_ids: tuple[str, ...]


@dataclass(frozen=True)
class SourcePeriodicPipeline:
    coordinates: tuple[PipelineCoordinate, ...]
    anchor_barrier_identity: str
    logical_iterations_per_period: int
    verified_windows: tuple[int, ...]
    nodes: tuple[FoldedPipelineNode, ...]
    edges: tuple[FoldedPipelineEdge, ...]
    instance_mapping: tuple[tuple[str, str, int], ...]
    boundary_instance_ids: tuple[str, ...]
    projection_digest: str
    status: str = "complete"

