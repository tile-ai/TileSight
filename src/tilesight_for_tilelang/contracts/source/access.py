"""Source access instance and data-version proof records."""

from dataclasses import dataclass


@dataclass(frozen=True)
class PipelineAccessInstance:
    instance_id: str
    source_phase_id: str
    access_id: str
    buffer_id: str
    actor_id: str
    access_kind: str
    intervals: tuple[tuple[int, int], ...]
    entry_version: bool


@dataclass(frozen=True)
class OrderedAsyncAccessRelation:
    """Access-specific program order; never a phase completion/issue edge."""

    source_instance_id: str
    source_access_id: str
    target_instance_id: str
    target_access_id: str
    source_operation_id: str
    actor_id: str
    buffer_id: str
    intervals: tuple[tuple[int, int], ...]
    operation_signature: str
    actor_domain_digest: str
    evidence_ids: tuple[str, ...]
    protocol: str = "cuda.wgmma.same_shape_accumulator.v1"


@dataclass(frozen=True)
class SourcePipelineDataProof:
    accesses: tuple[PipelineAccessInstance, ...]
    read_versions: tuple[tuple[str, str, tuple[str, ...]], ...]
    static_dependency_dispositions: tuple[tuple[str, str], ...]
    unresolved: tuple[str, ...]
    status: str
    projection_digest: str
    ordered_async_relations: tuple[OrderedAsyncAccessRelation, ...] = ()
