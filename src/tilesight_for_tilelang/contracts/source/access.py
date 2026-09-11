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
class SourcePipelineDataProof:
    accesses: tuple[PipelineAccessInstance, ...]
    read_versions: tuple[tuple[str, str, tuple[str, ...]], ...]
    static_dependency_dispositions: tuple[tuple[str, str], ...]
    unresolved: tuple[str, ...]
    status: str
    projection_digest: str

