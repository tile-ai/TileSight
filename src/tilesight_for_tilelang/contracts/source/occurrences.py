"""Full-kernel access occurrences owned by proved finite phase instances."""
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class SourceOccurrenceClass:
    class_id: str
    multiplicity: int
    synchronization_digest: str
    projection_digest: str
    data_proof_digest: str
    coverage_digest: str


@dataclass(frozen=True)
class SourceAccessOccurrences:
    phase_id: str
    access_id: str
    class_counts: tuple[tuple[str, int], ...]
    kernel_count: int
    phase_work_digest: str
    instance_domain_digests: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class SourceOccurrenceProjection:
    source_digest: str
    context_digest: str
    source_work_digest: str
    multiplicity_digest: str
    grid: tuple[int, ...]
    classes: tuple[SourceOccurrenceClass, ...]
    accesses: tuple[SourceAccessOccurrences, ...]
    externally_owned_axis_ids: tuple[str, ...]
    partition_proof_digest: str
    status: str = "complete"

    def __post_init__(self):
        if self.status != "complete" or not self.classes:
            raise ValueError("finite occurrence contract requires complete classes")
        if any(type(n) is not int or n <= 0 for n in self.grid):
            raise ValueError("finite occurrence grid must be concrete and positive")
        classes = {c.class_id: c for c in self.classes}
        if len(classes) != len(self.classes) or any(type(c.multiplicity) is not int or c.multiplicity <= 0 for c in self.classes):
            raise ValueError("invalid finite occurrence class multiplicity")
        from math import prod
        if sum(c.multiplicity for c in self.classes) != prod(self.grid):
            raise ValueError("finite occurrence classes do not cover the grid")
        seen = set()
        for access in self.accesses:
            key = (access.phase_id, access.access_id)
            counts = dict(access.class_counts)
            if key in seen or len(counts) != len(access.class_counts) or set(counts) != set(classes):
                raise ValueError("invalid finite occurrence access ownership")
            if any(type(n) is not int or n < 0 for n in counts.values()):
                raise ValueError("invalid finite occurrence count")
            if access.kernel_count != sum(classes[c].multiplicity * n for c, n in counts.items()):
                raise ValueError("finite occurrence count violates class conservation")
            seen.add(key)

    def payload(self):
        return {"schema_version": "source-occurrences/v1", **asdict(self)}
