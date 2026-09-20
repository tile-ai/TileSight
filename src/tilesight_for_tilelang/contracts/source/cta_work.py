"""Source-only CTA work census, not execution traces or latency estimates."""
from dataclasses import dataclass

Coordinates = tuple[tuple[str, int], ...]


@dataclass(frozen=True)
class CTAWorkCount:
    coordinates: Coordinates
    phase_counts: tuple[tuple[str, int], ...]
    compute_flops: int | float
    logical_read_bytes: int
    logical_write_bytes: int


@dataclass(frozen=True)
class SourceCTAWorkCensus:
    semantic_digest: str
    bound_schedule_digest: str
    work_digest: str
    quantity_context_digest: str | None
    externally_iterated_axis_ids: tuple[str, ...]
    ctas: tuple[CTAWorkCount, ...]
    selected_coordinates: Coordinates | None
    status: str
    unresolved: tuple[str, ...]
    assumptions: tuple[str, ...]
    statistics: tuple[tuple[str, int], ...] = ()
