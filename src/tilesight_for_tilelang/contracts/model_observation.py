"""Explicit observed execution/demand inputs; no runtime package dependency."""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class ObservedTraffic:
    observation_id: str
    resource: str
    direction: str
    path: str
    bytes: float
    metric_name: str
    raw_value: float
    raw_unit: str

    def __post_init__(self):
        if self.resource not in {"ddr", "l2"} or self.direction not in {"read", "write"} or self.path != "all":
            raise ValueError("unsupported observed traffic scope")
        if type(self.bytes) not in {int, float} or not math.isfinite(self.bytes) or self.bytes < 0:
            raise ValueError("invalid observed bytes")


@dataclass(frozen=True)
class ObservedExecution:
    grid: tuple[int, ...]
    block: tuple[int, ...]
    cluster: tuple[int, ...]
    sm_count: int
    capacity_limits: tuple[tuple[str, int], ...]
    registers_per_thread_allocated: int | None = None
    static_smem_bytes: int | None = None
    dynamic_smem_bytes: int | None = None
    allocated_smem_bytes: int | None = None

    def __post_init__(self):
        if any(type(n) is not int or n <= 0 for n in (*self.grid, *self.block, self.sm_count)):
            raise ValueError("invalid observed launch")
        if self.cluster != (1, 1, 1):
            raise ValueError("observed nontrivial cluster is not supported by current native adapter")
        if not self.capacity_limits or any(type(n) is not int or n <= 0 for _, n in self.capacity_limits):
            raise ValueError("theoretical CTA/SM limits must be positive integers")


@dataclass(frozen=True)
class ObservedCacheCounts:
    """LSU global-load L1 sector counts, not a replacement L1.5 hit rate."""

    observation_id: str
    hit_sectors: float
    total_sectors: float
    hit_metric_name: str
    total_metric_name: str
    scope: str = "kernel_launch/l1tex/lsu/global/read"
    unit: str = "sector"

    def __post_init__(self):
        if self.scope != "kernel_launch/l1tex/lsu/global/read" or self.unit != "sector":
            raise ValueError("unsupported cache count scope/unit")
        if any(type(v) not in {int, float} or not math.isfinite(v) for v in (self.hit_sectors, self.total_sectors)) or not 0 <= self.hit_sectors <= self.total_sectors or self.total_sectors <= 0:
            raise ValueError("invalid cache count numerator/denominator")

    @property
    def bytes(self):
        return (self.total_sectors - self.hit_sectors) * 32

    resource = "l2"
    direction = "read"
    path = "lsu_global"


@dataclass(frozen=True)
class ObservedModelInputs:
    source_digest: str
    context_digest: str
    observation_digest: str
    execution: ObservedExecution | None = None
    traffic: tuple[ObservedTraffic, ...] = ()
    schema_version: str = "tilesight-observed-model-inputs/v1"
    cache_counts: tuple[ObservedCacheCounts, ...] = ()

    def __post_init__(self):
        owners = [(x.resource, x.direction, x.path) for x in self.traffic]
        if len(owners) != len(set(owners)):
            raise ValueError("each resource/direction/path requires one observation owner")
        if len(self.cache_counts) > 1 or (self.cache_counts and any(t.resource == "l2" and t.direction == "read" for t in self.traffic)):
            raise ValueError("L2 read direct/derived scope requires one observation owner")
        if not self.source_digest or not self.context_digest or not self.observation_digest:
            raise ValueError("observed inputs require source, context and observation digests")
