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
class ObservedModelInputs:
    source_digest: str
    context_digest: str
    observation_digest: str
    execution: ObservedExecution | None = None
    traffic: tuple[ObservedTraffic, ...] = ()
    schema_version: str = "tilesight-observed-model-inputs/v1"

    def __post_init__(self):
        owners = [(x.resource, x.direction, x.path) for x in self.traffic]
        if len(owners) != len(set(owners)):
            raise ValueError("each resource/direction/path requires one observation owner")
        if not self.source_digest or not self.context_digest or not self.observation_digest:
            raise ValueError("observed inputs require source, context and observation digests")
