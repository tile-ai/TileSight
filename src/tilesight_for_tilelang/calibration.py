"""Workload-level resource calibration consumed by TileSight cost oracles.

The adapter calibrates capacities, not complete phases and not individual
instructions.  Each field carries its own provenance so a GEMM-only first
slice can combine one locally measured tensor capacity with explicit upstream
fallbacks for resources whose microbenchmarks have not been run yet.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
import math
from typing import Any, Mapping


TILESIGHT_ARCH_FIELDS = {
    "tensor.fp16": "fp16_tensor_flops",
    "tensor.fp8": "fp8_tensor_flops",
    "tensor.int8": "int8_tensor_flops",
    "cuda.fp32": "fp32_cuda_core_flops",
    "cuda.fp16": "fp16_cuda_core_flops",
    "sfu": "sfu_flops",
    "memory.ddr": "ddr_bandwidth",
    "memory.l2": "l2_bandwidth",
    "memory.l1_5": "l1_5_bandwidth",
    "memory.smem": "smem_bandwidth",
}


@dataclass(frozen=True)
class CalibrationProvenance:
    kind: str
    source: str
    timing_source: str | None = None
    gpu_name: str | None = None
    sm_clock_mhz: int | None = None
    memory_clock_mhz: int | None = None
    tags: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class WorkloadCalibration:
    """One measured workload converted to a sustained resource capacity."""

    resource: str
    work_amount: float
    work_unit: str
    duration_s: float
    repetitions: int
    statistic: str
    provenance: CalibrationProvenance

    def __post_init__(self) -> None:
        if self.resource not in TILESIGHT_ARCH_FIELDS:
            raise ValueError(f"unsupported calibrated resource {self.resource!r}")
        if not math.isfinite(self.work_amount) or self.work_amount <= 0.0:
            raise ValueError("work_amount must be finite and positive")
        if not math.isfinite(self.duration_s) or self.duration_s <= 0.0:
            raise ValueError("duration_s must be finite and positive")
        if self.repetitions <= 0:
            raise ValueError("repetitions must be positive")
        if not self.work_unit:
            raise ValueError("work_unit must not be empty")
        if not self.statistic:
            raise ValueError("statistic must not be empty")

    @property
    def capacity_per_s(self) -> float:
        return self.work_amount / self.duration_s


@dataclass(frozen=True)
class ResourceCapacity:
    resource: str
    capacity_per_s: float
    work_unit: str
    provenance: CalibrationProvenance

    def __post_init__(self) -> None:
        if self.resource not in TILESIGHT_ARCH_FIELDS:
            raise ValueError(f"unsupported resource {self.resource!r}")
        if not math.isfinite(self.capacity_per_s) or self.capacity_per_s <= 0.0:
            raise ValueError("capacity_per_s must be finite and positive")

    @classmethod
    def from_workload(cls, calibration: WorkloadCalibration) -> "ResourceCapacity":
        return cls(
            resource=calibration.resource,
            capacity_per_s=calibration.capacity_per_s,
            work_unit=calibration.work_unit,
            provenance=calibration.provenance,
        )


@dataclass(frozen=True)
class ResourceCapacityProfile:
    architecture: str
    sm_count: int
    capacities: tuple[ResourceCapacity, ...]
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.sm_count <= 0:
            raise ValueError("sm_count must be positive")
        resources = tuple(item.resource for item in self.capacities)
        if len(resources) != len(set(resources)):
            raise ValueError("resource capacities must be unique")

    def capacity(self, resource: str) -> ResourceCapacity:
        for item in self.capacities:
            if item.resource == resource:
                return item
        raise KeyError(f"resource profile has no {resource!r} capacity")


@dataclass(frozen=True)
class TmaStreamWorkloadKey:
    """Execution context for a workload-level TMA pipeline calibration."""

    architecture: str
    bytes_per_request: int
    requests_per_iteration: int
    private_requests_per_iteration: int
    active_ctas: int
    resident_ctas_per_sm: int
    pipeline_stages: int
    producer_threads: int
    consumer_threads: int
    consumer_mode: str = "minimal_dependency"
    boundary_mode: str = "minimal"
    consumer_smem_bytes_per_iteration: int = 0
    consumer_flops_per_iteration: int = 0

    def __post_init__(self) -> None:
        values = (
            self.bytes_per_request,
            self.requests_per_iteration,
            self.active_ctas,
            self.resident_ctas_per_sm,
            self.pipeline_stages,
            self.producer_threads,
            self.consumer_threads,
        )
        if not self.architecture or any(item <= 0 for item in values):
            raise ValueError("TMA workload-key fields must be positive")
        if not 0 <= self.private_requests_per_iteration <= self.requests_per_iteration:
            raise ValueError("private TMA requests must be within the request count")
        if not self.consumer_mode:
            raise ValueError("TMA consumer mode must not be empty")
        if not self.boundary_mode:
            raise ValueError("TMA boundary mode must not be empty")
        if (
            self.consumer_smem_bytes_per_iteration < 0
            or self.consumer_flops_per_iteration < 0
        ):
            raise ValueError("TMA consumer work must be non-negative")


@dataclass(frozen=True)
class TmaStreamCalibration:
    """Affine CUPTI fit for an independently measured TMA stream workload.

    ``steady_service_s_per_iteration`` is the transferable periodic service
    observation.  ``fitted_intercept_s`` remains separately identified because
    it also contains benchmark boundary work and must not silently become a
    per-iteration phase latency.
    """

    key: TmaStreamWorkloadKey
    steady_service_s_per_iteration: float
    fitted_intercept_s: float
    r_squared: float
    fit_iteration_min: int
    fit_iteration_max: int
    repetitions_per_point: int
    statistic: str
    provenance: CalibrationProvenance

    def __post_init__(self) -> None:
        if (
            not math.isfinite(self.steady_service_s_per_iteration)
            or self.steady_service_s_per_iteration <= 0.0
        ):
            raise ValueError("TMA steady service must be finite and positive")
        if not math.isfinite(self.fitted_intercept_s) or self.fitted_intercept_s < 0.0:
            raise ValueError("TMA fitted intercept must be finite and non-negative")
        if not math.isfinite(self.r_squared) or not 0.0 <= self.r_squared <= 1.0:
            raise ValueError("TMA fit R-squared must be between zero and one")
        if (
            self.fit_iteration_min <= 0
            or self.fit_iteration_max < self.fit_iteration_min
            or self.repetitions_per_point <= 0
        ):
            raise ValueError("TMA fit bounds and repetitions must be positive")
        if self.statistic not in ("average", "median"):
            raise ValueError("TMA statistic must be average or median")

    @property
    def total_bytes_per_iteration(self) -> int:
        return self.key.bytes_per_request * self.key.requests_per_iteration

    @property
    def private_bytes_per_iteration(self) -> int:
        return self.key.bytes_per_request * self.key.private_requests_per_iteration

    @property
    def effective_total_bandwidth_bytes_per_s(self) -> float:
        return (
            self.key.active_ctas
            * self.total_bytes_per_iteration
            / self.steady_service_s_per_iteration
        )


@dataclass(frozen=True)
class WgmmaWorkloadKey:
    """Exact macro-iteration shape for a dependency-chain WGMMA calibration."""

    architecture: str
    instruction_m: int
    instruction_n: int
    instruction_k: int
    instructions_per_iteration: int
    operand_mode: str
    input_dtype: str
    accumulator_dtype: str
    consumer_warpgroups_per_cta: int
    active_ctas: int
    resident_ctas_per_sm: int
    wait_group: int

    def __post_init__(self) -> None:
        positive = (
            self.instruction_m,
            self.instruction_n,
            self.instruction_k,
            self.instructions_per_iteration,
            self.consumer_warpgroups_per_cta,
            self.active_ctas,
            self.resident_ctas_per_sm,
        )
        if not self.architecture or any(item <= 0 for item in positive):
            raise ValueError("WGMMA workload-key fields must be positive")
        if not self.operand_mode or not self.input_dtype or not self.accumulator_dtype:
            raise ValueError("WGMMA dtype and operand mode must not be empty")
        if self.wait_group < 0:
            raise ValueError("WGMMA wait-group index must be non-negative")


@dataclass(frozen=True)
class WgmmaWorkloadCalibration:
    """Affine CUPTI fit of an accumulator-dependent WGMMA macro-iteration.

    The slope is a phase latency observation: every benchmark iteration waits
    for its WGMMA group and carries the accumulator into the next iteration.
    Tensor resource service remains an independently calibrated sustained
    capacity and is intentionally not copied from this latency fit.
    """

    key: WgmmaWorkloadKey
    dependent_latency_s_per_iteration: float
    fitted_intercept_s: float
    r_squared: float
    fit_iteration_min: int
    fit_iteration_max: int
    repetitions_per_point: int
    statistic: str
    provenance: CalibrationProvenance

    def __post_init__(self) -> None:
        if (
            not math.isfinite(self.dependent_latency_s_per_iteration)
            or self.dependent_latency_s_per_iteration <= 0.0
        ):
            raise ValueError("WGMMA dependent latency must be finite and positive")
        if not math.isfinite(self.fitted_intercept_s) or self.fitted_intercept_s < 0.0:
            raise ValueError("WGMMA fitted intercept must be finite and non-negative")
        if not math.isfinite(self.r_squared) or not 0.0 <= self.r_squared <= 1.0:
            raise ValueError("WGMMA fit R-squared must be between zero and one")
        if (
            self.fit_iteration_min <= 0
            or self.fit_iteration_max < self.fit_iteration_min
            or self.repetitions_per_point <= 0
        ):
            raise ValueError("WGMMA fit bounds and repetitions must be positive")
        if self.statistic not in ("average", "median"):
            raise ValueError("WGMMA statistic must be average or median")


def tma_stream_calibration_from_mapping(
    value: Mapping[str, Any],
) -> TmaStreamCalibration:
    """Restore a typed TMA profile from the analyzer's JSON mapping."""

    payload = dict(value)
    payload["key"] = TmaStreamWorkloadKey(**dict(payload["key"]))
    payload["provenance"] = CalibrationProvenance(
        **dict(payload["provenance"])
    )
    return TmaStreamCalibration(**payload)


def wgmma_workload_calibration_from_mapping(
    value: Mapping[str, Any],
) -> WgmmaWorkloadCalibration:
    """Restore a typed WGMMA dependency-latency profile from JSON."""

    payload = dict(value)
    payload["key"] = WgmmaWorkloadKey(**dict(payload["key"]))
    payload["provenance"] = CalibrationProvenance(
        **dict(payload["provenance"])
    )
    return WgmmaWorkloadCalibration(**payload)


def gemm_tensor_calibration(
    *,
    m: int,
    n: int,
    k: int,
    duration_s: float,
    repetitions: int,
    statistic: str,
    provenance: CalibrationProvenance,
    batch: int = 1,
    resource: str = "tensor.fp16",
) -> WorkloadCalibration:
    """Build a tensor-capacity observation from a compute-bound GEMM."""

    if min(m, n, k, batch) <= 0:
        raise ValueError("GEMM dimensions and batch must be positive")
    return WorkloadCalibration(
        resource=resource,
        work_amount=float(2 * batch * m * n * k),
        work_unit="flop",
        duration_s=duration_s,
        repetitions=repetitions,
        statistic=statistic,
        provenance=provenance,
    )


def profile_from_tilesight_arch(
    arch: Any,
    *,
    architecture: str,
    overrides: tuple[ResourceCapacity, ...] = (),
    fallback_source: str = "TileSight architecture microbenchmark table",
) -> ResourceCapacityProfile:
    """Snapshot TileSight capacities, replacing only explicitly calibrated fields."""

    override_map = {item.resource: item for item in overrides}
    fallback = CalibrationProvenance(
        kind="upstream_fallback",
        source=fallback_source,
        tags={"not_measured_by_this_adapter_run": True},
    )
    capacities = []
    for resource, attribute in TILESIGHT_ARCH_FIELDS.items():
        if resource in override_map:
            capacities.append(override_map[resource])
            continue
        value = getattr(arch, attribute, None)
        if value is None or float(value) <= 0.0:
            continue
        unit = "byte" if resource.startswith("memory.") else "flop"
        capacities.append(ResourceCapacity(resource, float(value), unit, fallback))
    return ResourceCapacityProfile(
        architecture=architecture,
        sm_count=int(arch.sm_count),
        capacities=tuple(capacities),
        metadata={"profile_granularity": "resource_workload_capacity"},
    )


def bind_profile_to_tilesight_arch(profile: ResourceCapacityProfile, arch: Any) -> Any:
    """Return an architecture copy carrying the profile's sustained capacities."""

    if int(arch.sm_count) != profile.sm_count:
        raise ValueError(
            f"SM-count mismatch: TileSight arch has {arch.sm_count}, "
            f"profile has {profile.sm_count}"
        )
    bound = deepcopy(arch)
    for capacity in profile.capacities:
        setattr(
            bound,
            TILESIGHT_ARCH_FIELDS[capacity.resource],
            capacity.capacity_per_s,
        )
    # Profile values are already sustained capacities.  Applying another
    # utilization discount would count efficiency twice.
    bound.compute_max_util = 1.0
    bound.ddr_max_util = 1.0
    bound.l2_max_util = 1.0
    bound.l1_max_util = 1.0
    if hasattr(bound, "l1_5_max_util"):
        bound.l1_5_max_util = 1.0
    bound.tilesight_for_tilelang_resource_profile = profile
    return bound
