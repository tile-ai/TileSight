"""Adapter-owned cost contracts used at the TileSight bridge boundary."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Mapping, Protocol

from .models import SchedulePhasePlan


@dataclass(frozen=True)
class ResourceCost:
    resource: str
    service_time_s: float
    offset_s: float = 0.0


@dataclass(frozen=True)
class PhaseCost:
    latency_s: float
    resources: tuple[ResourceCost, ...] = ()
    fidelity: Literal[
        "exact_workload",
        "mixed_evidence",
        "resource_capacity_bound",
        "synthetic_contract",
        "unknown",
    ] = "unknown"
    source: str = "unspecified"
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CostCoverageEntry:
    phase_id: str
    engine: str | None
    work_kind: str
    status: Literal[
        "exact_workload",
        "mixed_evidence",
        "resource_capacity_bound",
        "synthetic_contract",
        "user_supplied_untyped",
        "unresolved",
    ]
    source: str | None
    reason: str | None = None


@dataclass(frozen=True)
class CostCoverageReport:
    entries: tuple[CostCoverageEntry, ...]
    exact_count: int = field(init=False)
    mixed_evidence_count: int = field(init=False)
    capacity_bound_count: int = field(init=False)
    synthetic_contract_count: int = field(init=False)
    user_supplied_untyped_count: int = field(init=False)
    unresolved_count: int = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "exact_count",
            sum(item.status == "exact_workload" for item in self.entries),
        )
        object.__setattr__(
            self,
            "mixed_evidence_count",
            sum(item.status == "mixed_evidence" for item in self.entries),
        )
        object.__setattr__(
            self,
            "capacity_bound_count",
            sum(item.status == "resource_capacity_bound" for item in self.entries),
        )
        object.__setattr__(
            self,
            "synthetic_contract_count",
            sum(item.status == "synthetic_contract" for item in self.entries),
        )
        object.__setattr__(
            self,
            "user_supplied_untyped_count",
            sum(item.status == "user_supplied_untyped" for item in self.entries),
        )
        object.__setattr__(
            self,
            "unresolved_count",
            sum(item.status == "unresolved" for item in self.entries),
        )


def _coverage_status(cost: PhaseCost) -> str:
    if cost.fidelity in {
        "exact_workload",
        "mixed_evidence",
        "resource_capacity_bound",
        "synthetic_contract",
    }:
        return cost.fidelity
    return "unresolved"


def _resolver_coverage(
    resolver: Any,
    phases: tuple[SchedulePhasePlan, ...],
) -> CostCoverageReport:
    entries = []
    for phase in phases:
        value = resolver.try_resolve(phase)
        if value is None:
            entries.append(
                CostCoverageEntry(
                    phase.id,
                    phase.work.engine,
                    phase.work.kind,
                    "unresolved",
                    None,
                    "cost provider has no matching primitive/context",
                )
            )
        else:
            entries.append(
                CostCoverageEntry(
                    phase.id,
                    phase.work.engine,
                    phase.work.kind,
                    _coverage_status(value),
                    value.source,
                )
            )
    return CostCoverageReport(tuple(entries))


@dataclass(frozen=True)
class PlanWaveContext:
    wave_kind: str
    physical_sm_count: int
    logical_slot_count: int
    active_physical_sms: int
    active_logical_slots: int
    resident_work_units_per_slot: int
    work_units: int
    topology: Any


def _freeze_signature_value(value: Any) -> Any:
    """Convert JSON-like plan metadata into a deterministic hashable value."""

    if isinstance(value, Mapping):
        return tuple(
            (str(key), _freeze_signature_value(item))
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
            if key not in {"extraction", "execution_scope_status"}
        )
    if isinstance(value, (tuple, list)):
        return tuple(_freeze_signature_value(item) for item in value)
    if isinstance(value, set):
        return tuple(sorted(_freeze_signature_value(item) for item in value))
    return value


@dataclass(frozen=True)
class PrimitiveWorkSignature:
    """Phase-ID-independent semantic identity of one primitive workload."""

    kind: str
    engine: str | None
    flops: float
    bytes: float
    attributes: tuple[tuple[str, Any], ...]

    @classmethod
    def from_phase(cls, phase: SchedulePhasePlan) -> "PrimitiveWorkSignature":
        work = phase.work
        return cls(
            work.kind,
            work.engine,
            float(work.flops),
            float(work.bytes),
            _freeze_signature_value(work.attributes),
        )


@dataclass(frozen=True)
class PrimitiveExecutionSignature:
    """Compiler/execution facts shared by primitives in one periodic graph."""

    architecture: str
    pipeline_stages: int | None
    physical_block_threads: int
    producer_threads: int | None = None
    consumer_threads: int | None = None


@dataclass(frozen=True)
class PrimitiveCalibrationKey:
    work: PrimitiveWorkSignature
    execution: PrimitiveExecutionSignature
    wave_kind: str
    active_physical_sms: int
    resident_work_units_per_slot: int


@dataclass(frozen=True)
class ExactPrimitiveCalibration:
    key: PrimitiveCalibrationKey
    cost: PhaseCost

    def __post_init__(self) -> None:
        if self.cost.fidelity != "exact_workload":
            raise ValueError("exact primitive calibration must use exact_workload fidelity")


class PlanCostOracle(Protocol):
    def resolve(self, phase: SchedulePhasePlan) -> PhaseCost: ...


class ContextBoundPlanCostOracle(PlanCostOracle, Protocol):
    def bind_context(self, context: PlanWaveContext) -> PlanCostOracle: ...


class StaticPlanCostOracle:
    """A deterministic cost table for contracts and explicit user timings."""

    def __init__(self, costs: Mapping[str, PhaseCost]) -> None:
        self._costs = dict(costs)

    def resolve(self, phase: SchedulePhasePlan) -> PhaseCost:
        try:
            return self._costs[phase.id]
        except KeyError as error:
            raise KeyError(f"no static cost for phase {phase.id!r}") from error

    def try_resolve(self, phase: SchedulePhasePlan) -> PhaseCost | None:
        return self._costs.get(phase.id)

    def coverage(
        self, phases: tuple[SchedulePhasePlan, ...]
    ) -> CostCoverageReport:
        entries = []
        for phase in phases:
            value = self.try_resolve(phase)
            entries.append(
                CostCoverageEntry(
                    phase.id,
                    phase.work.engine,
                    phase.work.kind,
                    (
                        "unresolved"
                        if value is None
                        else (
                            "user_supplied_untyped"
                            if value.fidelity == "unknown"
                            else _coverage_status(value)
                        )
                    ),
                    None if value is None else value.source,
                    "no static cost for phase" if value is None else None,
                )
            )
        return CostCoverageReport(tuple(entries))


class ExactPrimitiveCostOracle:
    """Match measured primitive costs by semantic work and physical context.

    Phase IDs and source locations are deliberately absent from the key.  A
    calibration can therefore transfer between equivalent QK/PV primitives,
    while full and tail waves remain distinct observations.
    """

    def __init__(
        self,
        calibrations: tuple[ExactPrimitiveCalibration, ...],
        execution: PrimitiveExecutionSignature,
        context: PlanWaveContext | None = None,
    ) -> None:
        self.calibrations = calibrations
        self.execution = execution
        self.context = context
        keys = tuple(item.key for item in calibrations)
        if len(keys) != len(set(keys)):
            raise ValueError("exact primitive calibration keys must be unique")
        self._costs = {item.key: item.cost for item in calibrations}

    def bind_context(self, context: PlanWaveContext) -> "ExactPrimitiveCostOracle":
        return ExactPrimitiveCostOracle(
            self.calibrations,
            self.execution,
            context,
        )

    def _key(self, phase: SchedulePhasePlan) -> PrimitiveCalibrationKey | None:
        if self.context is None:
            return None
        return PrimitiveCalibrationKey(
            PrimitiveWorkSignature.from_phase(phase),
            self.execution,
            self.context.wave_kind,
            self.context.active_physical_sms,
            self.context.resident_work_units_per_slot,
        )

    def try_resolve(self, phase: SchedulePhasePlan) -> PhaseCost | None:
        key = self._key(phase)
        return None if key is None else self._costs.get(key)

    def resolve(self, phase: SchedulePhasePlan) -> PhaseCost:
        value = self.try_resolve(phase)
        if value is None:
            raise KeyError(
                f"no exact primitive calibration for phase {phase.id!r} in "
                f"context {self.context!r}"
            )
        return value

    def coverage(
        self, phases: tuple[SchedulePhasePlan, ...]
    ) -> CostCoverageReport:
        return _resolver_coverage(self, phases)


class CapacityPlanCostOracle:
    """Explicit optimistic fallback from sustained resource capacities.

    It intentionally refuses TMA, LD/ST, reductions, clears, and zero-work
    stores because resource throughput alone does not determine their phase
    latency.  Callers must provide workload calibration for those operations.
    """

    def __init__(self, profile: Any) -> None:
        self.profile = profile

    def _duration(self, resource: str, work: float) -> float:
        capacity = self.profile.capacity(resource)
        return work * self.profile.sm_count / capacity.capacity_per_s

    def try_resolve(self, phase: SchedulePhasePlan) -> PhaseCost | None:
        work = phase.work
        attrs = dict(work.attributes)
        engine = work.engine
        if work.kind != "compute":
            return None
        if attrs.get("op") != "elementwise" and engine != "tensor":
            return None
        if engine == "tensor":
            dtype = str(attrs.get("input_dtype", "float16"))
            resource = "tensor.fp16" if dtype in ("float16", "bfloat16") else None
            if resource is None or work.flops <= 0.0:
                return None
            duration = self._duration(resource, work.flops)
            return PhaseCost(
                duration,
                (ResourceCost("tensor", duration),),
                "resource_capacity_bound",
                self.profile.capacity(resource).provenance.source,
                {"capacity_resource": resource},
            )
        if engine == "cuda":
            dtype = str(attrs.get("dtype", "float32"))
            resource = "cuda.fp16" if dtype in ("float16", "bfloat16") else "cuda.fp32"
            cuda_work = float(attrs.get("cuda_flops", work.flops))
            if cuda_work <= 0.0:
                return None
            duration = self._duration(resource, cuda_work)
            return PhaseCost(
                duration,
                (ResourceCost("cuda", duration),),
                "resource_capacity_bound",
                self.profile.capacity(resource).provenance.source,
                {"capacity_resource": resource},
            )
        if engine == "sfu":
            cuda_work = float(attrs.get("cuda_flops", 0.0))
            sfu_work = float(attrs.get("sfu_ops", 0.0))
            if sfu_work <= 0.0:
                return None
            cuda_resource = (
                "cuda.fp16"
                if str(attrs.get("dtype", "float32")) in ("float16", "bfloat16")
                else "cuda.fp32"
            )
            cuda_time = (
                self._duration(cuda_resource, cuda_work) if cuda_work > 0.0 else 0.0
            )
            sfu_time = self._duration("sfu", sfu_work)
            # Expression-tree operations are dependency ordered.  Resource
            # intervals remain separate, while latency is their serial bound.
            latency = cuda_time + sfu_time + 1.0e-15
            resources = (
                ((ResourceCost("cuda", cuda_time),) if cuda_time > 0.0 else ())
                + (ResourceCost("sfu", sfu_time, cuda_time),)
            )
            sources = {
                self.profile.capacity("sfu").provenance.source,
                self.profile.capacity(cuda_resource).provenance.source,
            }
            return PhaseCost(
                latency,
                resources,
                "resource_capacity_bound",
                "; ".join(sorted(sources)),
                {"capacity_resources": (cuda_resource, "sfu")},
            )
        return None

    def resolve(self, phase: SchedulePhasePlan) -> PhaseCost:
        value = self.try_resolve(phase)
        if value is None:
            raise KeyError(
                f"resource capacities cannot resolve phase {phase.id!r} "
                f"({phase.work.kind}/{phase.work.engine})"
            )
        return value

    def coverage(
        self, phases: tuple[SchedulePhasePlan, ...]
    ) -> CostCoverageReport:
        return _resolver_coverage(self, phases)


class ModelFeasibleBoundPlanCostOracle:
    """TileSight-style optimistic resource costs for decoded primitives.

    This is a model-feasible bound, not proof that the compiled implementation
    can physically attain the selected cross-resource overlap.  Different
    resource demands inside one phase use TileSight's roofline max. Device-
    shared memory traffic is rebound for underfilled waves; per-SM resources
    retain their full-device-to-per-SM conversion.
    """

    def __init__(
        self,
        profile: Any,
        *,
        fallback_utilization: float = 0.85,
        context: PlanWaveContext | None = None,
    ) -> None:
        if not 0.0 < fallback_utilization <= 1.0:
            raise ValueError("fallback utilization must be in (0, 1]")
        self.profile = profile
        self.fallback_utilization = fallback_utilization
        self.context = context

    def bind_context(
        self, context: PlanWaveContext
    ) -> "ModelFeasibleBoundPlanCostOracle":
        return ModelFeasibleBoundPlanCostOracle(
            self.profile,
            fallback_utilization=self.fallback_utilization,
            context=context,
        )

    def _duration(
        self,
        resource: str,
        amount: float,
        *,
        device_shared: bool = False,
    ) -> float:
        capacity = self.profile.capacity(resource)
        parallel_units = self.profile.sm_count
        if device_shared and self.context is not None:
            parallel_units = self.context.active_physical_sms
        utilization = (
            1.0
            if capacity.provenance.kind == "local_workload_microbenchmark"
            else self.fallback_utilization
        )
        return amount * parallel_units / capacity.capacity_per_s / utilization

    def _source(self, resources: tuple[str, ...]) -> str:
        return "; ".join(
            sorted({self.profile.capacity(item).provenance.source for item in resources})
        )

    def try_resolve(self, phase: SchedulePhasePlan) -> PhaseCost | None:
        work = phase.work
        attrs = dict(work.attributes)
        engine = work.engine or "cuda"
        demands: list[tuple[str, str, float, bool]] = []
        if engine == "tensor" and work.flops > 0.0:
            demands.append(("tensor", "tensor.fp16", work.flops, False))
        elif engine == "sfu":
            cuda_work = float(attrs.get("cuda_flops", 0.0))
            sfu_work = float(attrs.get("sfu_ops", 0.0))
            if cuda_work > 0.0:
                demands.append(("cuda", "cuda.fp32", cuda_work, False))
            if sfu_work > 0.0:
                demands.append(("sfu", "sfu", sfu_work, False))
        elif engine == "cuda":
            amount = float(attrs.get("cuda_flops", work.flops))
            if amount <= 0.0:
                amount = float(attrs.get("element_count", 0.0))
            if amount > 0.0:
                demands.append(("cuda", "cuda.fp32", amount, False))
        elif engine in ("tma", "tma_store") and work.bytes > 0.0:
            demands.extend(
                (
                    (engine, "memory.ddr", work.bytes, True),
                    (engine, "memory.l2", work.bytes, True),
                    (engine, "memory.smem", work.bytes, False),
                )
            )
        elif engine in ("ldst", "smem") and work.bytes > 0.0:
            # Register/fragment copies do not yet have a local calibration.
            # SMEM bandwidth is an optimistic LD/ST datapath proxy.
            demands.append((engine, "memory.smem", work.bytes, False))
        if not demands:
            return None

        resolved = tuple(
            (
                resource_name,
                capacity_name,
                self._duration(capacity_name, amount, device_shared=device_shared),
            )
            for resource_name, capacity_name, amount, device_shared in demands
        )
        # Multiple bottleneck candidates for one phase share a TileSight
        # scheduling resource and therefore collapse to its roofline maximum.
        by_resource: dict[str, float] = {}
        for resource_name, _capacity_name, duration in resolved:
            by_resource[resource_name] = max(
                by_resource.get(resource_name, 0.0), duration
            )
        latency = max(by_resource.values())
        capacity_names = tuple(item[1] for item in resolved)
        return PhaseCost(
            latency,
            tuple(
                ResourceCost(resource_name, duration)
                for resource_name, duration in by_resource.items()
            ),
            "resource_capacity_bound",
            self._source(capacity_names),
            {
                "model": "tilesight_roofline_model_feasible_bound",
                "capacity_resources": capacity_names,
                "fallback_utilization": self.fallback_utilization,
            },
        )

    def resolve(self, phase: SchedulePhasePlan) -> PhaseCost:
        value = self.try_resolve(phase)
        if value is None:
            raise KeyError(
                f"model-feasible cost cannot resolve phase {phase.id!r} "
                f"({phase.work.kind}/{phase.work.engine})"
            )
        return value

    def coverage(
        self, phases: tuple[SchedulePhasePlan, ...]
    ) -> CostCoverageReport:
        return _resolver_coverage(self, phases)


class CompositePlanCostOracle:
    """Resolve through ordered providers and retain an auditable coverage map."""

    def __init__(self, providers: tuple[Any, ...]) -> None:
        self.providers = providers
        self.resolutions: dict[str, PhaseCost] = {}

    def bind_context(self, context: PlanWaveContext) -> "CompositePlanCostOracle":
        return CompositePlanCostOracle(
            tuple(
                provider.bind_context(context)
                if callable(getattr(provider, "bind_context", None))
                else provider
                for provider in self.providers
            )
        )

    def try_resolve(self, phase: SchedulePhasePlan) -> PhaseCost | None:
        for provider in self.providers:
            method = getattr(provider, "try_resolve", None)
            if method is None:
                continue
            value = method(phase)
            if value is not None:
                self.resolutions[phase.id] = value
                return value
        return None

    def resolve(self, phase: SchedulePhasePlan) -> PhaseCost:
        value = self.try_resolve(phase)
        if value is None:
            raise KeyError(
                f"no calibrated or capacity-bound cost for phase {phase.id!r}"
            )
        return value

    def coverage(
        self,
        phases: tuple[SchedulePhasePlan, ...],
    ) -> CostCoverageReport:
        entries = []
        for phase in phases:
            value = self.try_resolve(phase)
            if value is None:
                entries.append(
                    CostCoverageEntry(
                        phase.id,
                        phase.work.engine,
                        phase.work.kind,
                        "unresolved",
                        None,
                        "no exact workload calibration and capacity fallback refused",
                    )
                )
            else:
                status = _coverage_status(value)
                entries.append(
                    CostCoverageEntry(
                        phase.id,
                        phase.work.engine,
                        phase.work.kind,
                        status,
                        value.source,
                    )
                )
        return CostCoverageReport(tuple(entries))
