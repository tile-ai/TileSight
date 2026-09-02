"""Bridge passive-cache traffic evidence into per-phase TileSight resources."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Any

from ..contracts import content_digest
from ..vnext_schema import AnalysisPlanBundle
from .cache import (
    CacheArchitectureSnapshot,
    CacheModelConfigSnapshot,
    CacheProjectionPolicy,
    CacheProjectionRequest,
    MemoryServiceCapacitySnapshot,
)
from .cache_projection import evaluate_cache_projection, project_cache_problem


@dataclass(frozen=True)
class PhaseMemoryServiceDemand:
    """Average hierarchy bytes consumed by one occurrence of one phase."""

    phase_id: str
    resource_bytes_per_occurrence: tuple[tuple[str, float], ...]
    semantic_access_ids: tuple[str, ...]
    evidence_digests: tuple[str, ...]
    alternative_count: int = 1
    shared_memory_evidence_digests: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        names = tuple(item[0] for item in self.resource_bytes_per_occurrence)
        if not self.phase_id or len(names) != len(set(names)):
            raise ValueError("phase memory demand has invalid identity/resources")
        if any(
            resource not in {"memory.ddr", "memory.l2", "memory.l1_5", "memory.smem"}
            or type(amount) not in {int, float}
            or not isfinite(float(amount))
            or amount < 0
            for resource, amount in self.resource_bytes_per_occurrence
        ):
            raise ValueError("phase memory demand contains invalid bytes")
        if not self.semantic_access_ids or len(self.semantic_access_ids) != len(
            set(self.semantic_access_ids)
        ):
            raise ValueError("phase memory demand requires unique semantic accesses")
        if not self.evidence_digests or any(len(item) != 64 for item in self.evidence_digests):
            raise ValueError("phase memory demand requires evidence digests")
        if len(self.shared_memory_evidence_digests) != len(
            set(self.shared_memory_evidence_digests)
        ) or any(len(item) != 64 for item in self.shared_memory_evidence_digests):
            raise ValueError("phase memory demand has invalid shared-memory evidence")
        if type(self.alternative_count) is not int or self.alternative_count <= 0:
            raise ValueError("phase memory demand alternative_count must be positive")

    @property
    def digest(self) -> str:
        return content_digest(self)


@dataclass(frozen=True)
class CachePhaseCostProvider:
    """Context-aware memory service provider consumed by the existing oracle."""

    capacity: MemoryServiceCapacitySnapshot
    demands: tuple[PhaseMemoryServiceDemand, ...]
    incomplete_region_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        phase_ids = tuple(item.phase_id for item in self.demands)
        if len(phase_ids) != len(set(phase_ids)):
            raise ValueError("cache phase provider has duplicate phase demands")
        if len(self.incomplete_region_ids) != len(set(self.incomplete_region_ids)):
            raise ValueError("cache phase provider repeats incomplete regions")

    @property
    def digest(self) -> str:
        return content_digest(self)

    def demand(self, phase_id: str) -> PhaseMemoryServiceDemand | None:
        return next((item for item in self.demands if item.phase_id == phase_id), None)

    def services(
        self, phase_id: str, *, active_physical_sms: int
    ) -> tuple[dict[str, float], str, tuple[str, ...], tuple[str, ...]] | None:
        demand = self.demand(phase_id)
        if demand is None:
            return None
        capacities = {
            "memory.ddr": self.capacity.ddr_effective_bytes_per_s,
            "memory.l2": self.capacity.l2_effective_bytes_per_s,
            "memory.l1_5": self.capacity.l1_5_effective_bytes_per_s,
            "memory.smem": self.capacity.smem_effective_bytes_per_s,
        }
        services = {
            resource: amount * active_physical_sms / float(capacities[resource])
            for resource, amount in demand.resource_bytes_per_occurrence
            if amount > 0 and capacities[resource] is not None
        }
        if not services:
            raise ValueError("cache-covered phase has no positive hierarchy service")
        return (
            services,
            demand.digest,
            demand.evidence_digests,
            demand.shared_memory_evidence_digests,
        )

    def remap_phase_ids(
        self,
        mapping: dict[str, str],
    ) -> CachePhaseCostProvider:
        """Bind resolved-schedule phase IDs to official lowering phase IDs."""

        remapped: dict[str, PhaseMemoryServiceDemand] = {}
        for demand in self.demands:
            target = mapping.get(demand.phase_id)
            if target is None:
                raise ValueError("cache demand has no official phase identity")
            value = PhaseMemoryServiceDemand(
                target,
                demand.resource_bytes_per_occurrence,
                demand.semantic_access_ids,
                demand.evidence_digests,
                demand.alternative_count,
                demand.shared_memory_evidence_digests,
            )
            previous = remapped.get(target)
            if previous is not None and (
                previous.resource_bytes_per_occurrence
                != value.resource_bytes_per_occurrence
            ):
                raise ValueError(
                    "phase remapping merges unequal memory demands; guarded "
                    "alternative frequency is not part of the v1 cost contract: "
                    f"{target}"
                )
            if (
                previous is not None
                and previous.resource_bytes_per_occurrence
                == value.resource_bytes_per_occurrence
            ):
                value = PhaseMemoryServiceDemand(
                    target,
                    value.resource_bytes_per_occurrence,
                    tuple(
                        dict.fromkeys(
                            (*previous.semantic_access_ids, *value.semantic_access_ids)
                        )
                    ),
                    tuple(
                        dict.fromkeys(
                            (*previous.evidence_digests, *value.evidence_digests)
                        )
                    ),
                    previous.alternative_count + value.alternative_count,
                    tuple(
                        dict.fromkeys(
                            (
                                *previous.shared_memory_evidence_digests,
                                *value.shared_memory_evidence_digests,
                            )
                        )
                    ),
                )
            remapped[target] = value
        return CachePhaseCostProvider(
            self.capacity,
            tuple(remapped[item] for item in sorted(remapped)),
            self.incomplete_region_ids,
        )


def _architecture_snapshot(arch: Any, tilesight_revision: str) -> CacheArchitectureSnapshot:
    if type(getattr(arch, "sm_count", None)) is not int:
        raise ValueError("cache integration requires a concrete TileSight architecture")
    group = getattr(arch, "l1_5_group_size", None)
    return CacheArchitectureSnapshot(
        architecture_id=f"{type(arch).__module__}.{type(arch).__qualname__}",
        source_revision=tilesight_revision,
        sm_count=arch.sm_count,
        l2_capacity_bytes=int(arch.l2_capacity),
        l1_5_group_size=None if group is None else int(group),
        l1_5_capacity_per_group_bytes=(
            None if group is None else int(arch.l1_5_capacity_per_group)
        ),
        l1_5_associativity=(
            None if group is None else int(arch.l1_5_associativity)
        ),
        l1_5_cacheline_bytes=(
            None if group is None else int(arch.l1_5_cacheline_bytes)
        ),
        smem_capacity_per_sm_bytes=int(arch.configurable_smem_capacity),
    )


def _capacity_snapshot(arch: Any, tilesight_revision: str) -> MemoryServiceCapacitySnapshot:
    if type(arch).__name__ != "H200_SXM":
        raise ValueError("memory service integration currently supports H200_SXM only")
    payload = {
        "profile": "H200_SXM.set_to_microbench",
        "sm_count": arch.sm_count,
        "ddr_bandwidth": arch.ddr_bandwidth,
        "l2_bandwidth": arch.l2_bandwidth,
        "l1_5_bandwidth": getattr(arch, "l1_5_bandwidth", None),
        "smem_bandwidth": arch.smem_bandwidth,
    }
    return MemoryServiceCapacitySnapshot(
        tilesight_revision=tilesight_revision,
        architecture_profile="H200_SXM.set_to_microbench",
        architecture_payload_digest=content_digest(payload),
        clock_policy="TileSight H200_SXM.set_to_microbench capacities",
        ddr_effective_bytes_per_s=float(arch.ddr_bandwidth),
        l2_effective_bytes_per_s=float(arch.l2_bandwidth),
        l1_5_effective_bytes_per_s=(
            None
            if getattr(arch, "l1_5_bandwidth", None) is None
            else float(arch.l1_5_bandwidth)
        ),
        smem_effective_bytes_per_s=float(arch.smem_bandwidth),
        resource_sources=(
            ("memory.ddr", "arch.ddr_bandwidth"),
            ("memory.l2", "arch.l2_bandwidth"),
            ("memory.l1_5", "arch.l1_5_bandwidth"),
            ("memory.smem", "arch.smem_bandwidth"),
        ),
    )


def build_cache_phase_cost_provider(
    bundle: AnalysisPlanBundle,
    *,
    modeling_region_ids: tuple[str, ...],
    arch: Any,
    tilesight_revision: str,
) -> CachePhaseCostProvider | None:
    """Project request regions independently and merge equal phase demands."""

    if type(bundle) is not AnalysisPlanBundle or bundle.resolved_schedule is None:
        return None
    architecture = _architecture_snapshot(arch, tilesight_revision)
    config = CacheModelConfigSnapshot(
        model_revision="cache-ir-v2-tile-units",
        backend="tile_reuse_distance",
        distance_unit="tile_allocation",
        reuse_unit_policy="minimum_enabled_allocation",
        l2_associativity=8,
        l2_cacheline_bytes=128,
        field_sources=(
            ("l2_associativity", "pinned TileSight cache model"),
            ("l2_cacheline_bytes", "pinned TileSight cache model"),
        ),
    )
    by_phase: dict[str, PhaseMemoryServiceDemand] = {}
    incomplete: list[str] = []
    for region_id in modeling_region_ids:
        projection = project_cache_problem(
            CacheProjectionRequest(
                "cache-projection-request/v1",
                bundle,
                region_id,
                architecture,
                config,
                CacheProjectionPolicy(transaction_policy="ideal_aligned"),
            )
        )
        if projection.problem is None:
            incomplete.append(region_id)
            continue
        evidence = evaluate_cache_projection(
            projection, tilesight_revision=tilesight_revision
        )
        evidence_digest = content_digest(evidence)
        access_ids_by_phase: dict[str, list[str]] = {}
        bytes_by_phase: dict[str, dict[str, float]] = {}
        for access in evidence.per_access:
            if access.request_count <= 0:
                raise ValueError("cache evidence has a non-positive request count")
            access_ids_by_phase.setdefault(access.phase_id, []).extend(
                access.semantic_access_ids
            )
            resources = bytes_by_phase.setdefault(access.phase_id, {})
            additions = {
                "memory.ddr": access.ddr_read_bytes + access.ddr_write_bytes,
                "memory.l2": access.l2_request_bytes,
                "memory.l1_5": access.l1_5_request_bytes,
            }
            for resource, total in additions.items():
                resources[resource] = resources.get(resource, 0.0) + (
                    total / access.request_count
                )
        for phase_id, resource_bytes in bytes_by_phase.items():
            demand = PhaseMemoryServiceDemand(
                phase_id,
                tuple(
                    (resource, amount)
                    for resource, amount in sorted(resource_bytes.items())
                    if amount > 0
                ),
                tuple(dict.fromkeys(access_ids_by_phase[phase_id])),
                (evidence_digest,),
                1,
            )
            previous = by_phase.get(phase_id)
            if previous is not None:
                if (
                    previous.resource_bytes_per_occurrence
                    != demand.resource_bytes_per_occurrence
                    or previous.semantic_access_ids != demand.semantic_access_ids
                ):
                    raise ValueError(
                        "repeated periodic classes disagree on phase memory demand"
                    )
                demand = PhaseMemoryServiceDemand(
                    phase_id,
                    previous.resource_bytes_per_occurrence,
                    previous.semantic_access_ids,
                    tuple(dict.fromkeys((*previous.evidence_digests, evidence_digest))),
                    previous.alternative_count,
                    previous.shared_memory_evidence_digests,
                )
            by_phase[phase_id] = demand
    # One provider is keyed only by semantic phase ID.  Persistent iteration
    # classes may deliberately reuse those IDs, so partial projection cannot be
    # represented without leaking a successful class's demand into a failed
    # class.  Until the key includes iteration-class context, cache ownership is
    # all-or-nothing for the requested region set.
    if incomplete or not by_phase:
        return None
    return CachePhaseCostProvider(
        _capacity_snapshot(arch, tilesight_revision),
        tuple(by_phase[item] for item in sorted(by_phase)),
        tuple(incomplete),
    )


__all__ = [
    "CachePhaseCostProvider",
    "PhaseMemoryServiceDemand",
    "build_cache_phase_cost_provider",
]
