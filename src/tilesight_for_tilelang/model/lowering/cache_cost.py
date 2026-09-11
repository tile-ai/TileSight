"""Bridge passive-cache traffic evidence into per-phase TileSight resources."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Any

from tilesight_for_tilelang.contracts import content_digest
from tilesight_for_tilelang.vnext_schema import AnalysisPlanBundle
from tilesight_for_tilelang.model.lowering.cache import (
    CacheArchitectureSnapshot,
    CacheModelConfigSnapshot,
    CacheProjectionPolicy,
    CacheProjectionRequest,
    MemoryHierarchyEvidence,
    MemoryServiceCapacitySnapshot,
)
from tilesight_for_tilelang.model.lowering.cache_projection import evaluate_cache_projection, project_cache_problem
from tilesight_for_tilelang.contracts.work import MultiplicityLedger
from tilesight_for_tilelang.model.lowering.transfer_contracts import (
    EvidenceOwner,
    ResourceCompletionBinding,
    ResourceServiceContribution,
    TransferCostContribution,
)


@dataclass(frozen=True)
class CacheProjectionBlocker:
    region_id: str
    code: str
    message: str
    uncovered_access_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.region_id or not self.code or not self.message:
            raise ValueError("cache projection blocker requires stable identity")
        if len(self.uncovered_access_ids) != len(set(self.uncovered_access_ids)):
            raise ValueError("cache projection blocker repeats an access")


@dataclass(frozen=True)
class CacheProviderBuildOutcome:
    provider: CachePhaseCostProvider | None
    blockers: tuple[CacheProjectionBlocker, ...]

    def __post_init__(self) -> None:
        if (self.provider is None) != bool(self.blockers):
            raise ValueError("cache provider outcome must be usable or blocked")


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
        if not self.evidence_digests or any(
            len(item) != 64 for item in self.evidence_digests
        ):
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
class SharedMemoryPhaseEvidence:
    """Adapter-owned shared-memory demand for one official TileSight phase."""

    phase_id: str
    read_bytes_per_occurrence: float
    write_bytes_per_occurrence: float
    evidence_digest: str
    semantic_operation_ids: tuple[str, ...]
    bank_conflict_policy: str = "ideal_conflict_free"

    def __post_init__(self) -> None:
        if not self.phase_id:
            raise ValueError("shared-memory phase evidence needs a phase ID")
        for name in ("read_bytes_per_occurrence", "write_bytes_per_occurrence"):
            value = getattr(self, name)
            if (
                type(value) not in {int, float}
                or not isfinite(float(value))
                or value < 0
            ):
                raise ValueError(f"{name} must be finite and non-negative")
        if self.read_bytes_per_occurrence + self.write_bytes_per_occurrence <= 0:
            raise ValueError("shared-memory evidence must contain traffic")
        if len(self.evidence_digest) != 64:
            raise ValueError("shared-memory evidence digest must be SHA-256")
        if not self.semantic_operation_ids or len(self.semantic_operation_ids) != len(
            set(self.semantic_operation_ids)
        ):
            raise ValueError(
                "shared-memory evidence requires unique semantic operations"
            )
        if self.bank_conflict_policy != "ideal_conflict_free":
            raise ValueError("unsupported shared-memory bank-conflict policy")


@dataclass(frozen=True)
class CacheIntegrationOutcome:
    """Typed result of the optional cache refinement for one model request."""

    status: str
    provider: CachePhaseCostProvider | None
    hierarchy_evidence: tuple[MemoryHierarchyEvidence, ...] = ()
    shared_memory_evidence: tuple[SharedMemoryPhaseEvidence, ...] = ()
    phase_bindings: tuple[tuple[str, str], ...] = ()
    reason_code: str | None = None
    reason: str | None = None
    semantic_shared_bytes_per_cta: int | None = None
    compiled_static_smem_bytes_per_cta: int | None = None
    compiled_dynamic_smem_bytes_per_cta: int | None = None
    capacity_bytes_per_sm: int | None = None
    blockers: tuple[CacheProjectionBlocker, ...] = ()

    def __post_init__(self) -> None:
        if self.status not in {
            "cache_complete",
            "cache_approximate",
            "cache_fallback",
            "cache_failed",
        }:
            raise ValueError("unknown cache integration status")
        usable = self.status in {"cache_complete", "cache_approximate"}
        if usable != (self.provider is not None):
            raise ValueError("cache integration status disagrees with provider")
        if usable and not self.hierarchy_evidence:
            raise ValueError("usable cache integration needs hierarchy evidence")
        if usable and not self.phase_bindings:
            raise ValueError(
                "usable cache integration needs resolved/official phase bindings"
            )
        if not usable and (self.hierarchy_evidence or self.shared_memory_evidence):
            raise ValueError("unusable cache integration cannot carry numeric evidence")
        if not usable and self.phase_bindings:
            raise ValueError("unusable cache integration cannot carry phase bindings")
        if len(self.phase_bindings) != len(set(self.phase_bindings)) or any(
            not source or not target for source, target in self.phase_bindings
        ):
            raise ValueError("cache integration has invalid phase bindings")
        if usable and (self.reason_code is not None or self.reason is not None):
            raise ValueError("usable cache integration cannot carry a decline reason")
        if not usable and (not self.reason_code or not self.reason):
            raise ValueError("cache fallback/failure requires a stable reason")
        if usable and self.blockers:
            raise ValueError("usable cache integration cannot carry blockers")
        for name in (
            "semantic_shared_bytes_per_cta",
            "compiled_static_smem_bytes_per_cta",
            "compiled_dynamic_smem_bytes_per_cta",
            "capacity_bytes_per_sm",
        ):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError(f"{name} must be a non-negative integer or unknown")

    @classmethod
    def fallback(
        cls,
        code: str,
        reason: str,
        blockers: tuple[CacheProjectionBlocker, ...] = (),
    ) -> CacheIntegrationOutcome:
        return cls(
            "cache_fallback",
            None,
            reason_code=code,
            reason=reason,
            blockers=blockers,
        )


@dataclass(frozen=True)
class CachePhaseCostProvider:
    """Context-aware memory service provider consumed by the existing oracle."""

    capacity: MemoryServiceCapacitySnapshot
    demands: tuple[PhaseMemoryServiceDemand, ...]
    hierarchy_evidence: tuple[MemoryHierarchyEvidence, ...] = ()
    incomplete_region_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        phase_ids = tuple(item.phase_id for item in self.demands)
        if len(phase_ids) != len(set(phase_ids)):
            raise ValueError("cache phase provider has duplicate phase demands")
        if len(self.incomplete_region_ids) != len(set(self.incomplete_region_ids)):
            raise ValueError("cache phase provider repeats incomplete regions")
        expected = {digest for item in self.demands for digest in item.evidence_digests}
        actual = {content_digest(item) for item in self.hierarchy_evidence}
        if self.hierarchy_evidence and actual != expected:
            raise ValueError("cache provider evidence differs from demand ownership")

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

    def refine_transfer_contribution(
        self,
        phase_id: str,
        *,
        active_physical_sms: int,
        contribution: TransferCostContribution,
        completion_bindings: tuple[ResourceCompletionBinding, ...],
    ) -> TransferCostContribution:
        """Replace only hierarchy service times, using explicit order bindings.

        The cache provider owns bytes and capacities, not whether an interval
        blocks completion.  Callers must bind relation and offset independently
        for every resolved hierarchy resource.
        """

        resolution = self.services(phase_id, active_physical_sms=active_physical_sms)
        if resolution is None:
            return contribution
        if len(contribution.resource_services) != 1:
            raise ValueError(
                "cache refinement requires one pre-hierarchy transfer service"
            )
        hierarchy_services, demand_digest, evidence_digests, shared_digests = resolution
        original = contribution.resource_services[0]
        bindings = {item.resource: item for item in completion_bindings}
        if len(bindings) != len(completion_bindings):
            raise ValueError("cache completion bindings repeat a resource")
        if set(bindings) != set(hierarchy_services):
            raise ValueError(
                "cache completion bindings must exactly cover hierarchy services"
            )
        source_by_resource = dict(self.capacity.resource_sources)
        upstream = (
            EvidenceOwner(
                model_id=original.calibration_id,
                source_id=original.source_id,
                payload_digest=original.payload_digest,
                assumptions=original.assumptions,
            ),
            *original.upstream_service_owners,
        )
        replacements = tuple(
            ResourceServiceContribution(
                resource=resource,
                service_time_s=service_time,
                offset_s=bindings[resource].offset_s,
                completion_relation=bindings[resource].completion_relation,
                calibration_id=("tilesight.cache-service.h200.v1"),
                source_id=source_by_resource[resource],
                payload_digest=self.capacity.architecture_payload_digest,
                assumptions=(
                    "cache_hierarchy_projection",
                    f"memory_demand:{demand_digest}",
                    *(f"hierarchy_evidence:{item}" for item in evidence_digests),
                    *(f"shared_evidence:{item}" for item in shared_digests),
                ),
                completion_owner=bindings[resource].owner,
                upstream_service_owners=upstream,
                upstream_completion_owners=(
                    original.completion_owner,
                    *original.upstream_completion_owners,
                ),
            )
            for resource, service_time in sorted(hierarchy_services.items())
        )
        return TransferCostContribution(contribution.local_completion, replacements)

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
            self.hierarchy_evidence,
            self.incomplete_region_ids,
        )


def _architecture_snapshot(
    arch: Any, tilesight_revision: str
) -> CacheArchitectureSnapshot:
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
        l1_5_associativity=(None if group is None else int(arch.l1_5_associativity)),
        l1_5_cacheline_bytes=(
            None if group is None else int(arch.l1_5_cacheline_bytes)
        ),
        smem_capacity_per_sm_bytes=int(arch.configurable_smem_capacity),
    )


def _capacity_snapshot(
    arch: Any, tilesight_revision: str
) -> MemoryServiceCapacitySnapshot:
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
    multiplicity: MultiplicityLedger | None = None,
) -> CachePhaseCostProvider | None:
    """Project request regions independently and merge equal phase demands."""

    return build_cache_phase_cost_provider_detailed(
        bundle,
        modeling_region_ids=modeling_region_ids,
        arch=arch,
        tilesight_revision=tilesight_revision,
        multiplicity=multiplicity,
    ).provider


def build_cache_phase_cost_provider_detailed(
    bundle: AnalysisPlanBundle,
    *,
    modeling_region_ids: tuple[str, ...],
    arch: Any,
    tilesight_revision: str,
    multiplicity: MultiplicityLedger | None = None,
) -> CacheProviderBuildOutcome:
    """Build a provider while retaining region-local projection blockers."""

    if type(bundle) is not AnalysisPlanBundle or bundle.resolved_schedule is None:
        return CacheProviderBuildOutcome(
            None,
            (
                CacheProjectionBlocker(
                    "schedule:unresolved",
                    "CACHE_SCHEDULE_UNRESOLVED",
                    "cache projection requires a resolved schedule",
                ),
            ),
        )
    if not modeling_region_ids:
        return CacheProviderBuildOutcome(
            None,
            (
                CacheProjectionBlocker(
                    "cache-region:unselected",
                    "CACHE_PROJECTION_EMPTY_REGION_SET",
                    "numeric request selected no cache-modeling region",
                ),
            ),
        )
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
    hierarchy_evidence: list[MemoryHierarchyEvidence] = []
    blockers: list[CacheProjectionBlocker] = []
    for region_id in modeling_region_ids:
        projection = project_cache_problem(
            CacheProjectionRequest(
                "cache-projection-request/v1",
                bundle,
                region_id,
                architecture,
                config,
                CacheProjectionPolicy(transaction_policy="ideal_aligned"),
                multiplicity,
            )
        )
        if projection.problem is None:
            incomplete.append(region_id)
            diagnostic = (
                projection.report.diagnostics[0]
                if projection.report.diagnostics
                else None
            )
            blockers.append(
                CacheProjectionBlocker(
                    region_id,
                    (
                        diagnostic.code
                        if diagnostic is not None
                        else "CACHE_PROJECTION_UNSUPPORTED"
                    ),
                    (
                        diagnostic.message
                        if diagnostic is not None
                        else "cache projection lacks representable evidence"
                    ),
                    projection.report.uncovered_access_ids,
                )
            )
            continue
        evidence = evaluate_cache_projection(
            projection, tilesight_revision=tilesight_revision
        )
        hierarchy_evidence.append(evidence)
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
        if not blockers:
            blockers.append(
                CacheProjectionBlocker(
                    modeling_region_ids[0],
                    "CACHE_PROJECTION_EMPTY",
                    "cache projection produced no phase demand",
                )
            )
        return CacheProviderBuildOutcome(None, tuple(blockers))
    return CacheProviderBuildOutcome(
        CachePhaseCostProvider(
            _capacity_snapshot(arch, tilesight_revision),
            tuple(by_phase[item] for item in sorted(by_phase)),
            tuple(hierarchy_evidence),
            tuple(incomplete),
        ),
        (),
    )


__all__ = [
    "CacheIntegrationOutcome",
    "CachePhaseCostProvider",
    "CacheProjectionBlocker",
    "CacheProviderBuildOutcome",
    "PhaseMemoryServiceDemand",
    "SharedMemoryPhaseEvidence",
    "build_cache_phase_cost_provider",
    "build_cache_phase_cost_provider_detailed",
]
