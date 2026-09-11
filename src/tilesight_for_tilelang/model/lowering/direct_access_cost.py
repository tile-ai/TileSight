"""Formal H200 direct-global-store cost resolver.

This module is deliberately narrow.  It consumes proved semantic access
streams, cache-owned physical bytes, a finite launch, and one independently
validated calibration pack.  It does not inspect kernel names or operation
families and it never falls back to guessed stream fields.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from math import ceil, isfinite
from pathlib import Path
from types import MappingProxyType
from typing import Any

from tilesight_for_tilelang.contracts import content_digest
from tilesight_for_tilelang.model.lowering.transfer_contracts import (
    AccessStreamProjectionSet,
    EvidenceOwner,
    ExactAccessStreamFact,
    LocalCompletionContribution,
    ResourceServiceContribution,
    TransferCostContribution,
)

_PROFILE_ID = "h200-sm90a-1500mhz-direct-store-v4"
_SCHEMA_VERSION = "h200-direct-global-store-model/v4"


def direct_store_v4_domain_issues(
    *,
    pack: Mapping[str, Any],
    stream: ExactAccessStreamFact,
    block_threads: int,
    configured_residency: int,
) -> tuple[str, ...]:
    """Return stable reasons why one proved stream is outside v4 validity."""

    supported = pack["supported_workload"]
    checks = (
        ("block_threads", block_threads, supported["block_threads"]),
        (
            "max_accesses_per_thread",
            stream.max_accesses_per_thread,
            supported["max_accesses_per_thread"],
        ),
        (
            "participating_threads",
            stream.participating_threads,
            supported["participating_threads"],
        ),
        (
            "requested_resident_ctas_per_sm",
            configured_residency,
            supported["requested_resident_ctas_per_sm"],
        ),
    )
    issues = [
        f"{name}_outside_calibration_validity"
        for name, value, (lower, upper) in checks
        if not int(lower) <= value <= int(upper)
    ]
    if stream.semantic_access_bytes not in supported["semantic_access_bytes"]:
        issues.append("semantic_access_bytes_outside_calibration_validity")
    if stream.coalescing_policy != supported["coalescing_policy"]:
        issues.append("coalescing_policy_outside_calibration_validity")
    return tuple(issues)


def default_direct_store_v4_pack_path() -> Path:
    """Locate the promoted pack in a checkout or an installed wheel."""

    candidates = (
        Path(__file__).resolve().parents[4]
        / "calibration_packs"
        / _PROFILE_ID
        / "manifest.json",
        Path(__file__).resolve().parents[3]
        / "share"
        / "tilesight-for-tilelang"
        / "calibration_packs"
        / _PROFILE_ID
        / "manifest.json",
        Path(sys.prefix)
        / "share"
        / "tilesight-for-tilelang"
        / "calibration_packs"
        / _PROFILE_ID
        / "manifest.json",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"calibration pack {_PROFILE_ID!r} is not installed")


def load_direct_store_v4_pack(path: str | Path) -> Mapping[str, Any]:
    """Load and authenticate the independently promoted v4 pack."""

    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    claimed = payload.get("pack_digest")
    unsigned = {key: value for key, value in payload.items() if key != "pack_digest"}
    if claimed != content_digest(unsigned):
        raise ValueError("direct-store v4 pack digest drifted")
    if payload.get("schema_version") != _SCHEMA_VERSION:
        raise ValueError("unsupported direct-store calibration schema")
    if payload.get("status") != "validated_for_formal_oracle_p3":
        raise ValueError("direct-store pack is not promoted for the formal oracle")
    validity = payload.get("validity", {})
    if validity.get("formal_oracle_installation_allowed") is not True:
        raise ValueError("direct-store pack is not admitted to the formal oracle")
    if validity.get("calibration_gate_passed") is not True or validity.get(
        "primitive_holdout_gate_passed"
    ) is not True:
        raise ValueError("direct-store pack lacks calibration or holdout evidence")
    return MappingProxyType(payload)


@dataclass(frozen=True)
class DirectAccessPhaseBinding:
    """One official phase bound to one proved write-only stream."""

    phase_id: str
    stream: ExactAccessStreamFact
    physical_bytes_per_cta: int
    memory_demand_digest: str
    memory_hierarchy_evidence_digests: tuple[str, ...]
    shared_memory_evidence_digests: tuple[str, ...]
    memory_capacity_digest: str

    def __post_init__(self) -> None:
        if not self.phase_id or self.phase_id.strip() != self.phase_id:
            raise ValueError("direct-access phase ID must be normalized")
        if self.stream.direction != "write":
            raise ValueError("direct-store v4 accepts only write streams")
        if type(self.physical_bytes_per_cta) is not int or self.physical_bytes_per_cta <= 0:
            raise ValueError("physical bytes per CTA must be positive")
        for digest in (
            self.memory_demand_digest,
            *self.memory_hierarchy_evidence_digests,
            *self.shared_memory_evidence_digests,
            self.memory_capacity_digest,
        ):
            if len(digest) != 64:
                raise ValueError("direct-access evidence digest must be SHA-256")


@dataclass(frozen=True)
class DirectAccessCostResolution:
    """One context-bound contribution plus its finite-launch audit values."""

    contribution: TransferCostContribution
    total_local_completion_s: float
    total_resource_service_s: float
    execution_wave_count: int
    completion_policy: str
    memory_demand_digest: str
    memory_hierarchy_evidence_digests: tuple[str, ...]
    shared_memory_evidence_digests: tuple[str, ...]
    memory_capacity_digest: str
    pack_digest: str


@dataclass(frozen=True)
class H200DirectAccessCostProvider:
    """Resolve finite-launch direct-store costs for official TileSight waves."""

    pack: Mapping[str, Any]
    bindings: tuple[DirectAccessPhaseBinding, ...]
    total_work_units: int
    block_threads: int
    configured_residency: int

    def __post_init__(self) -> None:
        phase_ids = tuple(item.phase_id for item in self.bindings)
        if len(phase_ids) != len(set(phase_ids)):
            raise ValueError("direct-access provider repeats a phase")
        for name in ("total_work_units", "block_threads", "configured_residency"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.pack.get("schema_version") != _SCHEMA_VERSION:
            raise ValueError("direct-access provider requires a v4 pack")
        object.__setattr__(self, "pack", MappingProxyType(dict(self.pack)))

    @property
    def pack_digest(self) -> str:
        return str(self.pack["pack_digest"])

    def binding(self, phase_id: str) -> DirectAccessPhaseBinding | None:
        return next((item for item in self.bindings if item.phase_id == phase_id), None)

    def _validate_domain(self, binding: DirectAccessPhaseBinding) -> None:
        issues = direct_store_v4_domain_issues(
            pack=self.pack,
            stream=binding.stream,
            block_threads=self.block_threads,
            configured_residency=self.configured_residency,
        )
        if issues:
            raise ValueError(f"direct-store v4 domain rejected: {', '.join(issues)}")

    def _local_completion_s(self, binding: DirectAccessPhaseBinding) -> float:
        local = self.pack["local_completion"]
        active_warps = ceil(binding.stream.participating_threads / 32)
        return (
            int(local["startup_cycles"])
            + int(local["cycles_per_access_round"])
            * binding.stream.max_accesses_per_thread
            + int(local["cycles_per_active_warp"]) * active_warps
        ) / int(local["sm_clock_hz"])

    def _total_service_s(self, binding: DirectAccessPhaseBinding) -> float:
        service = self.pack["resource_service"]
        sm_count = int(self.pack["target"]["sm_count"])
        device_rate = float(service["device_bandwidth_bytes_per_s"])
        single_sm_rate = float(
            service["per_sm_bandwidth_bytes_per_s_by_residency"]["1"]
        )
        capacity = sm_count * self.configured_residency
        remaining = min(self.total_work_units, capacity)
        total = 0.0
        while remaining:
            active = min(remaining, sm_count)
            rate = min(device_rate, active * single_sm_rate)
            total += binding.physical_bytes_per_cta * active / rate
            remaining -= active
        overflow = max(self.total_work_units - capacity, 0)
        return total + binding.physical_bytes_per_cta * overflow / device_rate

    def resolve(self, phase_id: str, context: Any) -> DirectAccessCostResolution | None:
        """Return a context-bound contribution or ``None`` for an unrelated phase."""

        binding = self.binding(phase_id)
        if binding is None:
            return None
        self._validate_domain(binding)
        sm_count = int(self.pack["target"]["sm_count"])
        if context.physical_sm_count != sm_count:
            raise ValueError("official context SM count differs from direct-store pack")
        context_residency = int(context.resident_work_units_per_slot)
        if not 1 <= context_residency <= self.configured_residency:
            raise ValueError("official wave residency is inconsistent with the launch")

        local_s = self._local_completion_s(binding)
        wave_capacity = sm_count * self.configured_residency
        wave_count = ceil(self.total_work_units / wave_capacity)
        total_local_s = local_s * wave_count
        total_service_s = self._total_service_s(binding)
        # TileSight multiplies every per-CTA service by the context residency
        # when it constructs a resident group.  Distribute the finite-launch
        # service in proportion to the identical local execution waves so the
        # subsequent full-wave + tail sum reproduces the validated v4 max.
        group_service_s = local_s * total_service_s / total_local_s
        per_cta_service_s = group_service_s / context_residency
        if not isfinite(per_cta_service_s) or per_cta_service_s <= 0:
            raise ValueError("direct-store context service is not positive and finite")

        acceptance = int(
            self.pack["finite_acceptance"]["largest_demonstrated_cta_acceptance_bytes"]
        )
        relation = (
            "deferred" if binding.physical_bytes_per_cta <= acceptance else "blocking"
        )
        completion_owner = EvidenceOwner(
            model_id="tilelang.direct-store.completion-relation.v1",
            source_id="h200-direct-store-spatial-v4",
            payload_digest=self.pack_digest,
            assumptions=(f"finite_acceptance_bytes:{acceptance}",),
        )
        contribution = TransferCostContribution(
            LocalCompletionContribution(
                latency_s=local_s,
                calibration_id="h200.direct-store.local-completion.v4",
                source_id="h200-direct-store-spatial-v4",
                payload_digest=self.pack_digest,
                assumptions=(
                    "locked_sm_1500_mhz",
                    "ideal_contiguous",
                    "independent_accesses",
                ),
            ),
            (
                ResourceServiceContribution(
                    resource="memory.ddr",
                    service_time_s=per_cta_service_s,
                    offset_s=0.0,
                    completion_relation=relation,
                    calibration_id="h200.direct-store.resource-service.v4",
                    source_id="h200-direct-store-spatial-v4",
                    payload_digest=self.pack_digest,
                    assumptions=(
                        "resident_cohorts_plus_continuous_overflow",
                        "finite_launch_service_distributed_over_execution_waves",
                        f"total_work_units:{self.total_work_units}",
                    ),
                    completion_owner=completion_owner,
                ),
            ),
        )
        return DirectAccessCostResolution(
            contribution=contribution,
            total_local_completion_s=total_local_s,
            total_resource_service_s=total_service_s,
            execution_wave_count=wave_count,
            completion_policy=(
                "local_completion_with_deferred_resource_service"
                if relation == "deferred"
                else "complete_overlap_of_distinct_spatial_clocks"
            ),
            memory_demand_digest=binding.memory_demand_digest,
            memory_hierarchy_evidence_digests=(
                binding.memory_hierarchy_evidence_digests
            ),
            shared_memory_evidence_digests=(binding.shared_memory_evidence_digests),
            memory_capacity_digest=binding.memory_capacity_digest,
            pack_digest=self.pack_digest,
        )


def phase_binding_from_projections(
    *,
    phase_id: str,
    alternatives: tuple[AccessStreamProjectionSet, ...],
    physical_bytes_per_cta: int,
    memory_demand_digest: str,
    memory_hierarchy_evidence_digests: tuple[str, ...],
    shared_memory_evidence_digests: tuple[str, ...],
    memory_capacity_digest: str,
) -> DirectAccessPhaseBinding:
    """Bind guarded alternatives only when their exact write streams agree."""

    if not alternatives or any(item.status != "exact" for item in alternatives):
        raise ValueError("direct-store phase requires exact access alternatives")
    streams = tuple(item.streams for item in alternatives)
    if any(len(items) != 1 for items in streams):
        raise ValueError("direct-store phase requires one write-only stream")
    exact = tuple(items[0] for items in streams)
    if any(type(item) is not ExactAccessStreamFact for item in exact):
        raise ValueError("direct-store phase contains an unresolved stream")
    first = exact[0]
    comparable = (
        first.direction,
        first.total_logical_bytes,
        first.participating_threads,
        first.semantic_access_bytes,
        first.total_access_count,
        first.max_accesses_per_thread,
        first.coalescing_policy,
    )
    if any(
        (
            item.direction,
            item.total_logical_bytes,
            item.participating_threads,
            item.semantic_access_bytes,
            item.total_access_count,
            item.max_accesses_per_thread,
            item.coalescing_policy,
        )
        != comparable
        for item in exact[1:]
    ):
        raise ValueError("guarded direct-store alternatives have unequal workloads")
    return DirectAccessPhaseBinding(
        phase_id=phase_id,
        stream=first,
        physical_bytes_per_cta=physical_bytes_per_cta,
        memory_demand_digest=memory_demand_digest,
        memory_hierarchy_evidence_digests=memory_hierarchy_evidence_digests,
        shared_memory_evidence_digests=shared_memory_evidence_digests,
        memory_capacity_digest=memory_capacity_digest,
    )


__all__ = [
    "DirectAccessCostResolution",
    "DirectAccessPhaseBinding",
    "H200DirectAccessCostProvider",
    "default_direct_store_v4_pack_path",
    "direct_store_v4_domain_issues",
    "load_direct_store_v4_pack",
    "phase_binding_from_projections",
]
