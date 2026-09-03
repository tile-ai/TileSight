"""Stable data-only contracts returned by the public Python API and CLI."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, fields, is_dataclass
from math import isfinite
from typing import Any, Literal

from .contracts import content_digest
from .models import (
    AnalysisProvenance,
    CensusReport,
    CompilationArtifact,
    DeviceInfo,
    Diagnostic,
    EntryArtifact,
    StageResult,
    _freeze_json_mapping,
)

REPORT_SCHEMA_VERSION = "tilesight-for-tilelang-profile/1.4"
MODEL_REPORT_SCHEMA_VERSION = "tilesight-for-tilelang-model-performance/2"


def _identifier(name: str, value: str) -> str:
    if type(value) is not str or not value:
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _digest(name: str, value: str) -> str:
    _identifier(name, value)
    if len(value) != 64 or any(
        character not in "0123456789abcdef" for character in value
    ):
        raise ValueError(f"{name} must be a lowercase SHA-256 digest")
    return value


def _unique(name: str, values: tuple[str, ...], *, nonempty: bool = False) -> None:
    if nonempty and not values:
        raise ValueError(f"{name} must be non-empty")
    if any(type(item) is not str or not item for item in values):
        raise ValueError(f"{name} must contain non-empty strings")
    if len(values) != len(set(values)):
        raise ValueError(f"{name} must be unique")


def _rate(name: str, value: float) -> float:
    result = float(value)
    if not isfinite(result) or not 0.0 <= result <= 1.0:
        raise ValueError(f"{name} must be finite and lie in [0, 1]")
    return result


def _nonnegative(name: str, value: float) -> float:
    result = float(value)
    if not isfinite(result) or result < 0.0:
        raise ValueError(f"{name} must be finite and non-negative")
    return result


@dataclass(frozen=True)
class MemoryTrafficReport:
    payload_read_bytes: float
    payload_write_bytes: float
    l1_5_request_bytes: float
    l2_request_bytes: float
    ddr_read_bytes: float
    ddr_write_bytes: float
    rfo_bytes: float
    dirty_created_bytes: float | None
    dirty_eviction_writeback_bytes: float | None
    dirty_terminal_flush_bytes: float | None
    dirty_resident_bytes: float | None
    transaction_amplification_bytes: float
    l2_request_amplification: float | None = field(init=False)
    ddr_traffic_amplification: float | None = field(init=False)

    def __post_init__(self) -> None:
        dirty_names = (
            "dirty_created_bytes",
            "dirty_eviction_writeback_bytes",
            "dirty_terminal_flush_bytes",
            "dirty_resident_bytes",
        )
        for name in self.__dataclass_fields__:
            if name.endswith("_amplification") or name in dirty_names:
                continue
            object.__setattr__(self, name, _nonnegative(name, getattr(self, name)))
        dirty_values = tuple(getattr(self, name) for name in dirty_names)
        if any(value is None for value in dirty_values):
            if not all(value is None for value in dirty_values):
                raise ValueError(
                    "dirty traffic attribution must be complete or unavailable"
                )
        else:
            for name, value in zip(dirty_names, dirty_values, strict=True):
                object.__setattr__(self, name, _nonnegative(name, value))
        payload = self.payload_read_bytes + self.payload_write_bytes
        object.__setattr__(
            self,
            "l2_request_amplification",
            None if payload == 0.0 else self.l2_request_bytes / payload,
        )
        object.__setattr__(
            self,
            "ddr_traffic_amplification",
            (
                None
                if payload == 0.0
                else (self.ddr_read_bytes + self.ddr_write_bytes) / payload
            ),
        )
        if self.dirty_created_bytes is not None:
            assert self.dirty_eviction_writeback_bytes is not None
            assert self.dirty_terminal_flush_bytes is not None
            assert self.dirty_resident_bytes is not None
            dirty_error = abs(
                self.dirty_created_bytes
                - self.dirty_eviction_writeback_bytes
                - self.dirty_terminal_flush_bytes
                - self.dirty_resident_bytes
            )
            if dirty_error > 1e-9 * max(self.dirty_created_bytes, 1.0):
                raise ValueError("reported dirty traffic violates conservation")


@dataclass(frozen=True)
class CacheAccessReport:
    access_name: str
    semantic_access_ids: tuple[str, ...]
    resolved_phase_id: str
    semantic_placement: Literal["inner", "pre_loop", "post_loop"]
    tilesight_placement: str
    modeled_occurrence_scope: str
    request_count: float
    l1_5_hit_rate: float
    l2_served_rate: float
    l2_hit_rate_of_l1_5_misses: float
    ddr_miss_rate: float
    traffic: MemoryTrafficReport

    def __post_init__(self) -> None:
        if (
            not self.access_name
            or not self.resolved_phase_id
            or self.semantic_placement not in {"inner", "pre_loop", "post_loop"}
            or not self.tilesight_placement
            or not self.modeled_occurrence_scope
        ):
            raise ValueError("cache access report requires stable identity")
        if not self.semantic_access_ids or len(self.semantic_access_ids) != len(
            set(self.semantic_access_ids)
        ):
            raise ValueError("cache access report requires unique semantic access IDs")
        object.__setattr__(self, "semantic_access_ids", tuple(self.semantic_access_ids))
        if type(self.traffic) is not MemoryTrafficReport:
            raise TypeError("cache access report requires MemoryTrafficReport")
        if any(
            getattr(self.traffic, name) is not None
            for name in (
                "dirty_created_bytes",
                "dirty_eviction_writeback_bytes",
                "dirty_terminal_flush_bytes",
                "dirty_resident_bytes",
            )
        ):
            raise ValueError("per-access dirty traffic attribution must remain unknown")
        object.__setattr__(
            self, "request_count", _nonnegative("request_count", self.request_count)
        )
        for name in (
            "l1_5_hit_rate",
            "l2_served_rate",
            "l2_hit_rate_of_l1_5_misses",
            "ddr_miss_rate",
        ):
            object.__setattr__(self, name, _rate(name, getattr(self, name)))
        if (
            self.request_count > 0
            and abs(self.l1_5_hit_rate + self.l2_served_rate + self.ddr_miss_rate - 1.0)
            > 1e-9
        ):
            raise ValueError("cache access service rates must sum to one")


@dataclass(frozen=True)
class CacheModelAssumptions:
    model_revision: str
    backend: Literal["tile_reuse_distance"]
    distance_unit: Literal["tile_allocation"]
    reuse_unit_bytes: float
    reuse_unit_policy: Literal["minimum_enabled_allocation"]
    l2_associativity: int
    l2_cacheline_bytes: int
    field_sources: tuple[tuple[str, str], ...]

    def __post_init__(self) -> None:
        if not self.model_revision:
            raise ValueError("cache model revision must be non-empty")
        if (
            self.backend != "tile_reuse_distance"
            or self.distance_unit != "tile_allocation"
        ):
            raise ValueError("cache model identity is invalid")
        if self.reuse_unit_policy != "minimum_enabled_allocation":
            raise ValueError("cache reuse-unit policy is invalid")
        object.__setattr__(
            self,
            "reuse_unit_bytes",
            _nonnegative("reuse_unit_bytes", self.reuse_unit_bytes),
        )
        if self.reuse_unit_bytes == 0.0:
            raise ValueError("cache reuse unit must be positive")
        for name in ("l2_associativity", "l2_cacheline_bytes"):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive integer")
        object.__setattr__(self, "field_sources", tuple(self.field_sources))
        names = tuple(item[0] for item in self.field_sources)
        if (
            not names
            or len(names) != len(set(names))
            or any(
                len(item) != 2 or not item[0] or not item[1]
                for item in self.field_sources
            )
        ):
            raise ValueError("cache model field sources are invalid")


@dataclass(frozen=True)
class CacheTraversalProvenance:
    kind: Literal["panel_row", "row_major"]
    source: str
    sm_count: int
    row_panel: int | None = None
    wave_size: int | None = None

    def __post_init__(self) -> None:
        if not self.source or type(self.sm_count) is not int or self.sm_count <= 0:
            raise ValueError("cache traversal provenance requires stable identity")
        if self.kind == "panel_row":
            if (
                type(self.row_panel) is not int
                or self.row_panel <= 0
                or self.wave_size is not None
            ):
                raise ValueError("panel traversal provenance is invalid")
        elif self.kind == "row_major":
            if (
                type(self.wave_size) is not int
                or self.wave_size <= 0
                or self.row_panel is not None
            ):
                raise ValueError("row-major traversal provenance is invalid")
        else:
            raise ValueError("unknown cache traversal provenance")


@dataclass(frozen=True)
class CacheHierarchyReport:
    evidence_digest: str
    schema_version: str
    request_digest: str
    cache_problem_digest: str
    tilesight_revision: str
    status: Literal["complete", "approximate"]
    aggregate_l1_5_hit_rate: float
    aggregate_l2_hit_rate_of_l1_5_misses: float
    aggregate_ddr_miss_rate: float
    traffic: MemoryTrafficReport
    accesses: tuple[CacheAccessReport, ...]
    model_assumptions: CacheModelAssumptions
    traversal_provenance: CacheTraversalProvenance
    assumptions: tuple[str, ...] = ()
    diagnostics: tuple[Diagnostic, ...] = ()

    def __post_init__(self) -> None:
        if self.status not in {"complete", "approximate"}:
            raise ValueError("cache hierarchy report has an invalid status")
        if (
            len(self.evidence_digest) != 64
            or not self.schema_version
            or len(self.request_digest) != 64
            or len(self.cache_problem_digest) != 64
            or not self.tilesight_revision
            or not self.accesses
        ):
            raise ValueError("cache hierarchy report requires evidence and accesses")
        if type(self.traffic) is not MemoryTrafficReport:
            raise TypeError("cache hierarchy report requires MemoryTrafficReport")
        if any(
            getattr(self.traffic, name) is None
            for name in (
                "dirty_created_bytes",
                "dirty_eviction_writeback_bytes",
                "dirty_terminal_flush_bytes",
                "dirty_resident_bytes",
            )
        ):
            raise ValueError(
                "aggregate cache traffic requires complete dirty accounting"
            )
        if type(self.model_assumptions) is not CacheModelAssumptions:
            raise TypeError("cache hierarchy report requires model assumptions")
        if type(self.traversal_provenance) is not CacheTraversalProvenance:
            raise TypeError("cache hierarchy report requires traversal provenance")
        for name in (
            "aggregate_l1_5_hit_rate",
            "aggregate_l2_hit_rate_of_l1_5_misses",
            "aggregate_ddr_miss_rate",
        ):
            object.__setattr__(self, name, _rate(name, getattr(self, name)))
        object.__setattr__(self, "accesses", tuple(self.accesses))
        if any(type(item) is not CacheAccessReport for item in self.accesses):
            raise TypeError("cache hierarchy report has an invalid access")
        access_names = tuple(item.access_name for item in self.accesses)
        if len(access_names) != len(set(access_names)):
            raise ValueError("cache hierarchy report repeats an access name")
        object.__setattr__(self, "assumptions", tuple(self.assumptions))
        object.__setattr__(self, "diagnostics", tuple(self.diagnostics))
        if any(type(item) is not Diagnostic for item in self.diagnostics):
            raise TypeError("cache hierarchy report has an invalid diagnostic")
        if self.status == "approximate" and not self.assumptions:
            raise ValueError("approximate cache report must disclose assumptions")
        evidence_payload = {
            "schema_version": self.schema_version,
            "request_digest": self.request_digest,
            "cache_problem_digest": self.cache_problem_digest,
            "tilesight_revision": self.tilesight_revision,
            "status": self.status,
            "per_access": tuple(
                {
                    "cache_access_name": item.access_name,
                    "semantic_access_ids": item.semantic_access_ids,
                    "phase_id": item.resolved_phase_id,
                    "semantic_placement": item.semantic_placement,
                    "tilesight_placement": item.tilesight_placement,
                    "modeled_occurrence_scope": item.modeled_occurrence_scope,
                    "request_count": item.request_count,
                    "l1_5_hit_rate": item.l1_5_hit_rate,
                    "l2_served_rate": item.l2_served_rate,
                    "l2_hit_rate_of_l1_5_misses": (item.l2_hit_rate_of_l1_5_misses),
                    "ddr_miss_rate": item.ddr_miss_rate,
                    "payload_read_bytes": item.traffic.payload_read_bytes,
                    "payload_write_bytes": item.traffic.payload_write_bytes,
                    "l1_5_request_bytes": item.traffic.l1_5_request_bytes,
                    "l2_request_bytes": item.traffic.l2_request_bytes,
                    "ddr_read_bytes": item.traffic.ddr_read_bytes,
                    "ddr_write_bytes": item.traffic.ddr_write_bytes,
                    "rfo_bytes": item.traffic.rfo_bytes,
                    "transaction_amplification_bytes": (
                        item.traffic.transaction_amplification_bytes
                    ),
                }
                for item in self.accesses
            ),
            "aggregate_l1_5_hit_rate": self.aggregate_l1_5_hit_rate,
            "aggregate_l2_hit_rate_of_l1_5_misses": (
                self.aggregate_l2_hit_rate_of_l1_5_misses
            ),
            "aggregate_ddr_miss_rate": self.aggregate_ddr_miss_rate,
            "total_traffic": {
                name: getattr(self.traffic, name)
                for name in (
                    "payload_read_bytes",
                    "payload_write_bytes",
                    "l1_5_request_bytes",
                    "l2_request_bytes",
                    "ddr_read_bytes",
                    "ddr_write_bytes",
                    "rfo_bytes",
                    "dirty_created_bytes",
                    "dirty_eviction_writeback_bytes",
                    "dirty_terminal_flush_bytes",
                    "dirty_resident_bytes",
                    "transaction_amplification_bytes",
                )
            },
            "model_assumptions": {
                name: getattr(self.model_assumptions, name)
                for name in self.model_assumptions.__dataclass_fields__
            },
            "traversal_provenance": {
                name: getattr(self.traversal_provenance, name)
                for name in self.traversal_provenance.__dataclass_fields__
            },
            "assumptions": self.assumptions,
            "diagnostics": self.diagnostics,
        }
        if content_digest(evidence_payload) != self.evidence_digest:
            raise ValueError(
                "cache hierarchy evidence digest disagrees with its content"
            )


@dataclass(frozen=True)
class CacheUtilizationFinding:
    evidence_digest: str | None
    access_name: str | None
    l2_hit_rate_threshold: float
    observed_l2_hit_rate: float | None
    l2_request_bytes: float | None
    outcome: Literal["predicted_issue", "not_detected", "insufficient_evidence"]

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "l2_hit_rate_threshold",
            _rate("l2_hit_rate_threshold", self.l2_hit_rate_threshold),
        )
        if self.observed_l2_hit_rate is not None:
            object.__setattr__(
                self,
                "observed_l2_hit_rate",
                _rate("observed_l2_hit_rate", self.observed_l2_hit_rate),
            )
        if self.l2_request_bytes is not None:
            object.__setattr__(
                self,
                "l2_request_bytes",
                _nonnegative("l2_request_bytes", self.l2_request_bytes),
            )
        if self.outcome == "insufficient_evidence":
            if (
                self.observed_l2_hit_rate is not None
                or self.l2_request_bytes is not None
            ):
                raise ValueError("insufficient cache finding cannot invent a hit rate")
        elif (
            self.observed_l2_hit_rate is None
            or self.l2_request_bytes is None
            or self.evidence_digest is None
        ):
            raise ValueError("cache finding requires its numeric evidence")
        elif len(self.evidence_digest) != 64:
            raise ValueError("cache finding evidence digest must be SHA-256")
        elif self.outcome != (
            "predicted_issue"
            if self.l2_request_bytes > 0
            and self.observed_l2_hit_rate < self.l2_hit_rate_threshold
            else "not_detected"
        ):
            raise ValueError("cache finding outcome disagrees with its threshold")


@dataclass(frozen=True)
class CacheProjectionBlockerReport:
    region_id: str
    code: str
    message: str
    uncovered_access_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.region_id or not self.code or not self.message:
            raise ValueError("cache projection blocker requires stable identity")
        object.__setattr__(
            self, "uncovered_access_ids", tuple(self.uncovered_access_ids)
        )
        if len(self.uncovered_access_ids) != len(set(self.uncovered_access_ids)):
            raise ValueError("cache projection blocker repeats an access")


@dataclass(frozen=True)
class SharedMemoryPhaseReport:
    tilesight_phase_id: str
    semantic_operation_ids: tuple[str, ...]
    read_bytes_per_occurrence: float
    write_bytes_per_occurrence: float
    service_time_s_min: float
    service_time_s_max: float
    limits_phase_latency: bool
    evidence_digest: str
    bank_conflict_policy: Literal["ideal_conflict_free"] = "ideal_conflict_free"

    def __post_init__(self) -> None:
        if not self.tilesight_phase_id or len(self.evidence_digest) != 64:
            raise ValueError("shared-memory phase report requires stable evidence")
        object.__setattr__(
            self, "semantic_operation_ids", tuple(self.semantic_operation_ids)
        )
        if not self.semantic_operation_ids or len(self.semantic_operation_ids) != len(
            set(self.semantic_operation_ids)
        ):
            raise ValueError(
                "shared-memory phase report requires unique semantic operations"
            )
        for name in (
            "read_bytes_per_occurrence",
            "write_bytes_per_occurrence",
            "service_time_s_min",
            "service_time_s_max",
        ):
            object.__setattr__(self, name, _nonnegative(name, getattr(self, name)))
        if self.service_time_s_min > self.service_time_s_max:
            raise ValueError("shared-memory service range is reversed")
        if (
            self.read_bytes_per_occurrence + self.write_bytes_per_occurrence > 0
            and self.service_time_s_min == 0.0
        ):
            raise ValueError("positive shared-memory traffic requires measured service")
        if type(self.limits_phase_latency) is not bool:
            raise TypeError("shared-memory limiting flag must be boolean")


@dataclass(frozen=True)
class RequestMemoryAnalysis:
    request_id: str
    status: Literal[
        "cache_complete", "cache_approximate", "cache_fallback", "cache_failed"
    ]
    used_for_latency: bool
    hierarchy: tuple[CacheHierarchyReport, ...]
    phase_bindings: tuple[tuple[str, str], ...]
    cache_findings: tuple[CacheUtilizationFinding, ...]
    shared_memory_phases: tuple[SharedMemoryPhaseReport, ...]
    semantic_shared_bytes_per_cta: int | None
    compiled_static_smem_bytes_per_cta: int | None
    compiled_dynamic_smem_bytes_per_cta: int | None
    capacity_bytes_per_sm: int | None
    smem_allocation_basis: Literal["compiled", "semantic_declared", "none", "unknown"]
    smem_only_resident_ctas_per_sm_limit: int | None
    reason_code: str | None = None
    reason: str | None = None
    assumptions: tuple[str, ...] = ()
    blockers: tuple[CacheProjectionBlockerReport, ...] = ()

    def __post_init__(self) -> None:
        if not self.request_id:
            raise ValueError("memory analysis request ID must be non-empty")
        if self.status not in {
            "cache_complete",
            "cache_approximate",
            "cache_fallback",
            "cache_failed",
        }:
            raise ValueError("memory analysis status is invalid")
        usable = self.status in {"cache_complete", "cache_approximate"}
        if usable != self.used_for_latency:
            raise ValueError("memory analysis status disagrees with latency ownership")
        if usable and (
            not self.hierarchy
            or not self.phase_bindings
            or self.reason_code
            or self.reason
        ):
            raise ValueError("usable memory analysis requires evidence, not a reason")
        if not usable and (
            self.hierarchy
            or self.phase_bindings
            or self.shared_memory_phases
            or not self.reason_code
            or not self.reason
        ):
            raise ValueError("cache fallback/failure requires only a stable reason")
        object.__setattr__(self, "hierarchy", tuple(self.hierarchy))
        object.__setattr__(self, "phase_bindings", tuple(self.phase_bindings))
        if len(self.phase_bindings) != len(set(self.phase_bindings)) or any(
            not source or not target for source, target in self.phase_bindings
        ):
            raise ValueError("memory analysis has invalid phase bindings")
        object.__setattr__(self, "cache_findings", tuple(self.cache_findings))
        object.__setattr__(
            self, "shared_memory_phases", tuple(self.shared_memory_phases)
        )
        object.__setattr__(self, "assumptions", tuple(self.assumptions))
        object.__setattr__(self, "blockers", tuple(self.blockers))
        if any(
            type(item) is not CacheProjectionBlockerReport for item in self.blockers
        ):
            raise TypeError("memory analysis contains invalid cache blockers")
        if usable and self.blockers:
            raise ValueError("usable memory analysis cannot carry cache blockers")
        if any(type(item) is not CacheHierarchyReport for item in self.hierarchy):
            raise TypeError("memory analysis contains invalid hierarchy evidence")
        if any(
            type(item) is not CacheUtilizationFinding for item in self.cache_findings
        ):
            raise TypeError("memory analysis contains invalid cache findings")
        if any(
            type(item) is not SharedMemoryPhaseReport
            for item in self.shared_memory_phases
        ):
            raise TypeError("memory analysis contains invalid shared-memory evidence")
        for name in (
            "semantic_shared_bytes_per_cta",
            "compiled_static_smem_bytes_per_cta",
            "compiled_dynamic_smem_bytes_per_cta",
            "capacity_bytes_per_sm",
            "smem_only_resident_ctas_per_sm_limit",
        ):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError(f"{name} must be a non-negative integer or unknown")
        if self.smem_allocation_basis not in {
            "compiled",
            "semantic_declared",
            "none",
            "unknown",
        }:
            raise ValueError("shared-memory allocation basis is invalid")
        compiled_static = self.compiled_static_smem_bytes_per_cta
        compiled_dynamic = self.compiled_dynamic_smem_bytes_per_cta
        compiled_complete = compiled_static is not None and compiled_dynamic is not None
        compiled_allocation = (
            compiled_static + compiled_dynamic if compiled_complete else None
        )
        semantic_allocation = self.semantic_shared_bytes_per_cta
        if self.smem_allocation_basis == "compiled":
            if compiled_allocation is None or compiled_allocation <= 0:
                raise ValueError(
                    "compiled allocation basis requires an exact positive total"
                )
            chosen_allocation = compiled_allocation
        elif self.smem_allocation_basis == "semantic_declared":
            if (
                compiled_complete
                or semantic_allocation is None
                or semantic_allocation <= 0
            ):
                raise ValueError(
                    "semantic allocation basis requires an incomplete compiled total "
                    "and a positive declaration"
                )
            chosen_allocation = semantic_allocation
        elif self.smem_allocation_basis == "none":
            if any(
                value is not None and value > 0
                for value in (
                    semantic_allocation,
                    compiled_static,
                    compiled_dynamic,
                )
            ):
                raise ValueError(
                    "none allocation basis conflicts with positive evidence"
                )
            none_proved = (
                compiled_complete
                and compiled_allocation == 0
                and semantic_allocation in {None, 0}
            ) or (
                semantic_allocation == 0
                and compiled_static is None
                and compiled_dynamic is None
            )
            if not none_proved:
                raise ValueError("none allocation basis lacks an exact zero proof")
            chosen_allocation = None
        else:
            if compiled_allocation is not None and compiled_allocation > 0:
                raise ValueError(
                    "unknown allocation basis ignores an exact compiled total"
                )
            if (
                not compiled_complete
                and semantic_allocation is not None
                and semantic_allocation > 0
            ):
                raise ValueError(
                    "unknown allocation basis ignores a semantic declaration"
                )
            if (
                compiled_complete
                and compiled_allocation == 0
                and semantic_allocation in {None, 0}
            ) or (
                semantic_allocation == 0
                and compiled_static is None
                and compiled_dynamic is None
            ):
                raise ValueError("unknown allocation basis ignores an exact zero proof")
            chosen_allocation = None
        expected_limit = (
            None
            if chosen_allocation is None or self.capacity_bytes_per_sm is None
            else self.capacity_bytes_per_sm // chosen_allocation
        )
        if self.smem_only_resident_ctas_per_sm_limit != expected_limit:
            raise ValueError(
                "shared-memory occupancy limit disagrees with its allocation basis"
            )
        resolved_phase_ids = {
            access.resolved_phase_id
            for hierarchy in self.hierarchy
            for access in hierarchy.accesses
        }
        binding_sources = tuple(source for source, _target in self.phase_bindings)
        if usable and (
            len(binding_sources) != len(set(binding_sources))
            or set(binding_sources) != resolved_phase_ids
        ):
            raise ValueError("cache hierarchy and phase bindings are not closed")
        binding_targets = {target for _source, target in self.phase_bindings}
        shared_phase_ids = tuple(
            item.tilesight_phase_id for item in self.shared_memory_phases
        )
        if len(shared_phase_ids) != len(set(shared_phase_ids)):
            raise ValueError("memory analysis repeats shared-memory phase evidence")
        if any(
            item.tilesight_phase_id not in binding_targets
            for item in self.shared_memory_phases
        ):
            raise ValueError("shared-memory phase has no cache phase binding")
        hierarchy_statuses = {item.status for item in self.hierarchy}
        if len({item.evidence_digest for item in self.hierarchy}) != len(
            self.hierarchy
        ):
            raise ValueError("memory analysis repeats hierarchy evidence")
        if self.status == "cache_complete" and hierarchy_statuses != {"complete"}:
            raise ValueError("complete cache analysis contains approximate evidence")
        if (
            self.status == "cache_approximate"
            and "approximate" not in hierarchy_statuses
        ):
            raise ValueError("approximate cache analysis has no approximate evidence")
        if not usable:
            if (
                len(self.cache_findings) != 1
                or self.cache_findings[0].outcome != "insufficient_evidence"
                or any(
                    value is not None
                    for value in (
                        self.semantic_shared_bytes_per_cta,
                        self.compiled_static_smem_bytes_per_cta,
                        self.compiled_dynamic_smem_bytes_per_cta,
                        self.capacity_bytes_per_sm,
                        self.smem_only_resident_ctas_per_sm_limit,
                    )
                )
                or self.smem_allocation_basis != "unknown"
                or self.assumptions
            ):
                raise ValueError("cache fallback/failure contains numeric evidence")
        elif (
            not self.cache_findings
            or len({item.l2_hit_rate_threshold for item in self.cache_findings}) > 1
        ):
            raise ValueError(
                "cache findings are missing or use inconsistent thresholds"
            )
        if usable:
            hierarchy_by_digest = {
                item.evidence_digest: item for item in self.hierarchy
            }
            expected_finding_keys = {
                (item.evidence_digest, access_name)
                for item in self.hierarchy
                for access_name in (
                    None,
                    *(access.access_name for access in item.accesses),
                )
            }
            observed_finding_keys = {
                (item.evidence_digest, item.access_name) for item in self.cache_findings
            }
            if observed_finding_keys != expected_finding_keys or len(
                observed_finding_keys
            ) != len(self.cache_findings):
                raise ValueError(
                    "cache findings do not exactly cover hierarchy evidence"
                )
            for finding in self.cache_findings:
                assert finding.evidence_digest is not None
                hierarchy = hierarchy_by_digest[finding.evidence_digest]
                if finding.access_name is None:
                    expected_rate = hierarchy.aggregate_l2_hit_rate_of_l1_5_misses
                    expected_bytes = hierarchy.traffic.l2_request_bytes
                else:
                    access = next(
                        item
                        for item in hierarchy.accesses
                        if item.access_name == finding.access_name
                    )
                    expected_rate = access.l2_hit_rate_of_l1_5_misses
                    expected_bytes = access.traffic.l2_request_bytes
                if (
                    finding.observed_l2_hit_rate != expected_rate
                    or finding.l2_request_bytes != expected_bytes
                ):
                    raise ValueError("cache finding differs from hierarchy evidence")


@dataclass(frozen=True)
class WorkCalibrationSelection:
    requested: str | None
    profile_id: str | None
    profile_digest: str | None
    target_arch: str | None = None
    gpu_name: str | None = None
    sm_clock_mhz: int | None = None
    clock_lock_state: str | None = None
    model_count: int = 0
    source_count: int = 0

    def __post_init__(self) -> None:
        for name in ("model_count", "source_count"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")


@dataclass(frozen=True)
class EvidenceReference:
    kind: str
    evidence_id: str
    digest: str
    locality: Literal["local", "external"]

    def __post_init__(self) -> None:
        _identifier("evidence kind", self.kind)
        _identifier("evidence ID", self.evidence_id)
        _digest("evidence digest", self.digest)
        if self.locality not in {"local", "external"}:
            raise ValueError("evidence locality must be local or external")


@dataclass(frozen=True)
class EvidenceRecord:
    kind: str
    evidence_id: str
    digest: str
    locality: Literal["local", "external"]

    def __post_init__(self) -> None:
        EvidenceReference(self.kind, self.evidence_id, self.digest, self.locality)


@dataclass(frozen=True)
class PhaseResourceServiceReport:
    resource: str
    service_time_s: float
    offset_s: float = 0.0
    source: Literal["modeled"] = "modeled"

    def __post_init__(self) -> None:
        _identifier("resource", self.resource)
        object.__setattr__(
            self, "service_time_s", _nonnegative("service_time_s", self.service_time_s)
        )
        if self.service_time_s == 0.0:
            raise ValueError("resource service time must be positive")
        object.__setattr__(self, "offset_s", _nonnegative("offset_s", self.offset_s))
        if self.source != "modeled":
            raise ValueError("model report resource source must be modeled")


@dataclass(frozen=True)
class ModelCostContextReport:
    context_digest: str
    wave_kind: str
    physical_sm_count: int
    logical_slot_count: int
    active_physical_sms: int
    active_logical_slots: int
    resident_work_units_per_slot: int
    work_units: int
    topology: tuple[tuple[str, Any], ...]
    estimate_scope: str

    @classmethod
    def create(
        cls,
        *,
        wave_kind: str,
        physical_sm_count: int,
        logical_slot_count: int,
        active_physical_sms: int,
        active_logical_slots: int,
        resident_work_units_per_slot: int,
        work_units: int,
        topology: tuple[tuple[str, Any], ...],
        estimate_scope: str,
    ) -> ModelCostContextReport:
        payload = {
            "wave_kind": wave_kind,
            "physical_sm_count": physical_sm_count,
            "logical_slot_count": logical_slot_count,
            "active_physical_sms": active_physical_sms,
            "active_logical_slots": active_logical_slots,
            "resident_work_units_per_slot": resident_work_units_per_slot,
            "work_units": work_units,
            "topology": tuple(topology),
            "estimate_scope": estimate_scope,
        }
        return cls(context_digest=content_digest(payload), **payload)

    def __post_init__(self) -> None:
        _digest("context digest", self.context_digest)
        _identifier("wave kind", self.wave_kind)
        _identifier("estimate scope", self.estimate_scope)
        for name in (
            "physical_sm_count",
            "logical_slot_count",
            "active_physical_sms",
            "active_logical_slots",
            "resident_work_units_per_slot",
            "work_units",
        ):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.active_physical_sms > self.physical_sm_count:
            raise ValueError("active physical SMs exceed physical SMs")
        if self.active_logical_slots > self.logical_slot_count:
            raise ValueError("active logical slots exceed logical slots")
        topology = tuple((str(name), value) for name, value in self.topology)
        names = tuple(name for name, _value in topology)
        if any(not name for name in names) or len(names) != len(set(names)):
            raise ValueError("cost context topology fields must be unique")
        object.__setattr__(self, "topology", topology)
        payload = {
            "wave_kind": self.wave_kind,
            "physical_sm_count": self.physical_sm_count,
            "logical_slot_count": self.logical_slot_count,
            "active_physical_sms": self.active_physical_sms,
            "active_logical_slots": self.active_logical_slots,
            "resident_work_units_per_slot": self.resident_work_units_per_slot,
            "work_units": self.work_units,
            "topology": topology,
            "estimate_scope": self.estimate_scope,
        }
        if content_digest(payload) != self.context_digest:
            raise ValueError("cost context digest differs from its canonical payload")


@dataclass(frozen=True)
class PhaseTimingReport:
    phase_id: str
    context_digest: str
    modeled_latency_s: float
    resources: tuple[PhaseResourceServiceReport, ...]
    calibration_refs: tuple[EvidenceReference, ...] = ()
    memory_evidence_refs: tuple[EvidenceReference, ...] = ()

    def __post_init__(self) -> None:
        _identifier("timing phase ID", self.phase_id)
        _digest("timing context digest", self.context_digest)
        object.__setattr__(
            self,
            "modeled_latency_s",
            _nonnegative("modeled_latency_s", self.modeled_latency_s),
        )
        object.__setattr__(self, "resources", tuple(self.resources))
        if not self.resources or any(
            type(item) is not PhaseResourceServiceReport for item in self.resources
        ):
            raise ValueError("phase timing requires resource service reports")
        if (
            max(item.offset_s + item.service_time_s for item in self.resources)
            > self.modeled_latency_s + 1.0e-18
        ):
            raise ValueError("resource interval exceeds modeled phase latency")
        for name in ("calibration_refs", "memory_evidence_refs"):
            values = tuple(getattr(self, name))
            if any(type(item) is not EvidenceReference for item in values):
                raise TypeError(f"{name} must contain EvidenceReference")
            keys = tuple((item.kind, item.evidence_id) for item in values)
            if len(keys) != len(set(keys)):
                raise ValueError(f"{name} contains duplicate references")
            object.__setattr__(self, name, values)


@dataclass(frozen=True)
class PhasePerformanceReport:
    phase_id: str
    region_id: str
    actor_id: str | None
    placement: Literal["pre_loop", "inner", "post_loop", "finite", "unknown"]
    semantic_operation_ids: tuple[str, ...]
    semantic_operation_kinds: tuple[str, ...]
    work_kinds: tuple[str, ...]
    timings: tuple[PhaseTimingReport, ...]
    cost_status: Literal["complete", "partial", "failed"]
    assumptions: tuple[str, ...] = ()
    diagnostics: tuple[Diagnostic, ...] = ()

    def __post_init__(self) -> None:
        _identifier("phase ID", self.phase_id)
        _identifier("phase region ID", self.region_id)
        if self.actor_id is not None:
            _identifier("phase actor ID", self.actor_id)
        if self.placement not in {
            "pre_loop",
            "inner",
            "post_loop",
            "finite",
            "unknown",
        }:
            raise ValueError("phase placement is invalid")
        for name in (
            "semantic_operation_ids",
            "semantic_operation_kinds",
            "work_kinds",
            "assumptions",
        ):
            values = tuple(getattr(self, name))
            _unique(name, values)
            object.__setattr__(self, name, values)
        timings = tuple(self.timings)
        if any(type(item) is not PhaseTimingReport for item in timings):
            raise TypeError("phase timings must contain PhaseTimingReport")
        if any(item.phase_id != self.phase_id for item in timings):
            raise ValueError("phase timing identity differs from its phase")
        context_ids = tuple(item.context_digest for item in timings)
        if len(context_ids) != len(set(context_ids)):
            raise ValueError("phase repeats a timing context")
        object.__setattr__(self, "timings", timings)
        if self.cost_status not in {"complete", "partial", "failed"}:
            raise ValueError("phase cost status is invalid")
        if (self.cost_status == "complete") != bool(timings):
            raise ValueError("complete phase cost and timings disagree")
        object.__setattr__(self, "diagnostics", tuple(self.diagnostics))
        if any(type(item) is not Diagnostic for item in self.diagnostics):
            raise TypeError("phase diagnostics must contain Diagnostic")


@dataclass(frozen=True)
class PhaseDependencyReport:
    dependency_id: str
    source_phase_id: str
    source_event: Literal["start", "done"]
    target_phase_id: str
    target_event: Literal["start", "done"]
    kind: str
    iteration_distance: int
    evidence_refs: tuple[EvidenceReference, ...]

    def __post_init__(self) -> None:
        for name in ("dependency_id", "source_phase_id", "target_phase_id", "kind"):
            _identifier(name, getattr(self, name))
        if self.source_event not in {"start", "done"} or self.target_event not in {
            "start",
            "done",
        }:
            raise ValueError("dependency event must be start or done")
        if type(self.iteration_distance) is not int or self.iteration_distance < 0:
            raise ValueError("dependency iteration distance must be non-negative")
        object.__setattr__(self, "evidence_refs", tuple(self.evidence_refs))
        if not self.evidence_refs or any(
            type(item) is not EvidenceReference for item in self.evidence_refs
        ):
            raise ValueError("dependency requires evidence references")


@dataclass(frozen=True)
class PhaseWorkBindingReport:
    phase_id: str
    work_kind: str
    work_schema: str
    work_digest: str
    workload: dict[str, Any]

    def __post_init__(self) -> None:
        _identifier("work phase ID", self.phase_id)
        _identifier("work kind", self.work_kind)
        _identifier("work schema", self.work_schema)
        _digest("work digest", self.work_digest)
        workload = _freeze_json_mapping("phase workload", self.workload)
        expected_fields = {
            "schema_version",
            "kind",
            "flops",
            "bytes",
            "attrs",
            "source_operation_ids",
        }
        if set(workload) != expected_fields:
            raise ValueError("phase workload fields differ from the canonical schema")
        if workload["schema_version"] != self.work_schema:
            raise ValueError("phase workload schema differs from its binding")
        if workload["kind"] != self.work_kind:
            raise ValueError("phase workload kind differs from its binding")
        for name in ("flops", "bytes"):
            value = workload[name]
            if type(value) not in {int, float} or not isfinite(value) or value < 0:
                raise ValueError(f"phase workload {name} must be finite and non-negative")
        if not isinstance(workload["attrs"], Mapping):
            raise TypeError("phase workload attrs must be an object")
        if type(workload["source_operation_ids"]) is not tuple:
            raise TypeError("phase workload source operation IDs must be an array")
        operation_ids = tuple(workload["source_operation_ids"])
        _unique("phase workload source operation IDs", operation_ids, nonempty=True)
        if content_digest(workload) != self.work_digest:
            raise ValueError("work digest differs from its canonical workload")
        object.__setattr__(self, "workload", workload)


@dataclass(frozen=True)
class RegionMembershipReport:
    region_id: str
    kind: str
    phase_ids: tuple[str, ...]
    parent_region_id: str | None = None
    periodic_region_id: str | None = None

    def __post_init__(self) -> None:
        _identifier("region ID", self.region_id)
        _identifier("region kind", self.kind)
        _unique("region phase IDs", tuple(self.phase_ids))
        object.__setattr__(self, "phase_ids", tuple(self.phase_ids))
        if self.parent_region_id is not None:
            _identifier("parent region ID", self.parent_region_id)
        if self.periodic_region_id is not None:
            _identifier("periodic region ID", self.periodic_region_id)


@dataclass(frozen=True)
class CarryReport:
    carry_id: str
    state_id: str
    source_phase_id: str
    target_phase_id: str
    iteration_distance: int
    evidence_refs: tuple[EvidenceReference, ...]

    def __post_init__(self) -> None:
        for name in ("carry_id", "state_id", "source_phase_id", "target_phase_id"):
            _identifier(name, getattr(self, name))
        if type(self.iteration_distance) is not int or self.iteration_distance <= 0:
            raise ValueError("carry iteration distance must be positive")
        object.__setattr__(self, "evidence_refs", tuple(self.evidence_refs))
        if not self.evidence_refs:
            raise ValueError("carry requires evidence")


@dataclass(frozen=True)
class PipelineBufferReport:
    pipeline_id: str
    buffer_fact_id: str
    capacity: int
    acquire_phase_id: str
    release_phase_id: str | None
    evidence_refs: tuple[EvidenceReference, ...]

    def __post_init__(self) -> None:
        _identifier("pipeline ID", self.pipeline_id)
        _identifier("pipeline buffer fact ID", self.buffer_fact_id)
        _identifier("pipeline acquire phase ID", self.acquire_phase_id)
        if self.release_phase_id is not None:
            _identifier("pipeline release phase ID", self.release_phase_id)
        if type(self.capacity) is not int or self.capacity <= 0:
            raise ValueError("pipeline capacity must be positive")
        object.__setattr__(self, "evidence_refs", tuple(self.evidence_refs))
        if not self.evidence_refs:
            raise ValueError("pipeline buffer requires evidence")


@dataclass(frozen=True)
class ResourceOrderReport:
    resource: str
    phase_ids: tuple[str, ...]
    policy: str
    evidence_refs: tuple[EvidenceReference, ...] = ()

    def __post_init__(self) -> None:
        _identifier("resource order resource", self.resource)
        _identifier("resource order policy", self.policy)
        values = tuple(self.phase_ids)
        _unique("resource order phase IDs", values, nonempty=True)
        object.__setattr__(self, "phase_ids", values)
        object.__setattr__(self, "evidence_refs", tuple(self.evidence_refs))


@dataclass(frozen=True)
class OfficialRequestGraphSummary:
    request_id: str
    selected_phase_ids: tuple[str, ...]
    phase_operation_bindings: tuple[tuple[str, tuple[str, ...]], ...]
    operation_kind_bindings: tuple[tuple[str, str], ...]
    phase_work_bindings: tuple[PhaseWorkBindingReport, ...]
    actor_ownership: tuple[tuple[str, str], ...]
    actor_sequences: tuple[tuple[str, tuple[str, ...]], ...]
    region_memberships: tuple[RegionMembershipReport, ...]
    dependencies: tuple[PhaseDependencyReport, ...]
    carries: tuple[CarryReport, ...]
    pipeline_buffers: tuple[PipelineBufferReport, ...]
    resource_orders: tuple[ResourceOrderReport, ...]
    static_structure_digest: str
    producer_request_digest: str
    result_artifact_digest: str | None = None

    def __post_init__(self) -> None:
        _identifier("request graph request ID", self.request_id)
        selected = tuple(self.selected_phase_ids)
        _unique("selected phase IDs", selected, nonempty=True)
        object.__setattr__(self, "selected_phase_ids", selected)
        for name, expected in (
            ("phase_work_bindings", PhaseWorkBindingReport),
            ("region_memberships", RegionMembershipReport),
            ("dependencies", PhaseDependencyReport),
            ("carries", CarryReport),
            ("pipeline_buffers", PipelineBufferReport),
            ("resource_orders", ResourceOrderReport),
        ):
            values = tuple(getattr(self, name))
            if any(type(item) is not expected for item in values):
                raise TypeError(f"{name} contains invalid records")
            object.__setattr__(self, name, values)
        operation_bindings = tuple(
            (phase_id, tuple(operation_ids))
            for phase_id, operation_ids in self.phase_operation_bindings
        )
        operation_phases = tuple(item[0] for item in operation_bindings)
        if set(operation_phases) != set(selected) or len(operation_phases) != len(
            set(operation_phases)
        ):
            raise ValueError("phase operation bindings must cover selected phases")
        for phase_id, operation_ids in operation_bindings:
            _identifier("operation binding phase ID", phase_id)
            _unique("semantic operation IDs", operation_ids)
        object.__setattr__(self, "phase_operation_bindings", operation_bindings)
        kind_bindings = tuple(
            (str(operation_id), str(kind))
            for operation_id, kind in self.operation_kind_bindings
        )
        bound_operation_ids = tuple(item[0] for item in kind_bindings)
        expected_operation_ids = {
            operation_id
            for _phase_id, operation_ids in operation_bindings
            for operation_id in operation_ids
        }
        if (
            set(bound_operation_ids) != expected_operation_ids
            or len(bound_operation_ids) != len(set(bound_operation_ids))
        ):
            raise ValueError("operation kind bindings must cover graph operations")
        for operation_id, kind in kind_bindings:
            _identifier("semantic operation ID", operation_id)
            _identifier("semantic operation kind", kind)
        object.__setattr__(self, "operation_kind_bindings", kind_bindings)
        work_phases = tuple(item.phase_id for item in self.phase_work_bindings)
        if set(work_phases) != set(selected) or len(work_phases) != len(
            set(work_phases)
        ):
            raise ValueError("phase work bindings must cover selected phases")
        ownership = tuple(
            (str(phase), str(actor)) for phase, actor in self.actor_ownership
        )
        if {phase for phase, _actor in ownership} != set(selected):
            raise ValueError("actor ownership must cover selected phases")
        if len(ownership) != len({phase for phase, _actor in ownership}):
            raise ValueError("actor ownership repeats a phase")
        object.__setattr__(self, "actor_ownership", ownership)
        sequences = tuple(
            (str(actor), tuple(phases)) for actor, phases in self.actor_sequences
        )
        if len(sequences) != len({actor for actor, _phases in sequences}):
            raise ValueError("actor sequences repeat an actor")
        sequenced_phases = tuple(
            phase for _actor, phases in sequences for phase in phases
        )
        if set(sequenced_phases) != set(selected) or len(sequenced_phases) != len(
            set(sequenced_phases)
        ):
            raise ValueError("actor sequences must cover selected phases")
        ownership_by_phase = dict(ownership)
        if any(
            ownership_by_phase[phase] != actor
            for actor, phases in sequences
            for phase in phases
        ):
            raise ValueError("actor sequence differs from phase ownership")
        object.__setattr__(self, "actor_sequences", sequences)
        known = set(selected)
        region_ids = tuple(item.region_id for item in self.region_memberships)
        if len(region_ids) != len(set(region_ids)):
            raise ValueError("region memberships repeat a region")
        if any(set(item.phase_ids) - known for item in self.region_memberships):
            raise ValueError("region membership references an unselected phase")
        if {phase for item in self.region_memberships for phase in item.phase_ids} != known:
            raise ValueError("region memberships must cover selected phases")
        for dependency in self.dependencies:
            if {dependency.source_phase_id, dependency.target_phase_id} - known:
                raise ValueError("dependency references an unselected phase")
        for carry in self.carries:
            if {carry.source_phase_id, carry.target_phase_id} - known:
                raise ValueError("carry references an unselected phase")
        for pipeline in self.pipeline_buffers:
            endpoints = {pipeline.acquire_phase_id}
            if pipeline.release_phase_id is not None:
                endpoints.add(pipeline.release_phase_id)
            if endpoints - known:
                raise ValueError("pipeline buffer references an unselected phase")
        for order in self.resource_orders:
            if set(order.phase_ids) - known:
                raise ValueError("resource order references an unselected phase")
        _digest("static structure digest", self.static_structure_digest)
        _digest("producer request digest", self.producer_request_digest)
        if self.result_artifact_digest is not None:
            _digest("result artifact digest", self.result_artifact_digest)


@dataclass(frozen=True)
class PeriodicRegionReport:
    region_id: str
    selected_ii_s: float
    best_ii_s: float
    worst_ii_s: float
    resource_ii_s: float
    recurrence_ii_s: float
    credit_ii_s: float
    search_complete: bool
    endpoint_scope: Literal["model_exhaustive", "searched"]
    orderings_explored: int | None
    phase_starts: tuple[tuple[str, float], ...]
    resource_orders: tuple[tuple[str, tuple[str, ...]], ...]
    evidence_refs: tuple[EvidenceReference, ...]

    def __post_init__(self) -> None:
        PeriodicEstimate(
            self.region_id,
            self.selected_ii_s,
            self.best_ii_s,
            self.worst_ii_s,
            self.resource_ii_s,
            self.recurrence_ii_s,
            self.credit_ii_s,
            self.search_complete,
            self.endpoint_scope,
            self.phase_starts,
            self.resource_orders,
            self.orderings_explored,
        )
        object.__setattr__(self, "evidence_refs", tuple(self.evidence_refs))
        if not self.evidence_refs or any(
            type(item) is not EvidenceReference for item in self.evidence_refs
        ):
            raise ValueError("periodic region requires TileSight result evidence")
        if any(
            item.kind != "tilesight.periodic_result" or item.locality != "local"
            for item in self.evidence_refs
        ):
            raise ValueError("periodic region evidence must be a local TileSight result")


@dataclass(frozen=True)
class WholeKernelModelReport:
    kernel_body_s: float
    launch_s: float
    host_dispatch_s: float
    total_s: float
    per_work_unit_s: float
    resident_group_s: float
    sm_count: int
    work_units: int
    physical_programs: int
    active_work_units: int
    active_physical_ctas: int
    resident_ctas_per_sm: int
    effective_resident_ctas_per_sm: int
    wave_capacity: int
    waves: int
    full_waves: int
    tail_work_units: int
    tail_factor: float
    tail_wave_s: float
    evidence_refs: tuple[EvidenceReference, ...] = ()

    def __post_init__(self) -> None:
        for name in (
            "kernel_body_s",
            "launch_s",
            "host_dispatch_s",
            "total_s",
            "per_work_unit_s",
            "resident_group_s",
            "tail_factor",
            "tail_wave_s",
        ):
            object.__setattr__(self, name, _nonnegative(name, getattr(self, name)))
        expected = self.kernel_body_s + self.launch_s + self.host_dispatch_s
        if abs(expected - self.total_s) > 1.0e-15 + 1.0e-10 * max(
            expected, self.total_s
        ):
            raise ValueError("whole-kernel total differs from body + launch + dispatch")
        for name in (
            "sm_count",
            "work_units",
            "physical_programs",
            "active_work_units",
            "active_physical_ctas",
            "resident_ctas_per_sm",
            "effective_resident_ctas_per_sm",
            "wave_capacity",
            "waves",
        ):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("full_waves", "tail_work_units"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if self.effective_resident_ctas_per_sm > self.resident_ctas_per_sm:
            raise ValueError("effective residency exceeds physical residency")
        if self.tail_work_units >= self.wave_capacity:
            raise ValueError("tail work must be smaller than wave capacity")
        if abs(self.tail_factor - self.tail_work_units / self.wave_capacity) > 1.0e-12:
            raise ValueError("tail factor differs from tail work / wave capacity")
        if self.waves != self.full_waves + (1 if self.tail_work_units else 0):
            raise ValueError("wave count differs from full waves and tail")
        object.__setattr__(self, "evidence_refs", tuple(self.evidence_refs))


@dataclass(frozen=True)
class PolicyThreshold:
    name: str
    value: float
    unit: Literal["s", "bytes", "ratio", "count"]

    def __post_init__(self) -> None:
        _identifier("threshold name", self.name)
        object.__setattr__(self, "value", _nonnegative("threshold value", self.value))
        if self.unit not in {"s", "bytes", "ratio", "count"}:
            raise ValueError("threshold unit is invalid")


@dataclass(frozen=True)
class DiagnosisPolicySnapshot:
    policy_id: str
    policy_version: str
    thresholds: tuple[PolicyThreshold, ...]
    resource_taxonomy_version: str
    digest: str

    @classmethod
    def create(
        cls,
        *,
        policy_id: str,
        policy_version: str,
        thresholds: tuple[PolicyThreshold, ...],
        resource_taxonomy_version: str,
    ) -> DiagnosisPolicySnapshot:
        payload = {
            "policy_id": policy_id,
            "policy_version": policy_version,
            "thresholds": tuple(
                {"name": item.name, "value": item.value, "unit": item.unit}
                for item in thresholds
            ),
            "resource_taxonomy_version": resource_taxonomy_version,
        }
        return cls(
            policy_id,
            policy_version,
            tuple(thresholds),
            resource_taxonomy_version,
            content_digest(payload),
        )

    def __post_init__(self) -> None:
        _identifier("policy ID", self.policy_id)
        _identifier("policy version", self.policy_version)
        _identifier("resource taxonomy version", self.resource_taxonomy_version)
        _digest("policy digest", self.digest)
        object.__setattr__(self, "thresholds", tuple(self.thresholds))
        names = tuple(item.name for item in self.thresholds)
        if any(type(item) is not PolicyThreshold for item in self.thresholds) or len(
            names
        ) != len(set(names)):
            raise ValueError("policy thresholds must be unique PolicyThreshold records")
        payload = {
            "policy_id": self.policy_id,
            "policy_version": self.policy_version,
            "thresholds": tuple(
                {"name": item.name, "value": item.value, "unit": item.unit}
                for item in self.thresholds
            ),
            "resource_taxonomy_version": self.resource_taxonomy_version,
        }
        if content_digest(payload) != self.digest:
            raise ValueError("policy digest differs from its canonical payload")


@dataclass(frozen=True)
class NamedMetric:
    name: str
    value: float
    unit: Literal["s", "bytes", "ratio", "count"]
    source: Literal["modeled"] = "modeled"

    def __post_init__(self) -> None:
        _identifier("metric name", self.name)
        object.__setattr__(self, "value", _nonnegative("metric value", self.value))
        if self.unit not in {"s", "bytes", "ratio", "count"}:
            raise ValueError("metric unit is invalid")
        if self.source != "modeled":
            raise ValueError("model report metric source must be modeled")


@dataclass(frozen=True)
class PerformanceDiagnosis:
    diagnosis_id: str
    request_id: str
    kind: Literal[
        "pipeline_bottleneck",
        "transfer_anomaly",
        "cache_utilization",
        "compute_io_overlap",
        "load_imbalance",
        "model_deviation",
    ]
    status: Literal["detected", "not_detected", "inconclusive", "not_evaluated"]
    severity: Literal["info", "warning", "critical"]
    scope_kind: Literal["phase", "periodic_region", "cta", "sm_wave", "kernel"]
    scope_id: str
    summary: str
    modeled_values: tuple[NamedMetric, ...] = ()
    observed_values: tuple[NamedMetric, ...] = ()
    derived_values: tuple[NamedMetric, ...] = ()
    evidence_refs: tuple[EvidenceReference, ...] = ()
    assumptions: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in ("diagnosis_id", "request_id", "scope_id", "summary"):
            _identifier(name, getattr(self, name))
        if self.kind not in {
            "pipeline_bottleneck",
            "transfer_anomaly",
            "cache_utilization",
            "compute_io_overlap",
            "load_imbalance",
            "model_deviation",
        }:
            raise ValueError("diagnosis kind is invalid")
        if self.status not in {
            "detected",
            "not_detected",
            "inconclusive",
            "not_evaluated",
        }:
            raise ValueError("diagnosis status is invalid")
        if self.severity not in {"info", "warning", "critical"}:
            raise ValueError("diagnosis severity is invalid")
        if self.scope_kind not in {
            "phase",
            "periodic_region",
            "cta",
            "sm_wave",
            "kernel",
        }:
            raise ValueError("diagnosis scope is invalid")
        for name in ("modeled_values", "observed_values", "derived_values"):
            values = tuple(getattr(self, name))
            if any(type(item) is not NamedMetric for item in values):
                raise TypeError(f"{name} must contain NamedMetric")
            metric_names = tuple(item.name for item in values)
            if len(metric_names) != len(set(metric_names)):
                raise ValueError(f"{name} repeats a metric")
            object.__setattr__(self, name, values)
        if self.observed_values:
            raise ValueError("model-mode diagnosis cannot contain observed values")
        object.__setattr__(self, "evidence_refs", tuple(self.evidence_refs))
        if any(type(item) is not EvidenceReference for item in self.evidence_refs):
            raise TypeError("diagnosis evidence must contain EvidenceReference")
        for name in ("assumptions", "limitations"):
            values = tuple(getattr(self, name))
            _unique(name, values)
            object.__setattr__(self, name, values)


@dataclass(frozen=True)
class TileOperationAccessReport:
    """One semantic memory access owned by a reported tile operation."""

    access_id: str
    buffer_id: str
    access_kind: str
    requested_transport: str | None
    region_shape: tuple[int | str, ...]
    predicate_expr_id: str | None = None

    def __post_init__(self) -> None:
        for name in ("access_id", "buffer_id", "access_kind"):
            _identifier(name, getattr(self, name))
        if self.requested_transport is not None:
            _identifier("requested transport", self.requested_transport)
        if self.predicate_expr_id is not None:
            _identifier("access predicate expression ID", self.predicate_expr_id)
        shape = tuple(self.region_shape)
        if any(
            type(item) not in {int, str}
            or (type(item) is int and item < 0)
            or (type(item) is str and not item)
            for item in shape
        ):
            raise ValueError("operation access shape contains an invalid extent")
        object.__setattr__(self, "region_shape", shape)


@dataclass(frozen=True)
class TileOperationBufferReport:
    """Buffer metadata relevant to one reported tile operation."""

    buffer_id: str
    stable_id: str
    name: str
    shape: tuple[int | str, ...]
    dtype: str
    scope: str
    role: str
    access_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        for name in ("buffer_id", "stable_id", "name", "dtype", "scope", "role"):
            _identifier(name, getattr(self, name))
        shape = tuple(self.shape)
        if any(
            type(item) not in {int, str}
            or (type(item) is int and item < 0)
            or (type(item) is str and not item)
            for item in shape
        ):
            raise ValueError("operation buffer shape contains an invalid extent")
        object.__setattr__(self, "shape", shape)
        accesses = tuple(self.access_ids)
        _unique("operation buffer access IDs", accesses, nonempty=True)
        object.__setattr__(self, "access_ids", accesses)


@dataclass(frozen=True)
class TileOperationReport:
    """Auditable tile metadata and its exact phase bindings.

    Timing remains attached to phases.  ``cost_attribution`` states whether a
    bound phase timing belongs to this operation alone or to a composite/set.
    """

    operation_id: str
    stable_id: str
    kind: str
    region_id: str
    domain_id: str | None
    source_kind: str
    source_extractor_id: str
    source_checkpoint: str | None
    source_confidence: str
    source_ref: str | None
    source_extractor_version: str | None
    primitive_identity: str | None
    call_identity: str | None
    side_effect_status: str
    occurrence_ids: tuple[str, ...]
    control_ids: tuple[str, ...]
    accesses: tuple[TileOperationAccessReport, ...]
    buffers: tuple[TileOperationBufferReport, ...]
    logical_shape: tuple[int | str, ...]
    layout_kinds: tuple[str, ...]
    tile_shapes: tuple[tuple[int | str, ...], ...]
    phase_ids: tuple[str, ...]
    phase_relation: Literal[
        "one_to_one", "composite_phase", "split_operation", "composite_split"
    ]
    work_kinds: tuple[str, ...]
    resource_kinds: tuple[str, ...]
    cost_attribution: Literal[
        "exact_phase_binding",
        "composite_phase_only",
        "split_phase_set",
        "composite_split",
    ]

    def __post_init__(self) -> None:
        for name in (
            "operation_id",
            "stable_id",
            "kind",
            "region_id",
            "source_kind",
            "source_extractor_id",
            "source_confidence",
            "side_effect_status",
        ):
            _identifier(name, getattr(self, name))
        for name in (
            "domain_id",
            "source_checkpoint",
            "source_ref",
            "source_extractor_version",
            "primitive_identity",
            "call_identity",
        ):
            value = getattr(self, name)
            if value is not None:
                _identifier(name, value)
        for name in (
            "occurrence_ids",
            "control_ids",
            "layout_kinds",
            "work_kinds",
            "resource_kinds",
        ):
            values = tuple(getattr(self, name))
            _unique(name, values)
            object.__setattr__(self, name, values)
        phases = tuple(self.phase_ids)
        _unique("operation phase IDs", phases, nonempty=True)
        object.__setattr__(self, "phase_ids", phases)
        accesses = tuple(self.accesses)
        buffers = tuple(self.buffers)
        if any(type(item) is not TileOperationAccessReport for item in accesses):
            raise TypeError("operation accesses contain an invalid record")
        if any(type(item) is not TileOperationBufferReport for item in buffers):
            raise TypeError("operation buffers contain an invalid record")
        _unique("operation access IDs", tuple(item.access_id for item in accesses))
        _unique("operation buffer IDs", tuple(item.buffer_id for item in buffers))
        known_accesses = {item.access_id for item in accesses}
        if any(set(item.access_ids) - known_accesses for item in buffers):
            raise ValueError("operation buffer references a foreign access")
        object.__setattr__(self, "accesses", accesses)
        object.__setattr__(self, "buffers", buffers)
        logical_shape = tuple(self.logical_shape)
        tile_shapes = tuple(tuple(item) for item in self.tile_shapes)
        if any(
            type(extent) not in {int, str}
            or (type(extent) is int and extent < 0)
            or (type(extent) is str and not extent)
            for shape in (logical_shape, *tile_shapes)
            for extent in shape
        ):
            raise ValueError("operation domain/layout contains an invalid extent")
        if len(tile_shapes) != len(self.layout_kinds):
            raise ValueError("operation layout kinds and tile shapes differ")
        object.__setattr__(self, "logical_shape", logical_shape)
        object.__setattr__(self, "tile_shapes", tile_shapes)
        relation_to_attribution = {
            "one_to_one": "exact_phase_binding",
            "composite_phase": "composite_phase_only",
            "split_operation": "split_phase_set",
            "composite_split": "composite_split",
        }
        if relation_to_attribution.get(self.phase_relation) != self.cost_attribution:
            raise ValueError("operation phase relation and cost attribution disagree")


@dataclass(frozen=True)
class ModelRequestReport:
    request_id: str
    request_scope: Literal["periodic_dag", "full_native"]
    executable_scope: Literal["none", "periodic", "full_native"]
    numeric_scope: str | None
    status: Literal["complete", "partial", "failed"]
    error_code: str | None
    official_graph: OfficialRequestGraphSummary | None
    cost_contexts: tuple[ModelCostContextReport, ...]
    tile_operations: tuple[TileOperationReport, ...]
    phases: tuple[PhasePerformanceReport, ...]
    periodic_regions: tuple[PeriodicRegionReport, ...]
    whole_kernel: WholeKernelModelReport | None
    memory: RequestMemoryAnalysis
    diagnosis_ids: tuple[str, ...]
    assumptions: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()
    diagnostics: tuple[Diagnostic, ...] = ()

    def __post_init__(self) -> None:
        _identifier("model request ID", self.request_id)
        if self.request_scope not in {"periodic_dag", "full_native"}:
            raise ValueError("model request scope is invalid")
        if self.executable_scope not in {"none", "periodic", "full_native"}:
            raise ValueError("model executable scope is invalid")
        if self.numeric_scope is not None:
            _identifier("numeric scope", self.numeric_scope)
        if self.status not in {"complete", "partial", "failed"}:
            raise ValueError("model request status is invalid")
        if (
            self.official_graph is not None
            and self.official_graph.request_id != self.request_id
        ):
            raise ValueError("official graph request identity differs")
        for name, expected in (
            ("cost_contexts", ModelCostContextReport),
            ("tile_operations", TileOperationReport),
            ("phases", PhasePerformanceReport),
            ("periodic_regions", PeriodicRegionReport),
        ):
            values = tuple(getattr(self, name))
            if any(type(item) is not expected for item in values):
                raise TypeError(f"{name} contains invalid records")
            object.__setattr__(self, name, values)
        phase_ids = tuple(item.phase_id for item in self.phases)
        _unique("request phase IDs", phase_ids)
        context_ids = tuple(item.context_digest for item in self.cost_contexts)
        _unique("request context digests", context_ids)
        for phase in self.phases:
            if {item.context_digest for item in phase.timings} - set(context_ids):
                raise ValueError("phase timing references an unknown context")
        if self.official_graph is not None and set(phase_ids) != set(
            self.official_graph.selected_phase_ids
        ):
            raise ValueError("request phases differ from official graph selection")
        if self.official_graph is None and self.tile_operations:
            raise ValueError("request without an official graph cannot carry tile operations")
        if self.official_graph is not None:
            graph = self.official_graph
            operation_ids = dict(graph.phase_operation_bindings)
            operation_kinds = dict(graph.operation_kind_bindings)
            work_kinds = {
                item.phase_id: (item.work_kind,) for item in graph.phase_work_bindings
            }
            work_sources = {
                item.phase_id: tuple(item.workload["source_operation_ids"])
                for item in graph.phase_work_bindings
            }
            ownership = dict(graph.actor_ownership)
            memberships = {
                item.region_id: set(item.phase_ids) for item in graph.region_memberships
            }
            reported_operations = {
                item.operation_id: item for item in self.tile_operations
            }
            expected_operation_set = set(operation_kinds)
            if len(reported_operations) != len(self.tile_operations):
                raise ValueError("tile operation IDs must be unique")
            if set(reported_operations) != expected_operation_set:
                raise ValueError("tile operations must cover official graph operations")
            phases_by_operation: dict[str, list[str]] = {
                operation_id: [] for operation_id in expected_operation_set
            }
            phase_width = {}
            for phase_id, bound_ids in graph.phase_operation_bindings:
                phase_width[phase_id] = len(bound_ids)
                for operation_id in bound_ids:
                    phases_by_operation[operation_id].append(phase_id)
            work_by_phase = {
                item.phase_id: item.work_kind for item in graph.phase_work_bindings
            }
            resource_by_phase = {
                item.phase_id: tuple(
                    dict.fromkeys(
                        service.resource
                        for timing in item.timings
                        for service in timing.resources
                    )
                )
                for item in self.phases
            }
            for operation_id, operation in reported_operations.items():
                expected_phases = tuple(phases_by_operation[operation_id])
                composite = any(phase_width[phase_id] > 1 for phase_id in expected_phases)
                relation = (
                    "composite_split"
                    if len(expected_phases) > 1 and composite
                    else "split_operation"
                    if len(expected_phases) > 1
                    else "composite_phase"
                    if composite
                    else "one_to_one"
                )
                if operation.kind != operation_kinds[operation_id]:
                    raise ValueError("tile operation kind differs from official graph")
                if operation.phase_ids != expected_phases or operation.phase_relation != relation:
                    raise ValueError("tile operation phase binding differs from official graph")
                expected_work = tuple(
                    dict.fromkeys(work_by_phase[phase_id] for phase_id in expected_phases)
                )
                expected_resources = tuple(
                    dict.fromkeys(
                        resource
                        for phase_id in expected_phases
                        for resource in resource_by_phase[phase_id]
                    )
                )
                if operation.work_kinds != expected_work:
                    raise ValueError("tile operation work kinds differ from official graph")
                if operation.resource_kinds != expected_resources:
                    raise ValueError("tile operation resources differ from phase timings")
            for phase in self.phases:
                if phase.semantic_operation_ids != operation_ids[phase.phase_id]:
                    raise ValueError("phase operations differ from official graph")
                expected_kinds = tuple(
                    dict.fromkeys(
                        operation_kinds[operation_id]
                        for operation_id in operation_ids[phase.phase_id]
                    )
                )
                if phase.semantic_operation_kinds != expected_kinds:
                    raise ValueError("phase operation kinds differ from official graph")
                if work_sources[phase.phase_id] != operation_ids[phase.phase_id]:
                    raise ValueError("phase workload sources differ from official graph")
                if phase.work_kinds != work_kinds[phase.phase_id]:
                    raise ValueError("phase work kinds differ from official graph")
                if phase.actor_id != ownership[phase.phase_id]:
                    raise ValueError("phase actor differs from official graph")
                if (
                    phase.region_id not in memberships
                    or phase.phase_id not in memberships[phase.region_id]
                ):
                    raise ValueError("phase region differs from official graph")
        known_phases = set(phase_ids)
        periodic_ids = tuple(item.region_id for item in self.periodic_regions)
        _unique("request periodic region IDs", periodic_ids)
        if self.request_scope == "periodic_dag" and self.whole_kernel is not None:
            raise ValueError("periodic request cannot carry a whole-kernel result")
        if self.request_scope == "full_native" and self.periodic_regions:
            raise ValueError("full-native request cannot carry periodic results")
        if self.executable_scope == "periodic":
            if (
                self.request_scope != "periodic_dag"
                or not self.periodic_regions
                or self.whole_kernel is not None
                or self.numeric_scope is None
            ):
                raise ValueError("periodic request result is inconsistent")
        elif self.executable_scope == "full_native":
            if (
                self.request_scope != "full_native"
                or self.periodic_regions
                or self.whole_kernel is None
                or self.numeric_scope is None
            ):
                raise ValueError("full-native request result is inconsistent")
        elif self.periodic_regions or self.whole_kernel is not None:
            raise ValueError("non-executable request cannot carry numeric results")
        periodic_memberships = (
            {}
            if self.official_graph is None
            else {
                item.region_id: set(item.phase_ids)
                for item in self.official_graph.region_memberships
                if item.periodic_region_id == item.region_id
            }
        )
        for region in self.periodic_regions:
            scheduled = {phase_id for phase_id, _start in region.phase_starts}
            ordered = {
                phase_id
                for _resource, ordered_phases in region.resource_orders
                for phase_id in ordered_phases
            }
            expected = periodic_memberships.get(region.region_id)
            if expected is None or scheduled != expected:
                raise ValueError("periodic result differs from its graph region")
            if scheduled - known_phases or ordered - scheduled:
                raise ValueError("periodic result references an unknown phase")
            if (
                self.official_graph is None
                or self.official_graph.result_artifact_digest is None
                or len(region.evidence_refs) != 1
            ):
                raise ValueError("periodic result lacks one official TileSight witness")
            reference = region.evidence_refs[0]
            if (
                reference.kind != "tilesight.periodic_result"
                or reference.locality != "local"
                or reference.evidence_id != f"{self.request_id}:{region.region_id}"
                or reference.digest != self.official_graph.result_artifact_digest
            ):
                raise ValueError("periodic evidence differs from official TileSight result")
        if (
            type(self.memory) is not RequestMemoryAnalysis
            or self.memory.request_id != self.request_id
        ):
            raise ValueError("model request memory analysis identity differs")
        values = tuple(self.diagnosis_ids)
        _unique("request diagnosis IDs", values)
        object.__setattr__(self, "diagnosis_ids", values)
        for name in ("assumptions", "limitations"):
            values = tuple(getattr(self, name))
            _unique(name, values)
            object.__setattr__(self, name, values)
        object.__setattr__(self, "diagnostics", tuple(self.diagnostics))
        if any(type(item) is not Diagnostic for item in self.diagnostics):
            raise TypeError("model request diagnostics must contain Diagnostic")


@dataclass(frozen=True)
class ModelPerformanceReport:
    schema_version: str
    mode: Literal["model"]
    status: Literal["complete", "partial"]
    request_reports: tuple[ModelRequestReport, ...]
    diagnoses: tuple[PerformanceDiagnosis, ...]
    diagnosis_policy: DiagnosisPolicySnapshot
    evidence_inventory: tuple[EvidenceRecord, ...]
    semantic_facts_digest: str
    model_evidence_digest: str
    report_digest: str
    diagnostics: tuple[Diagnostic, ...] = ()

    @classmethod
    def create(
        cls,
        *,
        schema_version: str,
        status: Literal["complete", "partial"],
        request_reports: tuple[ModelRequestReport, ...],
        diagnoses: tuple[PerformanceDiagnosis, ...],
        diagnosis_policy: DiagnosisPolicySnapshot,
        evidence_inventory: tuple[EvidenceRecord, ...],
        semantic_facts_digest: str,
        diagnostics: tuple[Diagnostic, ...] = (),
    ) -> ModelPerformanceReport:
        value = object.__new__(cls)
        for name, item in (
            ("schema_version", schema_version),
            ("mode", "model"),
            ("status", status),
            ("request_reports", tuple(request_reports)),
            ("diagnoses", tuple(diagnoses)),
            ("diagnosis_policy", diagnosis_policy),
            ("evidence_inventory", tuple(evidence_inventory)),
            ("semantic_facts_digest", semantic_facts_digest),
            ("model_evidence_digest", "0" * 64),
            ("report_digest", "0" * 64),
            ("diagnostics", tuple(diagnostics)),
        ):
            object.__setattr__(value, name, item)
        object.__setattr__(
            value, "model_evidence_digest", _compute_model_evidence_digest(value)
        )
        object.__setattr__(value, "report_digest", _compute_model_report_digest(value))
        value.__post_init__()
        return value

    def __post_init__(self) -> None:
        if self.schema_version != MODEL_REPORT_SCHEMA_VERSION:
            raise ValueError("unsupported model performance report schema")
        if self.mode != "model":
            raise ValueError("model performance report mode must be model")
        if self.status not in {"complete", "partial"}:
            raise ValueError("model performance report status is invalid")
        object.__setattr__(self, "request_reports", tuple(self.request_reports))
        object.__setattr__(self, "diagnoses", tuple(self.diagnoses))
        object.__setattr__(self, "evidence_inventory", tuple(self.evidence_inventory))
        object.__setattr__(self, "diagnostics", tuple(self.diagnostics))
        if not self.request_reports or any(
            type(item) is not ModelRequestReport for item in self.request_reports
        ):
            raise ValueError("model report requires model request reports")
        if any(type(item) is not PerformanceDiagnosis for item in self.diagnoses):
            raise TypeError("model report diagnoses are invalid")
        if type(self.diagnosis_policy) is not DiagnosisPolicySnapshot:
            raise TypeError("model report diagnosis policy is invalid")
        if any(type(item) is not EvidenceRecord for item in self.evidence_inventory):
            raise TypeError("model report evidence inventory is invalid")
        _digest("semantic facts digest", self.semantic_facts_digest)
        if any(type(item) is not Diagnostic for item in self.diagnostics):
            raise TypeError("model report diagnostics are invalid")
        request_ids = tuple(item.request_id for item in self.request_reports)
        _unique("model report request IDs", request_ids, nonempty=True)
        diagnosis_ids = tuple(item.diagnosis_id for item in self.diagnoses)
        _unique("model report diagnosis IDs", diagnosis_ids)
        diagnoses = {item.diagnosis_id: item for item in self.diagnoses}
        for request in self.request_reports:
            if any(
                diagnosis_id not in diagnoses
                or diagnoses[diagnosis_id].request_id != request.request_id
                for diagnosis_id in request.diagnosis_ids
            ):
                raise ValueError("request references a foreign diagnosis")
        if set(diagnosis_ids) != {
            diagnosis_id
            for request in self.request_reports
            for diagnosis_id in request.diagnosis_ids
        }:
            raise ValueError("model report contains unowned diagnoses")
        inventory_keys = tuple(
            (item.kind, item.evidence_id) for item in self.evidence_inventory
        )
        if len(inventory_keys) != len(set(inventory_keys)):
            raise ValueError("evidence inventory repeats an identity")
        references: list[EvidenceReference] = []
        for request in self.request_reports:
            for phase in request.phases:
                for timing in phase.timings:
                    references.extend(timing.calibration_refs)
                    references.extend(timing.memory_evidence_refs)
            graph = request.official_graph
            if graph is not None:
                for dependency in graph.dependencies:
                    references.extend(dependency.evidence_refs)
                for carry in graph.carries:
                    references.extend(carry.evidence_refs)
                for pipeline in graph.pipeline_buffers:
                    references.extend(pipeline.evidence_refs)
                for order in graph.resource_orders:
                    references.extend(order.evidence_refs)
            for region in request.periodic_regions:
                references.extend(region.evidence_refs)
            if request.whole_kernel is not None:
                references.extend(request.whole_kernel.evidence_refs)
        for diagnosis in self.diagnoses:
            references.extend(diagnosis.evidence_refs)
        inventory = {
            (item.kind, item.evidence_id): (item.digest, item.locality)
            for item in self.evidence_inventory
        }
        referenced: dict[tuple[str, str], tuple[str, str]] = {}
        for item in references:
            key = (item.kind, item.evidence_id)
            value = (item.digest, item.locality)
            if key in referenced and referenced[key] != value:
                raise ValueError("one evidence identity has conflicting references")
            referenced[key] = value
        if referenced != inventory:
            raise ValueError("model report evidence references and inventory differ")
        _digest("model evidence digest", self.model_evidence_digest)
        _digest("model report digest", self.report_digest)
        if _compute_model_evidence_digest(self) != self.model_evidence_digest:
            raise ValueError("model evidence digest differs from its canonical payload")
        if _compute_model_report_digest(self) != self.report_digest:
            raise ValueError("model report digest differs from its canonical payload")


def _contract_payload(value: Any, *, omit: frozenset[str] = frozenset()) -> Any:
    if isinstance(value, Mapping):
        return {
            str(key): _contract_payload(child, omit=omit)
            for key, child in sorted(value.items())
        }
    if is_dataclass(value):
        return {
            item.name: _contract_payload(getattr(value, item.name), omit=omit)
            for item in fields(value)
            if item.name not in omit
        }
    if type(value) in {tuple, list}:
        return [_contract_payload(item, omit=omit) for item in value]
    if value is None or type(value) in {str, int, float, bool}:
        return value
    raise TypeError(f"unsupported report digest value {type(value).__name__}")


def _model_evidence_request_payload(request: ModelRequestReport) -> dict[str, Any]:
    payload = _contract_payload(request)
    del payload["diagnosis_ids"]
    memory = payload.get("memory")
    if isinstance(memory, dict):
        memory.pop("cache_findings", None)
    return payload


def _compute_model_evidence_digest(report: ModelPerformanceReport) -> str:
    return content_digest(
        {
            "schema_version": report.schema_version,
            "mode": report.mode,
            "request_reports": tuple(
                _model_evidence_request_payload(item) for item in report.request_reports
            ),
            "evidence_inventory": _contract_payload(report.evidence_inventory),
            "semantic_facts_digest": report.semantic_facts_digest,
        }
    )


def _compute_model_report_digest(report: ModelPerformanceReport) -> str:
    return content_digest(_contract_payload(report, omit=frozenset({"report_digest"})))


@dataclass(frozen=True)
class PeriodicEstimate:
    region_id: str
    selected_ii_s: float
    best_ii_s: float
    worst_ii_s: float
    resource_ii_s: float
    recurrence_ii_s: float
    credit_ii_s: float
    search_complete: bool
    endpoint_scope: Literal["model_exhaustive", "searched"]
    phase_starts: tuple[tuple[str, float], ...]
    resource_orders: tuple[tuple[str, tuple[str, ...]], ...]
    orderings_explored: int | None = None

    def __post_init__(self) -> None:
        if type(self.region_id) is not str or not self.region_id:
            raise ValueError("periodic region ID must be non-empty")
        for name in (
            "selected_ii_s",
            "best_ii_s",
            "worst_ii_s",
            "resource_ii_s",
            "recurrence_ii_s",
            "credit_ii_s",
        ):
            value = float(getattr(self, name))
            if not isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")
            object.__setattr__(self, name, value)
        if not self.best_ii_s <= self.selected_ii_s <= self.worst_ii_s:
            raise ValueError("selected II must lie inside the reported envelope")
        if self.orderings_explored is not None and (
            type(self.orderings_explored) is not int or self.orderings_explored < 0
        ):
            raise ValueError("orderings_explored must be non-negative or unknown")


@dataclass(frozen=True)
class NativeEstimate:
    kernel_body_s: float
    total_s: float
    per_work_unit_s: float
    resident_ctas_per_sm: int
    effective_resident_ctas_per_sm: int
    waves: int

    def __post_init__(self) -> None:
        for name in ("kernel_body_s", "total_s", "per_work_unit_s"):
            value = float(getattr(self, name))
            if not isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")
            object.__setattr__(self, name, value)
        if self.total_s < self.kernel_body_s:
            raise ValueError("total time cannot be smaller than kernel-body time")
        for name in (
            "resident_ctas_per_sm",
            "effective_resident_ctas_per_sm",
            "waves",
        ):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive integer")


@dataclass(frozen=True)
class NumericRequestResult:
    request_id: str
    request_scope: Literal["periodic_dag", "full_native"]
    numeric_scope: str | None
    overall_status: str
    executable_scope: Literal["none", "periodic", "full_native"]
    error_code: str | None
    periodic: tuple[PeriodicEstimate, ...] = ()
    native: NativeEstimate | None = None
    phase_cost_count: int = 0
    context_count: int = 0
    profile_ids: tuple[str, ...] = ()
    diagnostics: tuple[Diagnostic, ...] = ()
    memory_analysis: RequestMemoryAnalysis | None = None

    def __post_init__(self) -> None:
        if not self.request_id:
            raise ValueError("numeric request ID must be non-empty")
        for name in ("phase_cost_count", "context_count"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        object.__setattr__(self, "periodic", tuple(self.periodic))
        object.__setattr__(self, "profile_ids", tuple(self.profile_ids))
        object.__setattr__(self, "diagnostics", tuple(self.diagnostics))
        if self.memory_analysis is None:
            raise ValueError("numeric request result requires memory-analysis status")
        if self.memory_analysis.request_id != self.request_id:
            raise ValueError("numeric and memory request IDs differ")
        if self.executable_scope == "periodic":
            if (
                not self.periodic
                or self.native is not None
                or self.numeric_scope is None
            ):
                raise ValueError("periodic result has inconsistent numeric payload")
        elif self.executable_scope == "full_native":
            if self.periodic or self.native is None or self.numeric_scope is None:
                raise ValueError("full-native result has inconsistent numeric payload")
        elif self.periodic or self.native is not None or self.numeric_scope is not None:
            raise ValueError("non-executable result cannot carry numeric payload")


@dataclass(frozen=True)
class AdapterProfileReport:
    census: CensusReport | None
    semantic_plan: dict[str, Any] | None
    semantic_analysis: dict[str, Any] | None
    readiness: dict[str, Any] | None
    numeric_results: tuple[NumericRequestResult, ...] = ()
    model_performance: ModelPerformanceReport | None = None
    schema_version: str = REPORT_SCHEMA_VERSION
    stages: tuple[StageResult, ...] = ()
    entry: EntryArtifact | None = None
    compilation: CompilationArtifact | None = None
    device: DeviceInfo | None = None
    calibration: WorkCalibrationSelection | None = None
    analysis_provenance: AnalysisProvenance | None = None
    overall_status: Literal["complete", "partial", "failed"] = field(init=False)

    def __post_init__(self) -> None:
        if self.schema_version != REPORT_SCHEMA_VERSION:
            raise ValueError("unsupported public report schema")
        object.__setattr__(self, "stages", tuple(self.stages))
        object.__setattr__(self, "numeric_results", tuple(self.numeric_results))
        if (
            self.model_performance is not None
            and type(self.model_performance) is not ModelPerformanceReport
        ):
            raise TypeError("model_performance must be ModelPerformanceReport or None")
        for name in ("semantic_plan", "semantic_analysis", "readiness"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(
                    self, name, _freeze_json_mapping(f"report {name}", value)
                )
        by_stage = {item.stage: item for item in self.stages}
        if len(by_stage) != len(self.stages):
            raise ValueError("stage names must be unique")
        report_stage = by_stage.get("model_report")
        if report_stage is not None:
            if (
                not report_stage.requested
                or report_stage.status in {"skipped", "failed"}
            ) and self.model_performance is not None:
                raise ValueError("inactive model_report stage cannot carry a report")
            if (
                report_stage.requested
                and report_stage.status == "complete"
                and self.model_performance is None
            ):
                raise ValueError("complete model_report stage requires a report")
        if self.model_performance is not None:
            if self.model_performance.schema_version != MODEL_REPORT_SCHEMA_VERSION:
                raise ValueError("unsupported nested model performance report schema")
            numeric_ids = tuple(item.request_id for item in self.numeric_results)
            model_ids = tuple(
                item.request_id for item in self.model_performance.request_reports
            )
            if set(numeric_ids) != set(model_ids) or len(numeric_ids) != len(model_ids):
                raise ValueError("numeric and model report requests differ")
            numeric_by_id = {item.request_id: item for item in self.numeric_results}
            if self.semantic_plan is not None:
                embedded_digest = self.semantic_plan.get("facts_digest")
                if embedded_digest != self.model_performance.semantic_facts_digest:
                    raise ValueError(
                        "model report semantic facts digest differs from semantic plan"
                    )
            for request in self.model_performance.request_reports:
                numeric = numeric_by_id[request.request_id]
                if (
                    request.request_scope != numeric.request_scope
                    or request.executable_scope != numeric.executable_scope
                    or request.numeric_scope != numeric.numeric_scope
                    or request.status != numeric.overall_status
                    or request.error_code != numeric.error_code
                    or request.memory != numeric.memory_analysis
                ):
                    raise ValueError("model request differs from numeric request")
                periodic_by_region = {
                    item.region_id: item for item in numeric.periodic
                }
                if set(periodic_by_region) != {
                    item.region_id for item in request.periodic_regions
                }:
                    raise ValueError("model and numeric periodic regions differ")
                for item in request.periodic_regions:
                    numeric_periodic = periodic_by_region[item.region_id]
                    if (
                        item.selected_ii_s != numeric_periodic.selected_ii_s
                        or item.best_ii_s != numeric_periodic.best_ii_s
                        or item.worst_ii_s != numeric_periodic.worst_ii_s
                        or item.resource_ii_s != numeric_periodic.resource_ii_s
                        or item.recurrence_ii_s != numeric_periodic.recurrence_ii_s
                        or item.credit_ii_s != numeric_periodic.credit_ii_s
                        or item.search_complete != numeric_periodic.search_complete
                        or item.endpoint_scope != numeric_periodic.endpoint_scope
                        or item.phase_starts != numeric_periodic.phase_starts
                        or item.resource_orders != numeric_periodic.resource_orders
                        or item.orderings_explored
                        != numeric_periodic.orderings_explored
                    ):
                        raise ValueError("model periodic result differs from numeric")
                if (request.whole_kernel is None) != (numeric.native is None):
                    raise ValueError("model and numeric native result presence differs")
                if request.whole_kernel is not None and numeric.native is not None:
                    whole = request.whole_kernel
                    native = numeric.native
                    if (
                        whole.kernel_body_s != native.kernel_body_s
                        or whole.total_s != native.total_s
                        or whole.per_work_unit_s != native.per_work_unit_s
                        or whole.resident_ctas_per_sm
                        != native.resident_ctas_per_sm
                        or whole.effective_resident_ctas_per_sm
                        != native.effective_resident_ctas_per_sm
                        or whole.waves != native.waves
                    ):
                        raise ValueError("model native result differs from numeric")
        if any(
            by_stage.get(name) is not None and by_stage[name].status == "failed"
            for name in ("entry", "semantic")
        ):
            status = "failed"
        else:
            requested = tuple(item for item in self.stages if item.requested)
            status = (
                "partial"
                if any(item.status in {"partial", "failed"} for item in requested)
                else "complete"
            )
        object.__setattr__(self, "overall_status", status)


__all__ = [
    "MODEL_REPORT_SCHEMA_VERSION",
    "REPORT_SCHEMA_VERSION",
    "AdapterProfileReport",
    "CacheAccessReport",
    "CacheHierarchyReport",
    "CacheModelAssumptions",
    "CacheProjectionBlockerReport",
    "CacheTraversalProvenance",
    "CacheUtilizationFinding",
    "CarryReport",
    "DiagnosisPolicySnapshot",
    "EvidenceRecord",
    "EvidenceReference",
    "MemoryTrafficReport",
    "ModelCostContextReport",
    "ModelPerformanceReport",
    "ModelRequestReport",
    "NamedMetric",
    "NativeEstimate",
    "NumericRequestResult",
    "OfficialRequestGraphSummary",
    "PerformanceDiagnosis",
    "PeriodicEstimate",
    "PeriodicRegionReport",
    "PhaseDependencyReport",
    "PhasePerformanceReport",
    "PhaseResourceServiceReport",
    "PhaseTimingReport",
    "PhaseWorkBindingReport",
    "PipelineBufferReport",
    "PolicyThreshold",
    "RegionMembershipReport",
    "RequestMemoryAnalysis",
    "ResourceOrderReport",
    "SharedMemoryPhaseReport",
    "TileOperationAccessReport",
    "TileOperationBufferReport",
    "TileOperationReport",
    "WholeKernelModelReport",
    "WorkCalibrationSelection",
]
