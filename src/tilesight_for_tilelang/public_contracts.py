"""Stable data-only contracts returned by the public Python API and CLI."""

from __future__ import annotations

from dataclasses import dataclass, field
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

REPORT_SCHEMA_VERSION = "tilesight-for-tilelang-profile/1.2"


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
        for name in ("semantic_plan", "semantic_analysis", "readiness"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(
                    self, name, _freeze_json_mapping(f"report {name}", value)
                )
        by_stage = {item.stage: item for item in self.stages}
        if len(by_stage) != len(self.stages):
            raise ValueError("stage names must be unique")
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
    "REPORT_SCHEMA_VERSION",
    "AdapterProfileReport",
    "CacheAccessReport",
    "CacheHierarchyReport",
    "CacheModelAssumptions",
    "CacheProjectionBlockerReport",
    "CacheTraversalProvenance",
    "CacheUtilizationFinding",
    "MemoryTrafficReport",
    "NativeEstimate",
    "NumericRequestResult",
    "PeriodicEstimate",
    "RequestMemoryAnalysis",
    "SharedMemoryPhaseReport",
    "WorkCalibrationSelection",
]
