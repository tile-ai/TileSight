"""Serializable cache projection and traffic evidence."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Literal
from .. import content_digest
from ..core import Diagnostic
from .common import _text, _positive_int, _nonnegative_float, _positive_float, _digest, _unique
from .inputs import CacheArchitectureSnapshot, MemoryServiceCapacitySnapshot, CacheModelConfigSnapshot, CacheModelAssumptionSnapshot, CacheProjectionPolicy, CacheTraversalSnapshot, CachePhaseAccessWork
from .read_region import ReadRegionProof


@dataclass(frozen=True)
class CacheAccessBinding:
    cache_access_name: str
    semantic_access_ids: tuple[str, ...]
    phase_id: str
    buffer_id: str
    allocation_id: str
    mode: Literal["read", "write", "atomic"]
    transport: str
    payload_bytes_per_request: float
    semantic_placement: Literal["inner", "pre_loop", "post_loop"]
    tilesight_placement: Literal["tile", "legacy_wave_boundary"]
    modeled_occurrence_scope: Literal["once_per_inner_iteration", "once_per_outer_tile"]
    cache_events_per_phase_occurrence: int
    inner_expansion_factor_for_kernel_report: int
    repetitions: int
    frequency_weight: float
    read_region_proof: ReadRegionProof | None = None

    def __post_init__(self) -> None:
        for label, value in (
            ("cache access name", self.cache_access_name),
            ("cache phase ID", self.phase_id),
            ("cache buffer ID", self.buffer_id),
            ("cache allocation ID", self.allocation_id),
            ("cache transport", self.transport),
        ):
            _text(label, value)
        _unique("semantic access IDs", self.semantic_access_ids, nonempty=True)
        if self.mode not in {"read", "write", "atomic"}:
            raise ValueError("unknown cache access mode")
        _positive_float("payload bytes per request", self.payload_bytes_per_request)
        if self.read_region_proof is not None:
            if (self.mode != "read" or self.read_region_proof.access_id not in self.semantic_access_ids
                    or self.payload_bytes_per_request != self.read_region_proof.unique_region_bytes):
                raise ValueError("read region proof disagrees with cache binding")
        if self.semantic_placement not in {"inner", "pre_loop", "post_loop"}:
            raise ValueError("unknown semantic cache placement")
        if self.tilesight_placement not in {"tile", "legacy_wave_boundary"}:
            raise ValueError("unknown TileSight cache placement")
        if self.modeled_occurrence_scope not in {
            "once_per_inner_iteration",
            "once_per_outer_tile",
        }:
            raise ValueError("unknown cache occurrence scope")
        for label, value in (
            (
                "cache events per phase occurrence",
                self.cache_events_per_phase_occurrence,
            ),
            ("inner expansion factor", self.inner_expansion_factor_for_kernel_report),
            ("cache repetitions", self.repetitions),
        ):
            _positive_int(label, value)
        if self.cache_events_per_phase_occurrence != self.repetitions:
            raise ValueError("cache event multiplicity must equal repetitions")
        if (
            self.modeled_occurrence_scope == "once_per_outer_tile"
            and self.inner_expansion_factor_for_kernel_report != 1
        ):
            raise ValueError(
                "outer-tile cache event cannot expand across inner iterations"
            )
        if self.frequency_weight != 1.0:
            raise ValueError(
                "generic cache projection requires frequency_weight == 1.0"
            )


@dataclass(frozen=True)
class AccessCostOwnership:
    semantic_access_id: str
    phase_id: str
    owner: Literal["cache_hierarchy", "legacy_direct_stream", "unresolved"]
    evidence_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        _text("owned semantic access ID", self.semantic_access_id)
        _text("owned phase ID", self.phase_id)
        if self.owner not in {"cache_hierarchy", "legacy_direct_stream", "unresolved"}:
            raise ValueError("unknown access cost owner")
        _unique("access cost evidence IDs", self.evidence_ids, nonempty=True)


@dataclass(frozen=True)
class MemoryResourceCostOwnership:
    phase_id: str
    semantic_access_id: str
    resource: Literal["memory.ddr", "memory.l2", "memory.l1_5", "memory.smem"]
    owner: Literal["cache_hierarchy", "shared_memory_binder", "legacy_direct_stream"]
    evidence_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        _text("memory owner phase ID", self.phase_id)
        _text("memory owner access ID", self.semantic_access_id)
        if self.resource not in {
            "memory.ddr",
            "memory.l2",
            "memory.l1_5",
            "memory.smem",
        }:
            raise ValueError("unknown memory resource")
        if self.owner not in {
            "cache_hierarchy",
            "shared_memory_binder",
            "legacy_direct_stream",
        }:
            raise ValueError("unknown memory resource owner")
        if self.owner == "cache_hierarchy" and self.resource == "memory.smem":
            raise ValueError("cache hierarchy cannot own shared-memory numeric service")
        if self.owner == "shared_memory_binder" and self.resource != "memory.smem":
            raise ValueError("shared-memory binder can only own memory.smem")
        _unique("memory owner evidence IDs", self.evidence_ids, nonempty=True)


@dataclass(frozen=True)
class CacheProjectionReport:
    status: Literal["complete", "approximate", "insufficient_evidence"]
    cache_problem_digest: str | None
    covered_access_ids: tuple[str, ...]
    uncovered_access_ids: tuple[str, ...]
    assumptions: tuple[str, ...]
    diagnostics: tuple[Diagnostic, ...]
    traversal_provenance: CacheTraversalSnapshot | None = None

    def __post_init__(self) -> None:
        if self.status not in {"complete", "approximate", "insufficient_evidence"}:
            raise ValueError("unknown cache projection status")
        _unique("covered cache access IDs", self.covered_access_ids)
        _unique("uncovered cache access IDs", self.uncovered_access_ids)
        if set(self.covered_access_ids) & set(self.uncovered_access_ids):
            raise ValueError("covered and uncovered cache accesses must be disjoint")
        if self.status == "insufficient_evidence":
            if (
                self.cache_problem_digest is not None
                or not self.uncovered_access_ids
                or self.traversal_provenance is not None
            ):
                raise ValueError(
                    "insufficient cache projection requires uncovered accesses and no problem"
                )
        else:
            if (
                self.cache_problem_digest is None
                or self.uncovered_access_ids
                or type(self.traversal_provenance) is not CacheTraversalSnapshot
            ):
                raise ValueError(
                    "usable cache projection requires a digest and full access coverage"
                )
            _digest("cache_problem_digest", self.cache_problem_digest)
        if self.status == "approximate" and not self.assumptions:
            raise ValueError(
                "approximate cache projection requires declared assumptions"
            )


@dataclass(frozen=True)
class MemoryTrafficEvidence:
    payload_read_bytes: float = 0.0
    payload_write_bytes: float = 0.0
    l1_5_request_bytes: float = 0.0
    l2_request_bytes: float = 0.0
    ddr_read_bytes: float = 0.0
    ddr_write_bytes: float = 0.0
    rfo_bytes: float = 0.0
    dirty_created_bytes: float = 0.0
    dirty_eviction_writeback_bytes: float = 0.0
    dirty_terminal_flush_bytes: float = 0.0
    dirty_resident_bytes: float = 0.0
    transaction_amplification_bytes: float = 0.0

    def __post_init__(self) -> None:
        for name in self.__dataclass_fields__:
            _nonnegative_float(name, getattr(self, name))
        error = abs(
            self.dirty_created_bytes
            - self.dirty_eviction_writeback_bytes
            - self.dirty_terminal_flush_bytes
            - self.dirty_resident_bytes
        )
        if error > 1e-9 * max(self.dirty_created_bytes, 1.0):
            raise ValueError("dirty traffic violates conservation")


@dataclass(frozen=True)
class AccessCacheEvidence:
    cache_access_name: str
    semantic_access_ids: tuple[str, ...]
    phase_id: str
    semantic_placement: Literal["inner", "pre_loop", "post_loop"]
    tilesight_placement: str
    modeled_occurrence_scope: str
    request_count: float
    l1_5_hit_rate: float
    l2_served_rate: float
    l2_hit_rate_of_l1_5_misses: float
    ddr_miss_rate: float
    payload_read_bytes: float
    payload_write_bytes: float
    l1_5_request_bytes: float
    l2_request_bytes: float
    ddr_read_bytes: float
    ddr_write_bytes: float
    rfo_bytes: float
    transaction_amplification_bytes: float

    def __post_init__(self) -> None:
        _text("cache evidence access name", self.cache_access_name)
        _unique(
            "cache evidence semantic access IDs",
            self.semantic_access_ids,
            nonempty=True,
        )
        _text("cache evidence phase ID", self.phase_id)
        for label in (
            "request_count",
            "payload_read_bytes",
            "payload_write_bytes",
            "l1_5_request_bytes",
            "l2_request_bytes",
            "ddr_read_bytes",
            "ddr_write_bytes",
            "rfo_bytes",
            "transaction_amplification_bytes",
        ):
            _nonnegative_float(label, getattr(self, label))
        for label in (
            "l1_5_hit_rate",
            "l2_served_rate",
            "l2_hit_rate_of_l1_5_misses",
            "ddr_miss_rate",
        ):
            value = getattr(self, label)
            _nonnegative_float(label, value)
            if value > 1.0 + 1e-12:
                raise ValueError(f"{label} cannot exceed one")
        if (
            self.request_count
            and abs(self.l1_5_hit_rate + self.l2_served_rate + self.ddr_miss_rate - 1.0)
            > 1e-9
        ):
            raise ValueError("cache service rates must sum to one")


@dataclass(frozen=True)
class MemoryHierarchyEvidence:
    schema_version: str
    request_digest: str
    cache_problem_digest: str
    tilesight_revision: str
    status: Literal["complete", "approximate"]
    per_access: tuple[AccessCacheEvidence, ...]
    aggregate_l1_5_hit_rate: float
    aggregate_l2_hit_rate_of_l1_5_misses: float
    aggregate_ddr_miss_rate: float
    total_traffic: MemoryTrafficEvidence
    model_assumptions: CacheModelAssumptionSnapshot
    assumptions: tuple[str, ...]
    diagnostics: tuple[Diagnostic, ...]
    traversal_provenance: CacheTraversalSnapshot

    def __post_init__(self) -> None:
        _text("memory hierarchy schema_version", self.schema_version)
        _digest("memory hierarchy request_digest", self.request_digest)
        _digest("memory hierarchy cache_problem_digest", self.cache_problem_digest)
        _text("memory hierarchy tilesight_revision", self.tilesight_revision)
        if self.status not in {"complete", "approximate"}:
            raise ValueError("memory hierarchy evidence must be usable")
        _unique(
            "memory hierarchy access names",
            tuple(item.cache_access_name for item in self.per_access),
            nonempty=True,
        )
        for label in (
            "aggregate_l1_5_hit_rate",
            "aggregate_l2_hit_rate_of_l1_5_misses",
            "aggregate_ddr_miss_rate",
        ):
            value = getattr(self, label)
            _nonnegative_float(label, value)
            if value > 1.0 + 1e-12:
                raise ValueError(f"{label} cannot exceed one")
        if self.status == "approximate" and not self.assumptions:
            raise ValueError("approximate memory hierarchy evidence needs assumptions")
        if type(self.traversal_provenance) is not CacheTraversalSnapshot:
            raise TypeError("memory hierarchy evidence requires traversal provenance")
