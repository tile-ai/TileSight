"""Serializable source memory cost evidence; no cache model execution."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Literal
from ..cache.read_region import ReadRegionProof

MemoryCostStatus = Literal["complete", "not_applicable", "unsupported"]


MEMORY_COST_SCHEMA_VERSION = "tilesight-h200-memory-cost/v1"


@dataclass(frozen=True)
class CacheAccessTimingEvidence:
    semantic_access_ids: tuple[str, ...]
    phase_id: str
    mode: str
    transport: str
    request_count: float
    payload_bytes_per_request: float
    l1_5_hit_rate: float
    l2_served_rate: float
    ddr_miss_rate: float
    ddr_bytes_per_phase_occurrence: float
    l2_bytes_per_phase_occurrence: float
    l1_5_bytes_per_phase_occurrence: float
    read_region_proof: ReadRegionProof | None = None


@dataclass(frozen=True)
class MemoryResourceServiceEvidence:
    resource: str
    bytes_per_phase_occurrence: float
    service_time_s: float
    offset_s: float = 0.0


@dataclass(frozen=True)
class PhaseMemoryTimingEvidence:
    phase_id: str
    semantic_operation_ids: tuple[str, ...]
    semantic_access_ids: tuple[str, ...]
    status: MemoryCostStatus
    cache_accesses: tuple[CacheAccessTimingEvidence, ...] = ()
    shared_read_bytes: float = 0.0
    shared_write_bytes: float = 0.0
    resources: tuple[MemoryResourceServiceEvidence, ...] = ()
    latency_s: float | None = None
    timing_scope: str | None = None
    completion_semantics: str | None = None
    official_callable: str | None = None
    assumptions: tuple[str, ...] = ()
    reason: str | None = None


@dataclass(frozen=True)
class MemoryAccessDisposition:
    """Unique memory-accounting outcome for one semantic access fact."""

    semantic_access_id: str
    semantic_operation_ids: tuple[str, ...]
    phase_id: str
    scope: str
    disposition: Literal[
        "cache_modeled",
        "shared_modeled",
        "local_no_service",
        "structural_zero",
        "zero_valid_region",
        "predicate_disabled",
        "unused_local_work",
    ]
    timing_owner: str | None
    evidence_ids: tuple[str, ...]

