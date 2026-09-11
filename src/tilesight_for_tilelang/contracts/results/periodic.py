"""Serializable periodic timing/dependency evidence, without live DAGs."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Literal


PERIODIC_PROJECTION_SCHEMA_VERSION = "tilesight-h200-periodic-projection/v1"


PeriodicProjectionStatus = Literal["complete", "not_applicable", "unsupported"]


@dataclass(frozen=True)
class CombinedResourceTimingEvidence:
    resource: str
    service_time_s: float
    owner: Literal["operation", "memory"]
    offset_s: float = 0.0


@dataclass(frozen=True)
class CombinedPhaseTimingEvidence:
    phase_id: str
    operation_status: str
    memory_status: str
    status: PeriodicProjectionStatus
    latency_s: float | None = None
    resources: tuple[CombinedResourceTimingEvidence, ...] = ()
    completion_semantics: str | None = None
    reason: str | None = None


@dataclass(frozen=True)
class PeriodicDependencyEvidence:
    source_phase_id: str
    target_phase_id: str
    iteration_distance: int
    evidence_ids: tuple[str, ...]
    kinds: tuple[str, ...]


@dataclass(frozen=True)
class PeriodicTokenBufferEvidence:
    token_id: str
    producer_phase_id: str
    consumer_phase_id: str
    capacity: int
    capacity_source: Literal["buffer", "periodic_stages"]
    evidence_ids: tuple[str, ...]
    acquire_offset_s: float = 0.0
    release_offset_s: float | None = None
    minimum_residence_s: float = 0.0


@dataclass(frozen=True)
class PeriodicResourceOrderEvidence:
    resource: str
    phase_ids: tuple[str, ...]
    policy: str
    applied_as: Literal["fixed", "not_applied"]
    evidence_ids: tuple[str, ...]

