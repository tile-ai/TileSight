"""Serializable source closure assessment, separate from live SourceDAG."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Literal

SourceDAGStatus = Literal["complete", "partial"]


PeriodicReadinessStatus = Literal["complete", "not_applicable", "unsupported"]


@dataclass(frozen=True)
class SourceDAGAssessment:
    """Deterministic source-level closure result for one semantic schedule."""

    status: SourceDAGStatus
    blocking_reasons: tuple[str, ...]
    intentionally_absent_physical_facts: tuple[str, ...]
    phase_count: int
    dependency_count: int
    carry_count: int
    pipeline_buffer_count: int
    periodic_region_count: int
    bundle_digest: str

    @property
    def tree_status(self) -> SourceDAGStatus:
        """Name the assessed concern explicitly for new callers.

        ``status`` remains the serialized compatibility field, but it now
        describes semantic/tree closure only.  Periodic readiness is carried
        separately by :class:`PeriodicReadiness`.
        """

        return self.status

    @property
    def tree_blockers(self) -> tuple[str, ...]:
        return self.blocking_reasons


@dataclass(frozen=True)
class PeriodicReadiness:
    """Whether the complete source tree contains a modelable periodic region."""

    status: PeriodicReadinessStatus
    annotation_ids: tuple[str, ...]
    blocking_reasons: tuple[str, ...] = ()

