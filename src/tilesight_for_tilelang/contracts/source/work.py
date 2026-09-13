"""Architecture-independent source Work records; no interpreter."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Literal
from ..work import InterpretedWork, WorkDomainOwnership, MultiplicityLedger

@dataclass(frozen=True)
class SourceWorkPhase:
    """Semantic Work attached to one canonical resolved phase."""

    phase_id: str
    operation_ids: tuple[str, ...]
    operations: tuple[InterpretedWork, ...]


@dataclass(frozen=True)
class WorkAccountingDisposition:
    """Unique accounting outcome for one semantic operation."""

    semantic_operation_id: str
    phase_id: str
    disposition: Literal[
        "work", "structural_zero", "predicate_disabled", "unused_pure_definition", "unused_local_work"
    ]
    reason: str
    evidence_ids: tuple[str, ...]


@dataclass(frozen=True)
class SourceWorkProjection:
    """Architecture-independent Work projection for an entire SourceDAG."""

    domain_ownership: WorkDomainOwnership
    multiplicity: MultiplicityLedger
    interpreted_operations: tuple[InterpretedWork, ...]
    phases: tuple[SourceWorkPhase, ...]
    accounting_dispositions: tuple[WorkAccountingDisposition, ...]

