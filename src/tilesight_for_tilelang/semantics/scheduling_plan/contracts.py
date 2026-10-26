"""Immutable products of target-structure normalization."""
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class PlanDiagnostic:
    code: str
    node_id: str
    source: str
    explanation: str


@dataclass(frozen=True)
class ExecutionNode:
    node_id: str
    kind: str
    source: str
    occurrence: tuple
    children: tuple = ()  # (source child role, ExecutionNode)
    operations: tuple = ()  # Inventory members, NOT a serial expression schedule.
    reason: str = ''
    stages: int | None = None
    original: Any = field(default=None, repr=False, compare=False)


@dataclass(frozen=True)
class PlannedOperation:
    operation_id: str
    owner: str
    disposition: str  # retained | deferred | inactive
    site: Any = field(repr=False, compare=False)
    context: Any = field(repr=False, compare=False)
    issuer: Any = field(default=None, repr=False, compare=False)


@dataclass(frozen=True)
class ExecutionStructure:
    input_identity: str
    selected: Any = field(repr=False, compare=False)
    root: ExecutionNode
    operations: tuple
    source_mapping: tuple  # (source, occurrence, target owner, disposition)
    diagnostics: tuple = ()

    @property
    def coverage_status(self):
        return 'limited' if (self.diagnostics or self.selected.coverage_status != 'complete') else 'complete'
