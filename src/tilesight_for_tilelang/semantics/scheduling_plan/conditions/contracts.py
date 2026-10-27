"""Immutable per-instance decisions; source guards are never rewritten."""
from dataclasses import dataclass


@dataclass(frozen=True)
class ConditionDecision:
    kind: str
    operand: str
    path: tuple
    polarity: bool | None
    expression: str
    status: str  # active | inactive | conservative_union | conservative_write | unresolved_effect
    query: object = None


@dataclass(frozen=True)
class ConditionalOperation:
    instance_id: str
    active: bool
    source_definite: bool
    modeled_occurrence: bool
    value_only: bool
    decisions: tuple = ()

    @property
    def assumptions(self):
        return tuple(d for d in self.decisions if self.active and d.status.startswith('conservative_'))
