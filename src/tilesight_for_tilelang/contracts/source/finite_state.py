"""Sparse finite scalar histories; source identities, never computed tensors."""
from dataclasses import dataclass


@dataclass(frozen=True)
class FiniteScalarWrite:
    actor_id: str
    sequence: int
    target_id: str
    target_kind: str
    value: int | None
    source_fact_id: str
    region_id: str
    iteration_coordinates: tuple[tuple[str, int], ...]
    reason: str | None = None


@dataclass(frozen=True)
class FiniteStatePoint:
    action_id: str
    actor_id: str
    sequence: int
