"""Compiler-independent population and representative work ownership."""
from dataclasses import dataclass


@dataclass(frozen=True)
class OwnerDomain:
    owner_id: str
    parent_ref: str | None
    coordinates: tuple
    role_ref: str | None = None
    axis_ref: str | None = None


@dataclass(frozen=True)
class SerialCoordinate:
    source_loop: str
    occurrence: tuple
    minimum: int
    extent: int
    representative_index: int
    representative_count: int
    actual_value: int | None
    kind: str


@dataclass(frozen=True)
class Component:
    component_id: str
    source_work_ref: str
    actor_ref: str | None
    phase: str
    owner_ref: str
    serial_coordinates: tuple = ()


@dataclass(frozen=True)
class Population:
    scope_id: str
    owners: tuple[OwnerDomain, ...]
    components: tuple[Component, ...]
    issues: tuple = ()
    protocol_entry: str = 'not_bound'
    production_route: str = 'unchanged'


@dataclass(frozen=True)
class RepeatOwner:
    owner_id: str
    parent_ref: str | None
    local_count: int | None
    population_count: int
    execution_count: int | None
    child_refs: tuple
    issues: tuple = ()


@dataclass(frozen=True)
class RepetitionPlan:
    root_ref: str
    owners: tuple[RepeatOwner, ...]
    issues: tuple = ()

    @property
    def status(self):
        return 'partial' if self.issues or any(o.issues for o in self.owners) else 'complete'
