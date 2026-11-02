"""Numeric task-count products; no selected representative or scheduling graph."""
from dataclasses import dataclass


@dataclass(frozen=True)
class TaskCount:
    coordinates: tuple
    invocations: int | None
    represented: tuple | None
    issues: tuple = ()
    assumptions: tuple = ()


@dataclass(frozen=True)
class OperationCounts:
    operation_ref: str
    source_ref: str
    actor_ref: str | None
    owner_ref: str
    phase: str
    serial_coordinates: tuple
    task_axes: tuple
    loop_ref: str | None
    count_expression: str
    task_dependent: bool | None
    samples: tuple
    total_count: tuple | None
    mean_count: tuple | None
    nonuniform: bool | None
    issues: tuple = ()


@dataclass(frozen=True)
class CountTable:
    scope_id: str
    operations: tuple
    issues: tuple = ()
    applicability: str = 'WS_outer_task_counts'

    @property
    def status(self):
        return 'partial' if self.issues or any(o.issues for o in self.operations) else 'complete'
