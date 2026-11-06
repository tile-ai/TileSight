"""Workload products, separate from protocol counts and timing templates."""
from dataclasses import dataclass


@dataclass(frozen=True)
class WorkRow:
    instance_id: str
    source_id: str
    role_ref: str | None
    phase: str
    task_axes: tuple
    task_coordinates: tuple | None
    loop_ref: str | None
    invocation_count: int | None
    represented_count: tuple | None
    multiplicity: tuple | None
    total_quantities: tuple
    average_invocation_quantities: tuple
    variable_quantities: bool | None
    basis: str = 'declared_operation_work'
    assumptions: tuple = ()
    issues: tuple = ()

    logical_domains: tuple = ()


@dataclass(frozen=True)
class SourceTotal:
    source_id: str
    role_ref: str | None
    phase: str
    task_axes: tuple
    owned_tasks: tuple
    row_ids: tuple
    invocation_count: int | None
    represented_count: tuple | None
    total_quantities: tuple
    mean_task_quantities: tuple
    task_nonuniform: bool | None
    attributes: tuple = ()
    issues: tuple = ()
    family: str = ''
    name: str = ''


@dataclass(frozen=True)
class WorkLedger:
    scope_id: str
    rows: tuple = ()
    sources: tuple = ()
    external_references: tuple = ()
    issues: tuple = ()

    @property
    def status(self):
        return 'partial' if self.issues or any(r.issues for r in self.rows) or any(s.issues for s in self.sources) else 'complete'
