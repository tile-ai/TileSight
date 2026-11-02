"""Source-owned task candidates; recognition does not authorize a rewrite."""
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class TaskAxis:
    occurrence: tuple
    source_ref: str
    prepared_loop_ref: str | None
    variable: Any = field(compare=False)
    minimum: Any = field(compare=False)
    extent: Any = field(compare=False)


@dataclass(frozen=True)
class TaskRegion:
    """A source subtree, preserving alternatives and actor-local order."""
    occurrence: tuple
    kind: str
    phase: str
    operation_refs: tuple
    repeat_axes: tuple = ()
    condition_path: tuple = ()


@dataclass(frozen=True)
class RoleTask:
    role_ref: str
    source_role_ref: str
    task_axes: tuple
    inner_loop_ref: str
    inner_occurrence: tuple
    regions: tuple
    task_conditions: tuple
    # References outside the outer task envelope are not per-task work.
    setup_refs: tuple = ()
    finalization_refs: tuple = ()


@dataclass(frozen=True)
class PersistentCandidate:
    candidate_id: str
    handoff_group_ref: str
    roles: tuple
    association_indices: tuple
    status: str = 'structural_candidate'
    issues: tuple = ()
    task_correspondence: str = 'pending_domain_alignment'
    template_state: str = 'not_normalized'
    workload_state: str = 'not_averaged'
    protocol_state: str = 'not_rebased'
    domains: tuple = ()
    task_protocols: tuple = ()
    task_query_state: str = 'not_prepared'
    query_domains: tuple = ()


@dataclass(frozen=True)
class TaskProtocol:
    """Task-bound operands, not executed occurrences or solved generations."""
    task_ref: str
    role_ref: str
    coordinates: tuple
    inner_minimum: int
    inner_extent: int
    protocols: tuple
    # Original op identity, source work identity and execution predicates.
    operation_contexts: tuple
    status: str


@dataclass(frozen=True)
class ExactTaskView:
    """Integer protocol view; never the averaged performance template."""
    status: str
    scope: Any = field(default=None,compare=False,repr=False)
    operation_instances: tuple = ()
    loop_instances: tuple = ()
    task_axes: tuple = ()
    diagnostics: tuple = ()
    retired_diagnostics: tuple = ()


@dataclass(frozen=True)
class TaskInstance:
    coordinates: tuple
    status: str
    inner_minimum: int | None = None
    inner_extent: int | None = None
    reasons: tuple = ()


@dataclass(frozen=True)
class TaskAxisPopulation:
    axis_occurrence: tuple
    parent_coordinates: tuple
    minimum: int | None
    extent: int | None
    status: str = 'active'


@dataclass(frozen=True)
class TaskDomain:
    role_ref: str
    axis_occurrences: tuple
    instances: tuple
    status: str
    active_task_count: int | None
    total_inner_rounds: int | None
    inner_round_count_mean: tuple | None
    inner_count_nonuniform: bool | None
    enumeration_limit: int
    axis_populations: tuple = ()
