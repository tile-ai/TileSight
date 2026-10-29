"""WS event templates and finite boundaries, independent of backend phases."""
from dataclasses import dataclass, field


@dataclass(frozen=True)
class RoundMap:
    loop_ref: str
    role_ref: str
    minimum: object = field(compare=False)
    extent: object = field(compare=False)
    ordinal: object = field(compare=False)
    coordinate: object = field(compare=False)
    activation: str = 'active'
    source_variable: object = field(default=None, compare=False)


@dataclass(frozen=True)
class Endpoint:
    endpoint_id: str
    source_work_ref: str
    role_ref: str | None
    node_ref: str
    loop_refs: tuple
    disposition: str
    operation: object = field(compare=False, repr=False)


@dataclass(frozen=True)
class Validity:
    """References preserve domain/condition correlation, not just provenance.

    'each' uses the source coordinate and target coordinate + edge distance.
    Finite boundaries select first_active/last_active/once, never negative rounds.
    Active means satisfying that endpoint's P1 execution and operand guards.
    An empty selected set contributes no edge; it is not the numeric loop bound.
    Guard references point to endpoint-owned P1 predicates and operand guards.
    """
    source_loop: str | None
    target_loop: str | None
    source_anchor: str
    target_anchor: str
    source_guard_ref: str
    target_guard_ref: str


@dataclass(frozen=True)
class GuardedEdge:
    edge: object
    validity: tuple


@dataclass(frozen=True)
class BoundaryEdge:
    source: str
    source_event: str
    target: str
    target_event: str
    validity: tuple
    reasons: tuple
    selector_status: str = 'symbolic_endpoint_guard_selection'


@dataclass(frozen=True)
class WSDependencyPlan:
    scope_id: str
    prepared: object = field(compare=False, repr=False)
    rounds: tuple = ()
    endpoints: tuple = ()
    relations: tuple = ()
    boundaries: tuple = ()
    diagnostics: tuple = ()
    stages: tuple = (('event_inventory', 'completed'), ('role_issue', 'completed'),
                     ('round_issue_closure', 'not_run'), ('local_data', 'not_run'),
                     ('barrier_generations', 'not_run'))
    backend_readiness: str = 'pending_ws_solver'
