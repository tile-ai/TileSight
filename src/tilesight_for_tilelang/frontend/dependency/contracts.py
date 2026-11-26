"""S6 products. Source operations, contexts and work profiles stay immutable."""
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Access:
    access_id: str
    event_ref: str
    mode: str
    storage_ref: str | None
    scope: str
    view_ref: str | None
    offsets: tuple
    extents: tuple
    exact: bool
    # S6-owned residual geometry. Original offsets/extents remain provenance.
    region: Any = None


@dataclass
class Event:
    event_id: str
    operation_ref: str
    source_operation_ref: str
    context_ref: str
    participants: Any
    guards: tuple
    bindings: dict
    work_profile_refs: tuple
    accesses: tuple = ()
    completion: str = 'unresolved'
    completion_contract: dict = field(default_factory=dict)
    # Scheduling replicas retain source coordinates separately from ordinals.
    inner_iterations: tuple = ()
    work_allocation: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Constraint:
    source: str
    source_event: str
    target: str
    target_event: str
    # target_round - source_round in the established common coordinate frame.
    # Role relocation may make this negative; it is not a causal time delay.
    distance: int
    reasons: tuple
    assumptions: tuple = ()


@dataclass
class Region:
    region_id: str
    kind: str
    source_node_ref: str
    origin: str
    axis: dict | None = None
    events: dict = field(default_factory=dict)
    constraints: tuple = ()
    boundary: dict = field(default_factory=dict)
    requirements: list = field(default_factory=list)
    assumptions: list = field(default_factory=list)
    status: str = 'pending'
    order_evidence: tuple = ()
    # S6 owns the execution form. A deliberately serialized finite region is
    # a Sequence, not a one-round Pipeline submitted to periodic scheduling.
    execution_mode: str = 'dependency_graph'


@dataclass(frozen=True)
class OrderEvidence:
    """Established done->start order, supplied by protocol/actor analysis.

    Coordinates are iteration ordinals in the region's established common
    frame. Merely sharing a buffer slot does not establish this evidence.
    """
    source: str
    target: str
    distance: int
    source_iteration_range: tuple
    reason: str
    shared_visible: bool = False


@dataclass
class DependencyPlan:
    schema: str = 'frontend-dependency/v1'
    regions: dict = field(default_factory=dict)
    structure: dict = field(default_factory=dict)
    coverage: dict = field(default_factory=dict)
    policy: dict = field(default_factory=dict)
    async_protocol: dict = field(default_factory=dict)
    # S6 diagnostic/preparation evidence only. S7 consumes solved regions and
    # structure; these records must never masquerade as scheduling results.
    preparations: dict = field(default_factory=dict)
    model: Any = None


class Edges:
    """Finite key deduplication, never recursive graph-source merging."""
    def __init__(self):
        self.rows = {}

    def add(self, source, target, reason, *, event='done', distance=0, assumptions=()):
        if source == target and distance == 0:
            return
        key = (source, event, target, 'start', distance)
        reasons, decisions = self.rows.setdefault(key, (set(), set()))
        reasons.add(reason)
        decisions.update(assumptions)

    def snapshot(self):
        return tuple(Constraint(*key, tuple(sorted(reasons)), tuple(sorted(decisions)))
                     for key, (reasons, decisions) in sorted(self.rows.items()))
