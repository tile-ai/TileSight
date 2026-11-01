"""Ordered, occurrence-owned WS input for a future P2 solver."""
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class PreparedNode:
    node_id: str
    kind: str
    occurrence: tuple
    children: tuple = ()
    operations: tuple = ()
    role_ref: str | None = None
    loop_ref: str | None = None
    condition: Any = field(default=None, compare=False)
    condition_kind: str = ''
    activation: str = 'active'
    original: Any = field(default=None, compare=False, repr=False)
    bindings: tuple = ()


@dataclass(frozen=True)
class PreparedOperation:
    instance_id: str
    source_operation_id: str
    owner: str
    role_ref: str | None
    activation: str
    bindings: tuple
    cost_weight: tuple | None
    participants: Any
    issuer: Any
    site: Any = field(compare=False, repr=False)
    context: Any = field(compare=False, repr=False)
    predicates: tuple = ()
    sync_arguments: tuple = ()
    operand_guards: tuple = ()


@dataclass(frozen=True)
class RoleLoop:
    loop_ref: str
    role_ref: str
    occurrence: tuple
    header: Any = field(compare=False)
    ordinal: Any = field(compare=False)
    source_coordinate: Any = field(compare=False)
    activation: str = 'active'
    effective_minimum: Any = None
    effective_extent: Any = None


@dataclass(frozen=True)
class PreparedRole:
    role_ref: str
    participants: Any
    fragment_refs: tuple
    loop_refs: tuple
    operation_refs: tuple
    activation: str
    source_role_ref: str = ''


@dataclass(frozen=True)
class WSPreparedScope:
    scope_id: str
    source_scope_id: str
    boundary_ref: str
    root: PreparedNode
    roles: tuple
    loops: tuple
    operations: tuple
    synchronization_refs: tuple
    barrier_references: tuple
    diagnostics: tuple = ()
    expansions: tuple = ()
    mode: str = 'cap16'
    incoming_bindings: tuple = ()
    inherited_predicates: tuple = ()
    role_associations: tuple = ()
    role_components: tuple = ()
    handoff_endpoints: tuple = ()
    handoff_groups: tuple = ()
    barrier_declarations: tuple = ()
    protocol_inputs: tuple = ()
    incoming_operations: tuple = ()
    incoming_protocol_inputs: tuple = ()
    incoming_boundaries: tuple = ()
    incoming_structure: tuple = ()
    persistent_candidates: tuple = ()
    persistent_normalization: Any = field(default=None,compare=False,repr=False)


@dataclass(frozen=True)
class HandoffEndpoint:
    operation_ref: str
    source_role_ref: str
    carrier: tuple | None
    enclosing_loops: tuple
    selector_loops: tuple = ()
    basis: str = 'nearest_recurring_scope_candidate'


@dataclass(frozen=True)
class HandoffGroup:
    group_id: str
    loop_refs: tuple
    role_refs: tuple
    association_indices: tuple
    extent_relation: str
    alignment: str = 'pending_P2_generations'


@dataclass(frozen=True)
class PreparedGuard:
    kind: str
    operand: str
    path: tuple
    polarity: bool | None
    expression: Any = field(compare=False)
    effective_expression: Any = field(compare=False)
    status: str
    reasons: tuple = ()
    query: Any = field(default=None,compare=False,repr=False)
    original_expression: Any = field(default=None,compare=False,repr=False)


@dataclass(frozen=True)
class ProtocolScalar:
    path: tuple
    original: Any = field(compare=False)
    value: Any = field(compare=False)
    status: str
    reasons: tuple = ()
    query: Any = field(default=None, compare=False, repr=False)


@dataclass(frozen=True)
class BarrierAddress:
    storage_ref: str
    view_ref: str
    indices: tuple
    strides: tuple
    element_offset: Any = field(compare=False)
    shape: tuple = ()


@dataclass(frozen=True)
class BarrierDeclaration:
    declaration_ref: str
    storage_ref: str
    view_ref: str | None
    occurrence: tuple
    thresholds: tuple
    initial_phase: int = 0
    provenance: str = 'structure_block_barrier_init'


@dataclass(frozen=True)
class ProtocolInput:
    operation_ref: str
    call_name: str
    activation: str
    scalars: tuple = ()
    addresses: tuple = ()
    issues: tuple = ()
    resources: tuple = ()
    implicit_commits: int = 0
    election: tuple = ()
    arrival_rule: str = ''


@dataclass(frozen=True)
class IncomingProtocolNode:
    node_id: str
    kind: str
    operations: tuple = ()
    children: tuple = ()
    state_status: str = 'candidate'
