"""References into the single owning contextual tree, not copied subtrees."""
from dataclasses import dataclass


@dataclass(frozen=True)
class WSRole:
    role_id: str
    participants: object
    fragment_refs: tuple
    loop_refs: tuple
    operation_refs: tuple
    issuer_refs: tuple
    activation: str = 'active'


@dataclass(frozen=True)
class BarrierReference:
    operation_ref: str
    occurrence: tuple
    storage_ref: str
    indices: tuple
    call_name: str = ''
    action: str = ''
    arguments: tuple = ()
    loop_refs: tuple = ()
    element_bounds: tuple | None = None


@dataclass(frozen=True)
class RoleAssociation:
    contributor_role: str
    waiter_role: str
    contribution_ref: str
    wait_ref: str
    storage_ref: str
    element_relation: str


@dataclass(frozen=True)
class RoleComponent:
    component_id: str
    role_refs: tuple
    association_indices: tuple


@dataclass(frozen=True)
class WSNode:
    scope_id: str
    body_ref: tuple
    recognition_basis: str
    roles: tuple[WSRole, ...]
    common_operation_refs: tuple
    declaration_refs: tuple
    synchronization_refs: tuple
    barrier_references: tuple[BarrierReference, ...]
    issues: tuple = ()
    origin_scope_refs: tuple = ()
    role_associations: tuple[RoleAssociation, ...] = ()
    role_components: tuple[RoleComponent, ...] = ()
