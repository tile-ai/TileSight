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
