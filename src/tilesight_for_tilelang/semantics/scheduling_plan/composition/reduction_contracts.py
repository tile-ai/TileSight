"""P3-A structural reduction products; no dependencies or timing."""
from dataclasses import dataclass, field


@dataclass(frozen=True)
class ChainItem:
    item_id: str
    kind: str
    source_node_id: str
    context_refs: tuple = ()
    instance_ids: tuple = ()
    target_ref: str | None = None
    placement: str = 'body'
    # Original P1 subtree for future B. Never serialize compiler contexts.
    source_node: object = field(default=None, repr=False, compare=False)


@dataclass(frozen=True)
class ReducedChain:
    chain_id: str
    parent_loop: str | None
    items: tuple[ChainItem, ...]
    ordering: str = 'source_positions; operation dependencies not inferred'


@dataclass(frozen=True)
class CompressionRecord:
    loop_id: str
    source_node_id: str
    source: str
    occurrence: tuple
    parent_loop: str | None
    parent_chain: str
    boundary_item: str
    context_refs: tuple
    origin: str
    source_domain: object
    effective_domain: object
    resolved_domain: object
    header_item: str | None
    header_instance_ids: tuple
    body_chain: str | None
    p2_scope_ref: str | None
    body_instance_ids: tuple
    completion: str = 'P3 hard boundary: executed body completes; not a CUDA barrier assertion'


@dataclass(frozen=True)
class ReductionContext:
    context_id: str
    source_node_id: str
    source_kind: str
    source: str
    occurrence: tuple
    role: str
    ordinal: int
    participation: object = None
    execution_condition: object = None
    loop_domain: object = None
    child_node_id: str = ''
    child_occurrence: tuple = ()
    child_context_ref: str = ''
    participants: object = None
    predicates: tuple = ()


@dataclass(frozen=True)
class GroupVariant:
    role: str
    ordinal: int
    context_ref: str
    chain_ref: str


@dataclass(frozen=True)
class ReducedGroup:
    group_id: str
    source_node_id: str
    source_kind: str
    variants: tuple[GroupVariant, ...]
    composition: str


@dataclass(frozen=True)
class ReductionOwner:
    instance_id: str
    owner_id: str
    placement: str


@dataclass(frozen=True)
class SourceReduction:
    node_id: str
    source: str
    occurrence: tuple
    kind: str
    action: str
    chain_ref: str
    item_refs: tuple = ()
    record_ref: str | None = None
    child_roles: tuple = ()


@dataclass(frozen=True)
class ReductionPlan:
    pipeline_analysis: object = field(repr=False, compare=False)
    root_chain: str
    chains: object  # immutable mappings
    loops: object
    groups: object
    contexts: object
    ownership: tuple
    reductions: tuple
    diagnostics: tuple = ()
    loop_inputs: tuple = ()

    @property
    def input_identity(self):
        return self.pipeline_analysis.input_identity
