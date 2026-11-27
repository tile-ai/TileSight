"""Versioned S1–S3 records. Native immutable expressions stay typed in memory.

Source identity does not depend on a selected tree's placement. Fact state and
precision are separate: a symbolic expression can be exactly known.
"""
from dataclasses import dataclass, field, fields, is_dataclass
from typing import Any


@dataclass(frozen=True)
class Fact:
    state: str = 'unvisited'
    value: Any = None
    certainty: str = 'exact'
    context_ref: str | None = None
    reason: str | None = None
    origins: tuple = ()
    value_range: tuple | None = None

    @classmethod
    def known(cls, value, context=None, origins=()):
        return cls('known', value, context_ref=context, origins=tuple(origins))

    @classmethod
    def unresolved(cls, reason, context=None, value=None):
        return cls('unresolved', value, context_ref=context, reason=reason)


@dataclass
class Operand:
    operand_id: str
    role: str
    expr_ref: str
    dtype: str
    definition_refs: tuple = ()
    resolved_value: Fact = field(default_factory=Fact)
    address: Fact = field(default_factory=lambda: Fact('not_applicable'))
    local_guard_refs: tuple = ()
    attribution: dict = field(default_factory=dict)
    # Frozen before representative CTA binding; cache identity only. The
    # ordinary address remains authoritative for selected-scenario consumers.
    launch_access: Fact = field(default_factory=lambda: Fact('not_applicable'))


@dataclass
class Operation:
    source_id: str
    instance_id: str
    owner_node_ref: str
    semantics: dict
    operands: list
    result_specs: tuple
    local_guard_refs: tuple = ()
    execution_context_ref: str | None = None
    participants: Fact = field(default_factory=Fact)
    work: dict = field(default_factory=lambda: {'disposition': 'unvisited'})
    active: bool = True
    derivation: str = 'source'


@dataclass
class Expression:
    expr_id: str
    opcode: str
    dtype: str
    children: tuple
    raw: Any = field(repr=False, metadata={'internal': True})
    symbol_ref: str | None = None
    storage_ref: str | None = None
    view_ref: str | None = None


@dataclass
class Node:
    node_id: str
    kind: str
    parent_ref: str | None
    children: list = field(default_factory=list)
    operation_refs: list = field(default_factory=list)
    expr_refs: dict = field(default_factory=dict)
    attributes: dict = field(default_factory=dict)
    entry_attachments: tuple = ()
    selected_edge: str | None = None
    selection: str = 'not_applicable'
    ws_scope: bool = False
    entry_context_ref: str | None = None
    exit_context_ref: str | None = None
    raw: Any = field(default=None, repr=False, metadata={'internal': True})


@dataclass
class Definition:
    definition_id: str
    symbol_ref: str
    kind: str
    context_ref: str
    rhs_ref: str | None = None
    input_refs: tuple = ()
    alternatives: tuple = ()
    loop_ref: str | None = None
    address_ref: str | None = None
    publication: dict | None = None


@dataclass
class ExecutionContext:
    context_id: str
    parent_ref: str | None
    scope_ref: str
    lexical_env: dict
    memory_env: dict
    axes: tuple
    source_reachability: tuple
    effective_model_guards: tuple
    local_guards: tuple = ()
    ws_scope: bool = False
    revision: int = 0
    definition_view: str = 'source'
    definition_view_revision: int = 0
    feasibility: Fact = field(default_factory=Fact)
    condition_facts: tuple = ()
    coordinate_bindings: dict = field(default_factory=dict)
    cluster_dims: tuple = ()
    unpublished_shared: tuple = ()
    # Query evidence follows structural inheritance. Native expression keys
    # identify arithmetic facts; the origin remains their production context.
    condition_origins: tuple = field(default=(), metadata={'internal': True})
    assumption_origins: tuple = ()
    # Open thread branches can contain writers absent from this lane's env.
    interference_scopes: tuple = field(default=(), metadata={'internal': True})


@dataclass
class Module:
    source_digest: str
    normalizations: list = field(default_factory=list)
    expression_origins: dict = field(default_factory=dict, repr=False, metadata={'internal': True})
    root_ref: str = 'node:root'
    nodes: dict = field(default_factory=dict)
    operations: dict = field(default_factory=dict)
    source_operations: dict = field(default_factory=dict)
    expressions: dict = field(default_factory=dict)
    symbols: dict = field(default_factory=dict)
    storages: dict = field(default_factory=dict)
    allocations: dict = field(default_factory=dict)
    allocation_facts: dict = field(default_factory=dict)
    views: dict = field(default_factory=dict)
    definitions: dict = field(default_factory=dict)
    contexts: dict = field(default_factory=dict)
    findings: list = field(default_factory=list)
    stages: dict = field(default_factory=dict)
    model_revision: int = 0
    coordinate_bindings: dict = field(default_factory=dict)
    scenarios: dict = field(default_factory=dict)
    selections: dict = field(default_factory=dict)
    work_variations: dict = field(default_factory=dict)
    work_profiles: dict = field(default_factory=dict)
    dependency_plan: Any = None
    source_contexts: dict = field(default_factory=dict)
    source_definitions: dict = field(default_factory=dict)
    definition_views: dict = field(default_factory=dict)
    expression_contexts: dict = field(default_factory=dict)
    selection_snapshots: dict = field(default_factory=dict)
    publication_evidence: tuple = ()
    bindings: dict = field(default_factory=dict, repr=False, metadata={'internal': True})
    device: Any = field(default=None, repr=False, metadata={'internal': True})
    symbol_objects: dict = field(default_factory=dict, repr=False, metadata={'internal': True})
    buffer_objects: dict = field(default_factory=dict, repr=False, metadata={'internal': True})
    shared_read_layouts: tuple = field(default=(), repr=False, metadata={'internal': True})
    global_read_engines: tuple = field(default=(), repr=False, metadata={'internal': True})

    def finding(self, stage, code, owner, detail=''):
        row = dict(stage=stage, code=code, owner=owner, detail=detail)
        if row not in self.findings:
            self.findings.append(row)


def payload(value):
    """JSON view is explanatory; native expressions remain authoritative."""
    if is_dataclass(value):
        return {f.name: payload(getattr(value, f.name)) for f in fields(value)
                if not f.metadata.get('internal')}
    if isinstance(value, dict):
        return {str(k): payload(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [payload(v) for v in value]
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    return {'expression': str(value), 'dtype': str(getattr(value, 'dtype', ''))}
