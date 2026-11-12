"""Experimental S1–S3 entry, with stage products and contract checks."""
import hashlib
import time
from collections import Counter
from .contracts import Module, payload
from .extraction import extract
from .selection import select
from .context import build_contexts


def validate(module):
    errors = []
    for oid, op in module.operations.items():
        if op.source_id not in module.source_operations:
            errors.append((oid, 'source_identity_missing'))
        if op.active and op.execution_context_ref not in module.contexts:
            errors.append((oid, 'execution_context_missing'))
        if op.work != {'disposition': 'unvisited'}:
            errors.append((oid, 'premature_work_binding'))
        for operand in op.operands:
            if operand.expr_ref not in module.expressions:
                errors.append((oid, 'operand_expression_missing'))
            if op.active and any(d not in module.definitions for d in operand.definition_refs):
                errors.append((oid, 'operand_definition_missing'))
    for ctx in module.contexts.values():
        if not module.model_revision and ctx.source_reachability != ctx.effective_model_guards:
            errors.append((ctx.context_id, 'premature_representative_selection'))
        if module.model_revision:
            permitted = {(s['condition_ref'], s['edge'] == 'then') for s in module.selections.values()
                         if s['certainty'] == 'modeled'}
            if set(ctx.source_reachability) - set(ctx.effective_model_guards) - permitted:
                errors.append((ctx.context_id, 'model_guard_removed_without_selection'))
            if ctx.revision != module.model_revision or ctx.definition_view != 'model':
                errors.append((ctx.context_id, 'stale_model_context'))
    if module.model_revision:
        cta_axes = {a['axis_id'] for c in module.source_contexts.values() for a in c.axes if a['kind'] == 'CTA'}
        if set(module.coordinate_bindings) - cta_axes:
            errors.append((module.root_ref, 'representative_iteration_leaked_into_coordinates'))
        for r, s in module.selections.items():
            if module.nodes[r].ws_scope and s['certainty'] == 'modeled':
                errors.append((r, 'ws_representative_branch_selected'))
        for op in module.operations.values():
            if op.active and op.participants.value['derived_from_context_revision'] != module.model_revision:
                errors.append((op.instance_id, 'stale_participant_domain'))
    return errors


def analyze_s3(prim, *, bindings=None, device=None, source_digest=None):
    digest = source_digest or hashlib.sha256(prim.script().encode()).hexdigest()
    module = Module(digest, bindings=dict(bindings or {}), device=device)
    for name, fn in (('S1', lambda: extract(module, prim)), ('S2', lambda: select(module)),
                     ('S3', lambda: build_contexts(module))):
        start = time.perf_counter()
        fn()
        module.stages[name] = dict(status='completed', seconds=time.perf_counter() - start,
            operation_count=len(module.operations), node_count=len(module.nodes))
    for owner, code in validate(module):
        module.finding('S3', code, owner)
    return module


def analyze_s4(prim, *, bindings=None, device=None, source_digest=None, selection_budget=65536):
    from .scenarios import select_scenarios
    source = analyze_s3(prim, bindings=bindings, device=device, source_digest=source_digest)
    start = time.perf_counter()
    module = select_scenarios(source, budget=selection_budget)
    module.stages['S4'] = dict(status='completed', seconds=time.perf_counter() - start,
        operation_count=len(module.operations), node_count=len(module.nodes), model_revision=module.model_revision)
    for owner, code in validate(module):
        module.finding('S4', code, owner)
    return module


def report(module, *, details=True):
    active = [op for op in module.operations.values() if op.active]
    return dict(schema='tilesight-operation-frontend/v1', stop_after='S4' if module.model_revision else 'S3',
        source_digest=module.source_digest, stages=module.stages,
        summary=dict(operations=len(module.operations), active_operations=len(active),
            contexts=len(module.contexts), loops=sum(n.kind == 'loop' for n in module.nodes.values()),
            ws_nodes=sum(n.ws_scope for n in module.nodes.values()),
            semantics=dict(Counter(op.semantics['kind'] for op in active)),
            operand_values=dict(Counter(o.resolved_value.state for op in active for o in op.operands)),
            operand_addresses=dict(Counter(o.address.state for op in active for o in op.operands)),
            unresolved_reasons=dict(Counter(f.reason for op in active for o in op.operands
                for f in (o.resolved_value, o.address) if f.state == 'unresolved')),
            contract_errors=validate(module)), findings=module.findings,
        module=payload(module) if details else None)
