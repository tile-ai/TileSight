"""Loop source summaries. No iteration replay or branch-selection policy."""
from .contracts import SourceEdge, SourceNode
from ..contracts import Fact
from .access import match


def has_early_exit(q, node):
    pending = [node.node_id]
    while pending:
        current = q.m.nodes[pending.pop()]
        if current.kind in ('unsupported', 'while') or any(q.m.operations[o].semantics['opcode'] == 'tl.loop_break'
                                               for o in current.operation_refs):
            return True
        pending.extend(child for _, child in current.children)
    return False


def loop_source(q, d, read, ctx, region=False):
    edges = tuple(SourceEdge('entry' if i == 0 else 'carried', ref)
                  for i, ref in enumerate(d.input_refs))
    if len(edges) < 2:
        return SourceNode(d.definition_id, d.kind, edges, reason='loop_backedge_pending')
    loop = q.m.nodes[d.loop_ref]
    if loop.kind == 'while':
        if loop.attributes.get('empty_iteration_domain') and d.kind == 'loop_exit':
            return SourceNode(d.definition_id, 'forward', edges[:1], coverage='exact')
        return SourceNode(d.definition_id, d.kind, edges, reason='conditional_loop_extent_unresolved')
    if d.kind != 'loop_exit' or loop.attributes.get('axis_kind') != 'temporal_loop':
        return SourceNode(d.definition_id, d.kind, edges, reason='symbolic_recurrence')
    dctx = q.session.writer_context(d.context_ref, ctx)
    count = q.resolve(loop.expr_refs['extent'], dctx, 'structure')
    lower = q.resolve(loop.expr_refs['lower'], dctx, 'structure')
    if count.state != 'known' or type(count.value).__name__ != 'IntImm':
        return SourceNode(d.definition_id, d.kind, edges, reason='loop_extent_unresolved')
    if int(count.value) == 0:
        return SourceNode(d.definition_id, 'forward', edges[:1], coverage='exact')
    if (int(count.value) > 0 and lower.state == 'known' and type(lower.value).__name__ == 'IntImm'
            and read and not region and not has_early_exit(q, loop)):
        back = q.m.definitions.get(d.input_refs[1])
        if back and back.kind == 'store':
            bctx = q.session.writer_context(back.context_ref, ctx)
            # A store nested in an unselected conditional is not unconditional.
            if bctx.effective_model_guards == dctx.effective_model_guards:
                bindings = ((loop.attributes['axis_id'], int(lower.value) + int(count.value) - 1),)
                bctx = q.session.bound_context(bctx, bindings)
                if match(q, read, ctx, back.address_ref, bctx) is True:
                    return SourceNode(d.definition_id, 'last_write',
                        (SourceEdge('carried', back.definition_id, bindings=bindings),), coverage='exact')
    return SourceNode(d.definition_id, d.kind, edges, reason='symbolic_recurrence')


def affine_recurrence(q, definition, read, ctx, purpose):
    """A proved scalar x=x+c recurrence, without replaying any iteration."""
    if len(definition.input_refs) != 2 or not all(definition.input_refs):
        return None
    entry, back = (q.m.definitions[r] for r in definition.input_refs)
    if entry.kind != 'store' or back.kind != 'store':
        return None
    dctx, bctx = q.m.contexts[definition.context_ref], q.m.contexts[back.context_ref]
    if dctx.effective_model_guards != bctx.effective_model_guards:
        return None
    initial = q.resolve(entry.rhs_ref, q.m.contexts[entry.context_ref], purpose)
    if initial.state != 'known':
        return None
    expression = q.m.expressions[back.rhs_ref]
    if expression.opcode not in ('Add', 'Sub'):
        return None
    children = dict(expression.children)
    left, right = q.m.expressions[children['a']], q.m.expressions[children['b']]
    if left.opcode != 'BufferLoad' or left.storage_ref != read.storage_ref:
        return None
    origin_id = q.expression_contexts.get(left.expr_id)
    reaching = q.m.contexts[origin_id].memory_env.get(read.storage_ref) if origin_id else None
    reaching_definition = q.m.definitions.get(reaching)
    if (reaching_definition is None or reaching_definition.kind != 'loop_header'
            or reaching_definition.loop_ref != definition.loop_ref):
        return None
    loop = q.m.nodes[definition.loop_ref]
    if loop.kind == 'while':
        return None
    if loop.attributes['axis_kind'] != 'temporal_loop':
        return None
    source_address = q.address(left.expr_id, bctx)
    entry_address = q.address(entry.address_ref, q.m.contexts[entry.context_ref])
    update_address = q.address(back.address_ref, bctx)
    read_address = q.address(read.expr_id, ctx)
    addresses = (source_address, entry_address, update_address, read_address)
    if not all(a.state == 'known' for a in addresses):
        return None
    # Scalar-cell rule only. No guessing array-element recurrence aliasing.
    if any(len(a.value['offsets']) != 1 or type(a.value['offsets'][0]).__name__ != 'IntImm'
           or int(a.value['offsets'][0]) != 0 for a in addresses):
        return None
    if any(not q.same_layout(q.m.views[a.value['view_ref']],
                               q.m.views[addresses[0].value['view_ref']]) for a in addresses):
        return None
    delta = q.resolve(right.expr_id, bctx, purpose)
    if delta.state != 'known' or type(delta.value).__name__ != 'IntImm':
        return None
    lower = q.resolve(loop.expr_refs['lower'], dctx, 'structure')
    extent = q.resolve(loop.expr_refs['extent'], dctx, 'structure')
    if lower.state != 'known' or extent.state != 'known':
        return None
    factor = extent.value if definition.kind == 'loop_exit' else q.m.symbol_objects[loop.attributes['axis_id']] - lower.value
    step = delta.value if expression.opcode == 'Add' else -delta.value
    return Fact.known(q.simplify(initial.value + factor * step, ctx), ctx.context_id,
                      (definition.definition_id, entry.definition_id, back.definition_id))

