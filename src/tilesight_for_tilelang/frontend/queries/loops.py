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


def previous_overwrite(q, definition, read, ctx, purpose):
    """Read an unconditional preceding-iteration store, without loop replay.

    A missing entry value is irrelevant only when the reader's own context
    proves that a previous iteration exists. Keep the source backedge intact.
    """
    if definition.kind!='loop_header' or len(definition.input_refs)!=2:return None
    back=q.m.definitions.get(definition.input_refs[1])
    loop=q.m.nodes[definition.loop_ref]
    if (not back or back.kind!='store' or loop.kind!='loop'
            or loop.attributes.get('axis_kind')!='temporal_loop' or has_early_exit(q,loop)):return None
    dctx=q.m.contexts[definition.context_ref];bctx=q.m.contexts[back.context_ref]
    if dctx.effective_model_guards!=bctx.effective_model_guards:return None
    axis=loop.attributes['axis_id'];symbol=q.m.symbol_objects[axis]
    lower=q.resolve(loop.expr_refs['lower'],dctx,'structure')
    if lower.state!='known':return None
    exists=q.simplify(symbol>lower.value,ctx)
    if type(exists).__name__!='IntImm' or not int(exists):return None
    # Resolve the writer at its own coordinate, not at a reader's selected
    # coordinate. Shift only after its RHS and address have been resolved.
    from dataclasses import replace
    bctx=replace(bctx,context_id=bctx.context_id+'/previous-overwrite:'+ctx.context_id,
                 coordinate_bindings={s:v for s,v in ctx.coordinate_bindings.items() if s!=axis})
    rhs=q.resolve(back.rhs_ref,bctx,purpose)
    a,b=q.address(read.expr_id,ctx),q.address(back.address_ref,bctx)
    if rhs.state!='known' or any(f.state!='known' for f in (a,b)):return None
    av,bv=a.value,b.value
    if av['storage_ref']!=bv['storage_ref'] or not q.same_layout(q.m.views[av['view_ref']],q.m.views[bv['view_ref']]):return None
    expressions=[rhs.value,*bv['offsets']]
    allowed={symbol,*[q.m.symbol_objects[x['axis_id']] for x in dctx.axes]}
    allowed.update(q.m.symbol_objects[s] for s,v in q.m.symbols.items() if v.get('input') and s in q.m.symbol_objects)
    bad=[]
    def inspect(x):
        if isinstance(x,q.t.BufferLoad) or isinstance(x,q.t.Var) and x not in allowed:bad.append(x)
        if isinstance(x,q.t.Call):bad.append(x)
    for expr in expressions:
        if not hasattr(expr,'dtype'):return None
        q.t.stmt_functor.post_order_visit(expr,inspect)
    if bad:return None
    shift=lambda expr:q.t.stmt_functor.substitute(expr,{symbol:symbol-1})
    if len(av['offsets'])!=len(bv['offsets']):return None
    for x,y in zip(av['offsets'],bv['offsets']):
        equal=q.simplify(x==shift(y),ctx)
        if type(equal).__name__!='IntImm' or not int(equal):return None
    return Fact.known(q.simplify(shift(rhs.value),ctx),ctx.context_id,
                      tuple(dict.fromkeys((definition.definition_id,back.definition_id,*rhs.origins))))


def minmax_reduction(q, definition, read, ctx, purpose):
    """Fold a bounded integer min/max of independent inputs, not loop replay.

    Only the queried scalar cell is summarized. Other loop-carried state,
    conditional updates and early exits are outside this rule. Source graph
    entry/carried edges and module contexts remain unchanged.
    """
    if len(definition.input_refs) != 2 or not all(definition.input_refs):return None
    entry,back=(q.m.definitions[r] for r in definition.input_refs)
    loop=q.m.nodes[definition.loop_ref]
    if (entry.kind!='store' or back.kind!='store' or loop.kind!='loop'
            or loop.attributes.get('axis_kind')!='temporal_loop' or has_early_exit(q,loop)):
        return None
    dctx=q.session.writer_context(definition.context_ref,ctx)
    bctx=q.session.writer_context(back.context_ref,ctx)
    if dctx.effective_model_guards!=bctx.effective_model_guards:return None
    expression=q.m.expressions[back.rhs_ref]
    if expression.opcode not in ('Min','Max') or not str(expression.dtype).startswith(('int','uint')):
        return None
    children=[q.m.expressions[r] for _,r in expression.children]
    if len(children)!=2:return None
    carried=[e for e in children if e.opcode=='BufferLoad' and e.storage_ref==read.storage_ref]
    if len(carried)!=1:return None
    source=carried[0];term=next(e for e in children if e is not source)
    origin=q.m.contexts.get(q.expression_contexts.get(source.expr_id))
    reaching=q.m.definitions.get(origin.memory_env.get(read.storage_ref)) if origin else None
    if not reaching or reaching.kind!='loop_header' or reaching.loop_ref!=definition.loop_ref:return None
    addresses=[q.address(r,c) for r,c in (
        (source.expr_id,bctx),(entry.address_ref,q.session.writer_context(entry.context_ref,ctx)),
        (back.address_ref,bctx),(read.expr_id,ctx))]
    if any(a.state!='known' or len(a.value['offsets'])!=1
           or type(a.value['offsets'][0]).__name__!='IntImm' or int(a.value['offsets'][0])!=0
           for a in addresses):return None
    if any(not q.same_layout(q.m.views[a.value['view_ref']],q.m.views[addresses[0].value['view_ref']])
           for a in addresses):return None
    changed={d.symbol_ref for d in q.m.definitions.values()
             if d.kind=='loop_header' and d.loop_ref==definition.loop_ref}
    pending=[term.expr_id];visited=set()
    while pending:
        ref=pending.pop()
        if ref in visited:continue
        visited.add(ref);e=q.m.expressions[ref]
        if e.storage_ref in changed:return None
        if e.symbol_ref:
            origin=q.m.contexts.get(q.expression_contexts.get(ref),bctx)
            alias=q.m.definitions.get(origin.lexical_env.get(e.symbol_ref))
            if alias:
                if alias.kind!='bind':return None
                pending.append(alias.rhs_ref)
        pending.extend(r for _,r in e.children)
    lower=q.resolve(loop.expr_refs['lower'],dctx,'structure')
    extent=q.resolve(loop.expr_refs['extent'],dctx,'structure')
    if any(f.state!='known' or type(f.value).__name__!='IntImm' for f in (lower,extent)):return None
    lo,n=int(lower.value),int(extent.value)
    if definition.kind=='loop_header':
        offset=q.simplify(q.m.symbol_objects[loop.attributes['axis_id']]-lower.value,ctx)
        if type(offset).__name__!='IntImm' or not 0<=int(offset)<=n:return None
        n=int(offset)
    if not 0<=n<=min(256,q.session.budget.coordinates):return None
    initial=q.resolve(entry.rhs_ref,q.session.writer_context(entry.context_ref,ctx),purpose)
    if initial.state!='known' or not hasattr(initial.value,'dtype'):return None
    result=initial.value;origins=[definition.definition_id,entry.definition_id,back.definition_id]
    combine=q.t.Min if expression.opcode=='Min' else q.t.Max
    for coordinate in range(lo,lo+n):
        bound=q.session.bound_context(bctx,((loop.attributes['axis_id'],coordinate),))
        value=q.resolve(term.expr_id,bound,purpose)
        if value.state!='known' or not hasattr(value.value,'dtype'):return None
        result=q.simplify(combine(result,value.value),bound)
        origins.extend(value.origins)
    return Fact.known(result,ctx.context_id,tuple(dict.fromkeys(origins)))

