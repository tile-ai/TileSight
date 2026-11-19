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
        pending.extend(child for edge, child in current.children
                       if not current.selected_edge or edge == current.selected_edge)
    return False


def loop_source(q, d, read, ctx, region=False):
    edges = tuple(SourceEdge('entry' if i == 0 else 'carried', ref)
                  for i, ref in enumerate(d.input_refs))
    if len(edges) < 2:
        return SourceNode(d.definition_id, d.kind, edges, reason='loop_backedge_pending')
    loop = q.m.nodes[d.loop_ref]
    if (d.kind == 'loop_header' and loop.kind == 'loop' and read
            and str(q.m.expressions[read].dtype).startswith('int')):
        origin = q.session.writer_context(d.context_ref, ctx)
        lower = q.resolve(loop.expr_refs['lower'], origin, 'structure')
        axis = q.m.symbol_objects[loop.attributes['axis_id']]
        first = q.simplify(axis == lower.value, ctx) if lower.state == 'known' else None
        if type(first).__name__ == 'IntImm' and int(first):
            return SourceNode(d.definition_id, 'forward', edges[:1], coverage='exact')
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
    result = simple_affine_recurrence(q, definition, read, ctx, purpose)
    if result is not None:
        return result
    if len(definition.input_refs) == 2 and all(definition.input_refs):
        return nested_additive_recurrence(q, definition, read, ctx, purpose)
    return None


def simple_affine_recurrence(q, definition, read, ctx, purpose):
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


def nested_additive_recurrence(q, definition, read, ctx, purpose):
    """Summarize nested additive counters without replaying task iterations.

    An inner loop exit contributes its summed delta to its enclosing header.
    This is a query over definition edges, not an execution of arbitrary loops.
    Coordinate-guarded additive updates are summed as scalar formulas. Runtime
    data conditions, unknown effects, aliases and early exits stay unresolved.
    """
    dtype = str(read.dtype)
    if not dtype.startswith('int') or not dtype[3:].isdigit():
        return None
    loop = q.m.nodes[definition.loop_ref]
    if loop.kind != 'loop' or loop.attributes.get('axis_kind') != 'temporal_loop' or has_early_exit(q, loop):
        return None
    from .evaluate import memory_value
    from ..work.integrate import Integrator
    origin = q.session.writer_context(definition.context_ref, ctx)
    origins = [definition.definition_id]
    headers = {(d.loop_ref, d.symbol_ref): d for d in q.m.definitions.values() if d.kind == 'loop_header'}
    zero = q.t.const(0, read.dtype)

    def integrator(context):
        result = Integrator(q.m.symbol_objects)
        for axis in context.axes:
            lo, extent = axis['lower'], axis['extent']
            if lo.state == extent.state == 'known':
                try:
                    result.analyzer.bind(q.m.symbol_objects[axis['axis_id']],
                                         q.tvm.ir.Range(lo.value, extent.value))
                except (ValueError, TypeError, q.tvm.error.TVMError):
                    pass
        return result

    def delta(ref, base, guards, seen=frozenset()):
        if ref == base:
            return zero
        if ref is None or ref in seen or len(seen) >= 64:
            return None
        d = q.m.definitions[ref]
        dc = q.session.writer_context(d.context_ref, ctx)
        if dc.effective_model_guards != guards:
            # A task-validity guard can be true throughout the retained axis
            # domain. Prove that fact without assuming the guard itself, and
            # without borrowing facts asserted inside the conditional update.
            from dataclasses import replace
            if not set(guards) <= set(dc.effective_model_guards):
                return None
            proof = replace(dc, context_id=dc.context_id + '/recurrence-guards:' + origin.context_id,
                            effective_model_guards=guards, condition_facts=origin.condition_facts)
            if any(q.truth(r, p, proof) is not True
                   for r, p in dc.effective_model_guards if (r, p) not in guards):
                return None
        origins.append(ref)
        if d.kind == 'guarded_merge' and len(d.alternatives) == 2:
            (ga, ra), (gb, rb) = d.alternatives
            # Only a complete complementary if/else pair. A missing writer
            # maps to the reaching header; unknown definitions are not zero.
            common = set(ga) & set(gb)
            if any(q.truth(r, p, dc) is not True for r, p in common):
                return None
            left = [g for g in ga if g not in common]
            right = [g for g in gb if g not in common]
            if len(left) != 1 or len(right) != 1 or left[0][0] != right[0][0] or left[0][1] == right[0][1]:
                return None
            guard_ref, polarity = left[0]
            guard_ctx = q.session.writer_context(q.expression_contexts.get(guard_ref, d.context_ref), ctx)
            condition = q.resolve(guard_ref, guard_ctx, 'structure')
            if condition.state != 'known' or not hasattr(condition.value, 'dtype'):
                return None
            allowed = {q.m.symbol_objects[a['axis_id']] for a in guard_ctx.axes}
            invalid = []
            q.t.stmt_functor.post_order_visit(condition.value, lambda x: invalid.append(x)
                if isinstance(x, (q.t.BufferLoad, q.t.Call)) or isinstance(x, q.t.Var) and x not in allowed else None)
            if invalid:
                return None
            a = delta(ra, base, tuple(dict.fromkeys((*guards, *ga))), seen | {ref})
            b = delta(rb, base, tuple(dict.fromkeys((*guards, *gb))), seen | {ref})
            if a is None or b is None:
                return None
            if not polarity:
                a, b = b, a
            return q.t.Select(condition.value, a, b)
        if d.kind == 'loop_exit' and len(d.input_refs) == 2:
            nested = q.m.nodes[d.loop_ref]
            header = headers.get((d.loop_ref, d.symbol_ref))
            if not header or nested.kind != 'loop' or has_early_exit(q, nested):
                return None
            before = delta(d.input_refs[0], base, guards, seen | {ref})
            increment = delta(d.input_refs[1], header.definition_id, guards, seen | {ref})
            if before is None or increment is None:
                return None
            lo = q.resolve(nested.expr_refs['lower'], dc, 'structure')
            extent = q.resolve(nested.expr_refs['extent'], dc, 'structure')
            if lo.state != 'known' or extent.state != 'known':
                return None
            total = integrator(dc).run(increment, [dict(
                axis_id=nested.attributes['axis_id'], kind='temporal_loop',
                lower=lo.value, extent=extent.value, step=1)])
            # The integrator deliberately has no enclosing context. Its
            # max(extent, 0) can often be discharged here from outer bounds;
            # retaining it would hide an otherwise constant task increment.
            return q.simplify(before + total.value, dc) if total.state == 'known' else None
        if d.kind != 'store':
            return None
        expr = q.m.expressions[d.rhs_ref]
        if expr.opcode not in ('Add', 'Sub'):
            return None
        children = dict(expr.children)
        lhs = q.m.expressions[children['a']]
        if lhs.opcode != 'BufferLoad' or lhs.storage_ref != read.storage_ref:
            return None
        if match(q, read.expr_id, ctx, d.address_ref, dc) is not True or match(q, lhs.expr_id, dc, d.address_ref, dc) is not True:
            return None
        lctx = q.m.contexts.get(q.expression_contexts.get(lhs.expr_id))
        prior = delta(lctx.memory_env.get(read.storage_ref), base, guards, seen | {ref}) if lctx else None
        term = q.resolve(children['b'], dc, purpose)
        if prior is None or term.state != 'known' or not hasattr(term.value, 'dtype'):
            return None
        # A delta may depend on enclosing coordinates, never on the counter
        # or another unresolved runtime memory value.
        bad = []
        q.t.stmt_functor.post_order_visit(term.value, lambda x: bad.append(x) if isinstance(x, q.t.BufferLoad) else None)
        if bad:
            return None
        return prior + (term.value if expr.opcode == 'Add' else -term.value)

    header = headers.get((definition.loop_ref, definition.symbol_ref))
    if not header:
        return None
    increment = delta(definition.input_refs[1], header.definition_id, origin.effective_model_guards)
    if increment is None:
        return None
    initial = memory_value(q, definition.input_refs[0], read.expr_id, origin, purpose)
    if initial.state != 'known':
        return None
    lo = q.resolve(loop.expr_refs['lower'], origin, 'structure')
    extent = q.resolve(loop.expr_refs['extent'], origin, 'structure')
    if lo.state != 'known' or extent.state != 'known':
        return None
    symbol = q.m.symbol_objects[loop.attributes['axis_id']]
    count = extent.value if definition.kind == 'loop_exit' else symbol - lo.value
    summed = integrator(origin).run(increment, [dict(
        axis_id=loop.attributes['axis_id'], kind='temporal_loop', lower=lo.value, extent=count, step=1)])
    if summed.state != 'known':
        return None
    return Fact.known(q.simplify(initial.value + summed.value, ctx), ctx.context_id,
                      tuple(dict.fromkeys((*origins, *initial.origins))))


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

