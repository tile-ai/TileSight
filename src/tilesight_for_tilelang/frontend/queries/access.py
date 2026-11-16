"""Element matching shared by value, effect and provenance queries."""


def comparable_coordinate(q, value, a_ctx, b_ctx):
    """Unresolved memory values must not cancel across definition versions."""
    if not hasattr(value, 'dtype'):
        return False
    from ..extraction import key
    common = {a['axis_id'] for a in a_ctx.axes} & {a['axis_id'] for a in b_ctx.axes}
    allowed = {key(v) for sid, v in q.m.symbol_objects.items()
               if sid in common or q.m.symbols.get(sid, {}).get('input')}
    bad = []
    def inspect(node):
        if isinstance(node, (q.t.BufferLoad, q.t.Call)):
            bad.append(node)
        if isinstance(node, q.t.Var) and key(node) not in allowed:
            bad.append(node)
    q.t.stmt_functor.post_order_visit(value, inspect)
    return not bad


def match(q, read, read_ctx, store, store_ctx, *, independent_threads=False):
    a, b = q.address(read, read_ctx), q.address(store, store_ctx)
    if not isinstance(a.value, dict) or not isinstance(b.value, dict):
        return None
    av, bv = a.value, b.value
    if av.get('storage_ref') is None or bv.get('storage_ref') is None:
        return None
    if av['storage_ref'] != bv['storage_ref']:
        return False
    if av.get('view_ref') is None or bv.get('view_ref') is None:
        return None
    if not q.same_layout(q.m.views[av['view_ref']], q.m.views[bv['view_ref']]):
        return None
    if len(av['offsets']) != len(bv['offsets']):
        return None
    if not av['offsets']:
        return None
    # A publication reader and writer need not be the same lane. Keep writer
    # coordinates independent; proven singleton bindings are already constants.
    rename = {q.m.symbol_objects[a['axis_id']]: q.t.Var('writer_' + a['axis_id'],
              str(q.m.symbol_objects[a['axis_id']].dtype)) for a in store_ctx.axes
              if a['kind'] == 'physical_thread'} if independent_threads else {}
    differences = [q.simplify(x - q.t.stmt_functor.substitute(y, rename), read_ctx) if
                   (a.state == 'known' or comparable_coordinate(q, x, read_ctx, store_ctx)) and
                   (b.state == 'known' or comparable_coordinate(q, y, read_ctx, store_ctx)) and
                   hasattr(x, 'dtype') and hasattr(y, 'dtype') else None
                   for x, y in zip(av['offsets'], bv['offsets'])]
    if all(type(v).__name__ == 'IntImm' and int(v) == 0 for v in differences):
        return True
    # Equal coordinates alias even with explicit strides. Different coordinates
    # are not a disjointness proof for a possibly noninjective strided view.
    if av['strides']:
        return None
    if any(type(v).__name__ == 'IntImm' and int(v) != 0 for v in differences):
        return False
    return None


def covers(q, target, read, ctx, read_ctx):
    if not read:
        return False
    a, b = q.address(target, ctx), q.address(read, read_ctx)
    if not isinstance(a.value, dict) or not isinstance(b.value, dict):
        return False
    av, bv = a.value, b.value
    if av.get('storage_ref') is None or bv.get('storage_ref') is None:
        return False
    if av['storage_ref'] != bv['storage_ref']:
        return False
    if av.get('view_ref') is None or bv.get('view_ref') is None:
        return False
    if not q.same_layout(q.m.views[av['view_ref']], q.m.views[bv['view_ref']]):
        return False
    offsets, point = av['offsets'], bv['offsets']
    extents = av.get('extents') or tuple(q.t.IntImm('int32', 1) for _ in offsets)
    if not offsets or len(offsets) != len(point) or len(extents) != len(point):
        return False
    return all(hasattr(x, 'dtype') and hasattr(y, 'dtype') and
        (a.state == 'known' or comparable_coordinate(q, x, ctx, read_ctx)) and
        (b.state == 'known' or comparable_coordinate(q, y, ctx, read_ctx)) and
        type(n).__name__ == 'IntImm' and int(n) > 0 and (
        q.tvm.ir.structural_equal(x, y) or (
            type(x).__name__ == type(y).__name__ == 'IntImm' and int(x) <= int(y) < int(x) + int(n)))
        for x, y, n in zip(offsets, point, extents))


def singleton_actor(q, ctx):
    actor = []
    for a in ctx.axes:
        if a['kind'] == 'logical_element':
            if a['extent'].state != 'known' or type(a['extent'].value).__name__ != 'IntImm' or int(a['extent'].value) != 1:
                return None
        if a['kind'] != 'physical_thread':
            continue
        value = q.simplify(q.m.symbol_objects[a['axis_id']], ctx)
        if type(value).__name__ != 'IntImm':
            from contextlib import ExitStack
            analyzer = q.analyzer(ctx)
            with ExitStack() as stack:
                for fact in ctx.condition_facts:
                    stack.enter_context(analyzer.constraint_scope(fact))
                bound = analyzer.const_int_bound(value)
            if int(bound.min_value) == int(bound.max_value):
                value = q.t.IntImm('int32', int(bound.min_value))
        if type(value).__name__ != 'IntImm':
            if a['extent'].state != 'known' or type(a['extent'].value).__name__ != 'IntImm' or int(a['extent'].value) != 1:
                return None
            value = a['lower'].value
        if type(value).__name__ != 'IntImm':
            return None
        actor.append((a['axis_id'], int(value)))
    return tuple(actor)


def same_actor_visible(q, storage, ctx, previous=None, read=None):
    if storage['scope'].startswith('local'):
        return True
    if not storage['scope'].startswith('shared'):
        return False
    actor = singleton_actor(q, ctx)
    if actor is None:
        return False
    # A current singleton writer does not erase a competing previous actor.
    # Inspect all branch arms here, not merely the current thread's arm.
    seen, pending = set(), [previous]
    while pending:
        did = pending.pop()
        if not did or did in seen:
            continue
        seen.add(did)
        if len(seen) > q.session.budget.definitions:
            return False
        d = q.m.definitions[did]
        before = q.m.contexts[d.context_ref]
        if d.kind == 'publication':
            continue
        if d.kind == 'store':
            if singleton_actor(q, before) != actor and (
                    not read or match(q, read, ctx, d.address_ref, before) is not False):
                return False
            pending.append(before.memory_env.get(d.symbol_ref))
        elif d.kind == 'guarded_merge':
            pending.extend(r for _, r in d.alternatives)
        elif d.kind in ('loop_header', 'loop_exit'):
            # Incomplete backedges are not evidence of no competing writer.
            if len(d.input_refs) != 2:
                return False
            pending.extend(d.input_refs)
        else:
            return False
    return True


def publication_reaches(q, target, read, ctx):
    """Prove a snapshot remains current for this element, not the whole buffer."""
    storage = q.m.definitions[target].symbol_ref
    pending = [(ctx.memory_env.get(storage), ctx)]
    seen = set()
    while pending:
        did, state = pending.pop()
        token = (did, state.context_id)
        if token in seen:
            continue
        seen.add(token)
        if len(seen) > q.session.budget.definitions or not did:
            return False
        if did == target:
            if storage in state.unpublished_shared:
                return False
            continue
        d = q.m.definitions[did]
        before = q.m.contexts[d.context_ref]
        if d.kind == 'publication':
            # A later completed snapshot can delegate untouched elements.
            pending.append((d.input_refs[0], before))
        elif d.kind == 'store' and match(q, read, ctx, d.address_ref, before) is False:
            pending.append((before.memory_env.get(storage), before))
        else:
            return False
    return True
