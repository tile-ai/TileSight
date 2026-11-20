"""Value projections of collectives, independent of cost and scheduling.

Only an already-proved uniform payload is folded. A shuffle does not publish
shared memory or make an unresolved payload constant.
"""
from dataclasses import replace
from ..contracts import Fact


def uniform_shuffle(q, expression, ctx, purpose):
    from ..semantics import call_name
    name = call_name(expression.raw)
    arity = 4 if name == 'tl.shfl_sync' else 5 if name == 'tirx.tvm_warp_shuffle' else None
    if arity is None or len(expression.raw.args) != arity:
        return None
    op = q.sources.call_operations.get(expression.expr_id)
    if op is None or op.participants.state != 'known' or not op.execution_context_ref:
        return None
    domain = op.participants.value or {}
    if not domain.get('exact_membership_when_active') or domain.get('joint_guards'):
        return None
    origin = q.m.contexts[op.execution_context_ref]
    axes = [a for a in origin.axes if a['kind'] == 'physical_thread']
    x = [i for i, a in enumerate(axes) if a.get('tag') == 'threadIdx.x']
    if len(x) != 1:
        return None
    x = x[0]
    ranges = []
    for i, axis in enumerate(axes):
        lo, n = axis['lower'], axis['extent']
        if any(f.state != 'known' or type(f.value).__name__ not in ('IntImm', 'int') for f in (lo, n)):
            return None
        lo, n = int(lo.value), int(n.value)
        if n <= 0 or (i != x and (lo != 0 or n != 1)):
            return None
        ranges.append(range(lo, lo+n))
    points = domain.get('exact_points')
    if points is None:
        if (not domain.get('full_cta_when_active') or ranges[x].start % 32
                or len(ranges[x]) % 32):
            return None
    else:
        warps = {}
        for point in points:
            warps.setdefault(point[x] // 32, set()).add(point[x] % 32)
        if not warps or any(lanes != set(range(32)) for lanes in warps.values()):
            return None
    # Query specialization at a single reader lane must not turn that lane's
    # value into a purported warp-uniform payload. Start at the call context
    # and carry only non-thread coordinates into the uniformity query.
    physical = {a['axis_id'] for a in axes}
    bindings = {s: v for s, v in ctx.coordinate_bindings.items() if s not in physical}
    origin = replace(origin, coordinate_bindings={s: v for s, v in origin.coordinate_bindings.items()
                                                 if s not in physical},
                     context_id=origin.context_id+'/shuffle-uniform')
    uniform = q.session.bound_context(origin, bindings)
    children = dict(expression.children)
    values = [q.resolve(children['arg:'+str(i)], uniform, purpose) for i in range(arity)]
    if any(v.state != 'known' or type(v.value).__name__ != 'IntImm' for i, v in enumerate(values) if i != 1):
        return None
    mask, selector, width = (int(values[i].value) for i in (0, 2, 3))
    if mask not in (-1, 0xffffffff) or width not in (1, 2, 4, 8, 16, 32) or not 0 <= selector < width:
        return None
    if arity == 5 and int(values[4].value) != 32:
        return None
    value = values[1]
    if value.state != 'known' or not hasattr(value.value, 'dtype'):
        return None
    # Uniformity is independent of numeric evaluation. A task coordinate or
    # launch input may remain symbolic, provided the complete payload has been
    # resolved and contains neither lane coordinates nor memory/call results.
    # Inspect the un-specialized call context so binding a reader lane cannot
    # manufacture a uniform value out of a per-lane expression.
    from ..extraction import key
    allowed = {key(q.m.symbol_objects[a['axis_id']]) for a in origin.axes
               if a['kind'] != 'physical_thread'}
    allowed.update(key(q.m.symbol_objects[s]) for s, row in q.m.symbols.items()
                   if row.get('input') and s in q.m.symbol_objects)
    invalid = []
    def inspect(node):
        kind = type(node).__name__
        if (kind in ('BufferLoad', 'Call') or
                kind in ('Var', 'SizeVar') and key(node) not in allowed):
            invalid.append(node)
    q.t.stmt_functor.post_order_visit(q.t.Evaluate(value.value), inspect)
    if invalid:
        return None
    return Fact('known', value.value, value.certainty, ctx.context_id,
                origins=tuple(dict.fromkeys((expression.expr_id,)+value.origins)))
