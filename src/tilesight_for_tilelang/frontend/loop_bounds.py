"""S4's finite-upper-bound model for unresolved ordinary counted loops.

Source expressions stay intact. This assumption is a scheduling/count domain,
not evidence about the values produced on exiting the source loop.
"""


def finite_upper_bound(query, fact, ctx, ref=None, *, evidence=None):
    t = query.t
    expr = fact.value
    if fact.state == 'known' or not hasattr(expr, 'dtype'):
        return None
    if ref is not None:
        from .queries.input_length_bounds import input_length_bound
        bound = input_length_bound(query, ref, ctx)
        if bound is not None and bound['range'][0] >= 0:
            if evidence is not None:
                evidence.extend(bound['evidence'])
            return bound['range'][1]
    if ref is not None and fact.value_range is None:
        from .queries.bounds import bound_expression
        expr = bound_expression(query, ref, ctx)
    dtype = query.tvm.DataType(str(expr.dtype))
    if not str(expr.dtype).startswith(('int', 'uint')) or dtype.lanes != 1:
        return None
    analyzer = query.analyzer(ctx)
    caps, unsafe = [], []
    def inspect(node):
        if isinstance(node, t.Min) and any(isinstance(v, t.IntImm) for v in (node.a, node.b)):
            caps.append(node)
        if isinstance(node, (t.Add, t.Sub, t.Mul, t.Cast)):
            name = str(node.dtype)
            if not name.startswith(('int', 'uint')):
                unsafe.append(node)
                return
            typ = query.tvm.DataType(name)
            signed = name.startswith('int')
            lo = -(1 << (typ.bits - 1)) if signed else 0
            hi = (1 << (typ.bits - int(signed))) - 1
            bound = analyzer.const_int_bound(node.value if isinstance(node, t.Cast) else node)
            if bound.min_value < lo or bound.max_value > hi:
                unsafe.append(node)
    t.stmt_functor.post_order_visit(expr, inspect)
    # A machine dtype limit is not an application-level trip-count bound.
    if unsafe or not caps and fact.value_range is None:
        return None
    upper = int(fact.value_range[1]) if fact.value_range is not None else int(analyzer.const_int_bound(expr).max_value)
    maximum = (1 << (dtype.bits - int(str(expr.dtype).startswith('int')))) - 1
    if upper < 0 or upper >= maximum:
        return None
    return upper
