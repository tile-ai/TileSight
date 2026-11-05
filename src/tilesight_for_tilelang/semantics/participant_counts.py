"""Workload-only unknown-selector estimate; never changes actor membership."""
from math import prod


def equality_count(predicates, axes, bounds, context):
    from tilelang import tvm
    t = tvm.tirx
    variables = tuple(a.variable for a in axes)

    def thread_vars(expr):
        found = set()
        t.stmt_functor.post_order_visit(expr, lambda n:
            found.add(n) if isinstance(n, t.Var) and n in variables else None)
        return found

    unknown = []
    for predicate in predicates:
        value = predicate.value
        if value is not None:
            if context.analyzer.can_prove(value):
                continue
            if context.analyzer.can_prove(t.Not(value)):
                return None, ()
            # A known logical-element predicate does not change physical count.
            if not thread_vars(value):
                continue
            return None, ()
        if predicate.partial_value is None:
            return None, ()
        from .expressions import _safe_value
        if (_safe_value(predicate.partial_value, context) and
                context.analyzer.can_prove(t.Not(predicate.partial_value))):
            return None, ()
        unknown.append(predicate.partial_value)
    if len(unknown) != 1 or not isinstance(unknown[0], t.EQ):
        return None, ()
    eq = unknown[0]
    left, right = thread_vars(eq.a), thread_vars(eq.b)
    if len(left) == 1 and not right:
        expression, variable = eq.a, next(iter(left))
    elif len(right) == 1 and not left:
        expression, variable = eq.b, next(iter(right))
    else:
        return None, ()

    def selector(expr):
        if isinstance(expr, t.Var) and expr.same_as(variable):
            return 0  # Unique absolute thread coordinate.
        if isinstance(expr, t.FloorMod) and isinstance(expr.a, t.Var) and expr.a.same_as(variable):
            return int(expr.b) if isinstance(expr.b, t.IntImm) and int(expr.b) > 0 else None
        if isinstance(expr, (t.Add, t.Sub)):
            a, b = thread_vars(expr.a), thread_vars(expr.b)
            if a and not b:
                return selector(expr.a)
            if b and not a:
                return selector(expr.b)
        return None

    period = selector(expression)
    if period is None:
        return None, ()
    axis = next(i for i, a in enumerate(axes) if a.variable.same_as(variable))
    lo, hi = bounds[axis]
    if hi <= lo:
        return None, ()
    groups = 1 if period == 0 else (hi - 1) // period - lo // period + 1
    count = groups * prod(end-start for i, (start,end) in enumerate(bounds) if i != axis)
    return count, ('unknown_equality_selector_assumed_uniform_and_one_legal_match_per_domain',)
