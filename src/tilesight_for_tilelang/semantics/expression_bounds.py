"""Finite caps over resolver products; no IR traversal or definition replay.

Unknown integer leaves retain their dtype range. A dtype maximum alone is not
an explicit cap. Every arithmetic step must fit its result dtype, so modular
overflow is never silently interpreted as unbounded integer arithmetic.
"""
from dataclasses import dataclass
import re

from .contracts import ExpressionUpperBound


@dataclass(frozen=True)
class _Range:
    lower: int
    upper: int
    capped: bool = False
    rules: tuple = ()


def explicit_upper_bound(result, query_ref):
    """Preserve unknown values while extracting a source-visible finite cap."""
    if result.status not in ('runtime', 'unresolved') or result.value is None:
        return None
    from tilelang import tvm
    t = tvm.tirx

    def limits(expr):
        dtype = str(getattr(expr, 'dtype', ''))
        match = re.fullmatch(r'(u?int)(8|16|32|64)', dtype)
        if not match:
            return None
        unsigned, bits = match[1] == 'uint', int(match[2])
        return (0, (1 << bits)-1) if unsigned else (-(1 << (bits-1)), (1 << (bits-1))-1)

    def fit(expr, lo, hi, parts=(), rule=None, capped=None):
        domain = limits(expr)
        if domain is None or lo > hi or not domain[0] <= lo <= hi <= domain[1]:
            return None
        return _Range(lo, hi, any(p.capped for p in parts) if capped is None else capped,
            tuple(dict.fromkeys((*[r for p in parts for r in p.rules], *((rule,) if rule else ())))))

    def visit(expr):
        domain = limits(expr)
        if domain is None:
            return None
        if isinstance(expr, t.IntImm):
            return fit(expr, int(expr), int(expr))
        if isinstance(expr, t.Var):
            return _Range(*domain, rules=('dtype_range:' + str(expr.dtype),))
        if isinstance(expr, t.Cast):
            value = visit(expr.value)
            return None if value is None else fit(expr, value.lower, value.upper, (value,), 'lossless_cast')
        if not isinstance(expr, (t.Min, t.Max, t.Add, t.Sub, t.Mul, t.FloorDiv)):
            return None
        a, b = visit(expr.a), visit(expr.b)
        if a is None or b is None:
            return None
        parts = (a, b)
        if isinstance(expr, t.Min):
            cap = a.capped or b.capped or a.lower == a.upper or b.lower == b.upper
            return fit(expr, min(a.lower, b.lower), min(a.upper, b.upper), parts, 'minimum_cap', cap)
        if isinstance(expr, t.Max):
            # A floor from max(x, C) does not cap x. Both operand upper bounds
            # must already be capped or exact before this propagates a cap.
            cap = (a.capped or a.lower == a.upper) and (b.capped or b.lower == b.upper)
            return fit(expr, max(a.lower, b.lower), max(a.upper, b.upper), parts, 'maximum_of_bounds', cap)
        if isinstance(expr, t.Add):
            return fit(expr, a.lower+b.lower, a.upper+b.upper, parts, 'addition_no_overflow')
        if isinstance(expr, t.Sub):
            return fit(expr, a.lower-b.upper, a.upper-b.lower, parts, 'subtraction_no_overflow')
        if isinstance(expr, t.Mul):
            products = (a.lower*b.lower, a.lower*b.upper, a.upper*b.lower, a.upper*b.upper)
            return fit(expr, min(products), max(products), parts, 'multiplication_no_overflow')
        if b.lower != b.upper or b.lower <= 0:
            return None
        return fit(expr, a.lower//b.lower, a.upper//b.lower, parts, 'positive_floor_division:' + str(b.lower))

    value = visit(result.value)
    if value is None or not value.capped or value.upper < 0:
        return None
    return ExpressionUpperBound(value.lower, value.upper, query_ref, str(result.value), str(result.value.dtype),
        value.rules, result.reference_ids, result.definition_ids)
