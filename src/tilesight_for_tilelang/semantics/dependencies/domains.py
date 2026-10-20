"""Exact conditional boxes; no branch-state join or participant scheduling.

One resolver owns known-value expansion and finite-width checks. Complete unions
are disjoint. Unsupported compositions retain their entire original predicate.
"""

from dataclasses import replace

from ...errors import Refusal
from ..contracts import DomainPartition
from .regions import _integer, _safe, _same, _true


def _tir():
    from tilelang import tvm
    return tvm, tvm.tirx


def fork(domain, **changes):
    return replace(domain, expression_context=domain.expression_context.fork(), **changes)


def with_range(domain, variable, begin, extent):
    tvm, t = _tir()
    # Analyzer.bind substitutes the minimum when extent == 1. Preserve the
    # variable dtype at that boundary; Python ints otherwise become int32.
    # Extents are mathematical counts (e.g. 256 values of uint8), not values
    # that must fit the variable's dtype.
    bounds = tvm.ir.Range.from_min_extent(t.IntImm(variable.dtype, begin), t.IntImm('int64', extent))
    ctx = domain.expression_context.fork(range_overrides={variable: bounds})
    if variable not in ctx.ranges:
        ctx.bind_range(variable, bounds)
    return replace(domain, expression_context=ctx, empty=domain.empty or extent == 0)


def _safe_value(expr, context):
    _, t = _tir()
    if isinstance(expr, (t.EQ, t.NE, t.LT, t.LE, t.GT, t.GE)):
        return _safe(expr.a, context) and _safe(expr.b, context)
    if isinstance(expr, (t.And, t.Or)):
        return _safe_value(expr.a, context) and _safe_value(expr.b, context)
    if isinstance(expr, t.Not):
        return _safe_value(expr.a, context)
    if isinstance(expr, t.Var) and str(expr.dtype) == 'bool':
        return True
    return _safe(expr, context)


def expand_preserving_evaluation(expr, domain):
    """Shared expansion with original load-index/predicate checks.

    Callers must still validate the returned arithmetic before interpreting it;
    resolve does so for ordinary expressions, synchronization checks its small
    guarded-count/parity vocabulary. Neither caller may bypass load evaluation.
    """
    _, t = _tir()
    if type(expr) is bool:
        expr = t.const(expr, 'bool')
    if type(expr) is int:
        return expr, ''
    ctx = domain.expression_context.fork()
    bound = t.stmt_functor.substitute(expr, ctx.vmap)
    loads = []
    t.stmt_functor.post_order_visit(bound,
        lambda x: loads.append(x) if isinstance(x, t.BufferLoad) else None)
    for load in loads:
        # _content simplifies indices internally: check the original arithmetic
        # first, even when it could algebraically cancel to a constant.
        predicate = getattr(load, 'predicate', None)
        if (any(not _safe(i, ctx) for i in load.indices) or
                (predicate is not None and not _safe_value(predicate, ctx))):
            return None, 'load_index_or_predicate_not_interpreted'
    try:
        value = ctx.subst(expr, preserve_evaluation=True, symbolic=True)
    except Refusal as error:
        if error.code not in ('SCALAR_STATE_UNSUPPORTED', 'SCALAR_STATE_UNRESOLVED'):
            raise
        return None, 'value_not_interpreted:' + error.code + ':' + error.message
    return value, ''


def resolve(expr, domain):
    """Expand existing bindings without simplifying away unchecked evaluation."""
    value, reason = expand_preserving_evaluation(expr, domain)
    if reason or type(value) is int:
        return value, reason
    if not _safe_value(value, domain.expression_context):
        return None, 'expression_not_interpreted_without_safe_expansion'
    return value, ''


def capture_value(expr, domain):
    """Retain a lexical data value; do not certify it as control or an index.

    Expansion preserves load evaluation. Calls are checked before and after
    alias expansion, including annotation operands, with the shared vocabulary.
    No definition is created here; the recursive binder owns that transition.
    """
    from tvm_ffi.container import Array, Map
    from ..operations import _op_name, pure_value_call
    _, t = _tir()

    def call_gap(value):
        pending = [value]
        while pending:
            part = pending.pop()
            if isinstance(part, (tuple, list, Array)):
                pending.extend(part)
            elif isinstance(part, (dict, Map)):
                pending.extend(part.values())
            elif isinstance(part, t.PrimExpr):
                expanded, reason = expand_preserving_evaluation(part, domain)
                if reason:
                    return reason
                calls = []
                for expression in (part, expanded):
                    t.stmt_functor.post_order_visit(
                        expression, lambda node: calls.append(node) if isinstance(node, t.Call) else None)
                for call in calls:
                    name = _op_name(call)
                    if not pure_value_call(name):
                        return 'definition_call_not_value_only:' + name
                    pending.append(getattr(call, 'annotations', None))
        return ''

    reason = call_gap(expr)
    if reason:
        return None, reason
    return expand_preserving_evaluation(expr, domain)


def constant(expr, domain):
    value, reason = resolve(expr, domain)
    if reason:
        return None
    if type(value) is int:
        return value
    return _integer(domain.expression_context.analyzer.simplify(value))


def domain_gaps(domain):
    if domain.empty:
        return domain.gaps
    unresolved = any(not _true(p, domain.expression_context) for p in domain.predicates)
    return domain.gaps + (('conditional_domain_not_rectangular',) if unresolved else ())


def _unknown(domain, predicate, reason):
    return DomainPartition(unresolved=(fork(domain,
        predicates=domain.predicates + (predicate,), gaps=domain.gaps + (reason,)),))


def _atom(domain, predicate):
    _, t = _tir()
    ctx = domain.expression_context
    if _true(predicate, ctx):
        return (domain,)
    if _true(t.Not(predicate), ctx):
        return ()
    operators = (t.LT, t.LE, t.GT, t.GE, t.EQ, t.NE)
    if type(predicate) not in operators:
        return None
    a, b, operator = predicate.a, predicate.b, type(predicate)
    if not isinstance(a, t.Var) and isinstance(b, t.Var):
        a, b = b, a
        operator = {t.LT:t.GT, t.LE:t.GE, t.GT:t.LT, t.GE:t.LE, t.EQ:t.EQ, t.NE:t.NE}[operator]
    bound = constant(b, domain)
    if not isinstance(a, t.Var) or a not in ctx.ranges or bound is None:
        return None
    old = ctx.ranges[a]
    begin, size = _integer(old.min), _integer(old.extent)
    if begin is None or size is None:
        return None
    end = begin + size
    # Python integer bounds are mathematical endpoints, not machine arithmetic
    # in the source expression. In particular UINT_MAX + 1 need not wrap.
    intervals = {t.LT: ((begin, min(end,bound)),),
                 t.LE: ((begin, min(end,bound+1)),),
                 t.GT: ((max(begin,bound+1), end),),
                 t.GE: ((max(begin,bound), end),),
                 t.EQ: ((max(begin,bound), min(end,bound+1)),),
                 t.NE: ((begin, min(end,bound)), (max(begin,bound+1), end))}[operator]
    return tuple(with_range(domain, a, lo, hi-lo) for lo,hi in intervals if lo < hi)


def _boxes(domain, predicate, positive=True):
    _, t = _tir()
    if isinstance(predicate, t.Not):
        return _boxes(domain, predicate.a, not positive)
    if isinstance(predicate, (t.And, t.Or)):
        conjunction = isinstance(predicate, t.And) == positive
        left = _boxes(domain, predicate.a, positive)
        if left is None:
            return None
        if conjunction:
            result = []
            for box in left:
                right = _boxes(box, predicate.b, positive)
                if right is None:
                    return None
                result.extend(right)
            return tuple(result)
        # A OR B = A + (!A AND B); the boxes never overlap.
        complement = _boxes(domain, predicate.a, not positive)
        if complement is None:
            return None
        result = list(left)
        for box in complement:
            right = _boxes(box, predicate.b, positive)
            if right is None:
                return None
            result.extend(right)
        return tuple(result)
    if not positive:
        inverse = {t.LT:t.GE, t.LE:t.GT, t.GT:t.LE, t.GE:t.LT, t.EQ:t.NE, t.NE:t.EQ}
        predicate = (inverse[type(predicate)](predicate.a, predicate.b)
                     if type(predicate) in inverse else t.Not(predicate))
    return _atom(domain, predicate)


def partition(domain, predicate):
    """Exact all-or-nothing union. No coordinate enumeration or guessed arms."""
    if domain.empty:
        return DomainPartition()
    value, reason = resolve(predicate, domain)
    if reason:
        return _unknown(domain, predicate, reason)
    if type(value) is int:
        _, t = _tir()
        value = t.const(bool(value), 'bool')
    boxes = _boxes(domain, value)
    if boxes is None:
        return _unknown(domain, predicate, 'conditional_partition_not_interpreted')
    result = tuple(fork(box, predicates=box.predicates + (value,)) for box in boxes)
    if any(domain_gaps(box) for box in result):
        return _unknown(domain, predicate, 'conditional_partition_not_exact')
    return DomainPartition(domains=result)


def restrict(domain, predicate):
    """Compatibility seam: union composition is intentionally not implemented."""
    result = partition(domain, predicate)
    if not result.complete:
        return result.unresolved[0]
    if not result.domains:
        return fork(domain, empty=True)
    if len(result.domains) == 1:
        return result.domains[0]
    # Keep the checked/expanded predicate for downstream reasoning, not an old
    # BufferLoad that would be reinterpreted as unknown by another consumer.
    return fork(domain, predicates=domain.predicates + (result.domains[0].predicates[-1],),
                gaps=domain.gaps + ('conditional_union_transfer_not_interpreted',))


def for_access(domain, access):
    """Intersect recorded access guards using the same finite-domain rules."""
    from .evaluation_scope import _expression_equal
    result = fork(domain)
    for predicate in access.predicate_expressions:
        if not any(_expression_equal(predicate, p) for p in result.predicates):
            result = restrict(result, predicate)
    return result


def intersect(domain, constraint):
    """Narrow a source context without replacing its lexical bindings or axes."""
    result = fork(domain, empty=domain.empty or constraint.empty)
    if result.empty:
        return result
    for var, bounds in constraint.expression_context.ranges.items():
        if var not in result.expression_context.ranges:
            # A child scope may introduce axes, but an incoming case must not
            # invent an unbound variable in this source context.
            return replace(result, gaps=result.gaps + ('case_axis_outside_source_context',))
        old = result.expression_context.ranges[var]
        values = tuple(_integer(x) for x in (bounds.min,bounds.extent,old.min,old.extent))
        if None in values:
            return replace(result, gaps=result.gaps + ('case_range_not_constant',))
        a,n,b,m = values
        lo,hi = max(a,b),min(a+n,b+m)
        if lo >= hi:
            return replace(result, empty=True)
        result = with_range(result,var,lo,hi-lo)
    predicates = list(result.predicates)
    for predicate in constraint.predicates:
        if not any(_same(predicate,p) for p in predicates):
            predicates.append(predicate)
    return replace(result, predicates=tuple(predicates),
                   gaps=tuple(dict.fromkeys(result.gaps + constraint.gaps)))


def box_key(domain, *, exclude=None):
    """Exact external execution box, not local value/alias dictionaries."""
    result = []
    for var,bounds in domain.expression_context.ranges.items():
        if exclude is not None and _same(var,exclude):
            continue
        lo,n = _integer(bounds.min),_integer(bounds.extent)
        if lo is None or n is None:
            return None
        result.append((var,lo,lo+n))
    return frozenset(result)


def covers(domains, whole):
    """Finite exact boxes: containment, pairwise disjointness, equal volume."""
    from math import prod
    key = box_key(whole)
    if key is None or domain_gaps(whole):
        return False
    outer = {v:(a,b) for v,a,b in key}
    boxes = []
    for domain in domains:
        child = box_key(domain)
        if child is None or domain_gaps(domain):
            return False
        box = {v:(a,b) for v,a,b in child}
        if box.keys()!=outer.keys() or any(not (outer[v][0]<=a<b<=outer[v][1]) for v,(a,b) in box.items()):
            return False
        if any(all(max(box[v][0],old[v][0])<min(box[v][1],old[v][1]) for v in outer) for old in boxes):
            return False
        boxes.append(box)
    return sum(prod(b-a for a,b in box.values()) for box in boxes)==prod(b-a for a,b in outer.values())
