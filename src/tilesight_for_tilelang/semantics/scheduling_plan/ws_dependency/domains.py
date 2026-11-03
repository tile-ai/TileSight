"""Resolve P1 guards into symbolic, finite occurrence families.

This module substitutes only P1 bindings, source loop coordinates and captured
thread domains. It never queries memory, source IR, or the expression resolver.
"""
from dataclasses import dataclass
from math import lcm
from .series import Series
from ...participant_domains import integer


class DomainPending(Exception):
    pass


@dataclass(frozen=True)
class Occurrence:
    event: object
    loop: str | None
    coordinates: Series
    values: tuple = ()


def _period(expressions):
    from tilelang import tvm
    t = tvm.tirx
    period = 1
    def visit(x):
        nonlocal period
        if isinstance(x, (t.FloorMod, t.FloorDiv)):
            value = integer(x.b)
            if value and value > 0:
                period = lcm(period, value)
                if isinstance(x,t.FloorMod):
                    child=x.a
                    while isinstance(child,t.FloorDiv) and (divisor:=integer(child.b)) and divisor>0:
                        value*=divisor
                        child=child.a
                    period=lcm(period,value)
        if isinstance(x, t.Call) and str(x.op.name) in ('tirx.bitwise_and', 'tir.bitwise_and'):
            value = integer(x.args[1])
            if value is not None and value >= 0:
                period = lcm(period, value + 1)
    for expression in expressions:
        if isinstance(expression, t.PrimExpr):
            t.stmt_functor.post_order_visit(expression, visit)
    if period > 128:
        raise DomainPending('protocol_residue_period_exceeds_128')
    return period


def evaluator(event, loop, series):
    from tilelang import tvm
    t = tvm.tirx
    analyzer = tvm.arith.Analyzer()
    q = t.Var('ws_occurrence', 'int32')
    analyzer.bind(q, tvm.ir.Range.from_min_extent(0, series.count))
    op = event.operation
    substitutions = {b.variable: t.IntImm(b.variable.dtype, b.actual_value)
                     for b in op.bindings if b.actual_value is not None}
    if loop is not None and loop.source_variable is not None:
        substitutions[loop.source_variable] = series.first + series.step*q
    context = getattr(getattr(op, 'context', None), 'context', None)
    axes = getattr(context, 'axes', ())
    physical = {a.physical_tag: a.variable for a in axes if getattr(a, 'physical_tag', None)}
    for tag, (lo, hi) in zip(event.participants.frame, event.participants.box.bounds):
        variable = physical.get(tag)
        if variable is not None:
            analyzer.bind(variable, tvm.ir.Range.from_min_extent(lo, hi-lo))
    def simplify(expression):
        if expression is None:
            raise DomainPending('protocol_expression_missing_from_P1')
        if isinstance(expression, (int, bool)):
            return int(expression)
        if not isinstance(expression, t.PrimExpr):
            raise DomainPending('protocol_expression_not_algebraic')
        value = t.stmt_functor.substitute(expression, substitutions)
        def parity(node):
            if isinstance(node,t.Call) and str(node.op.name) in ('tirx.bitwise_and','tir.bitwise_and'):
                a,b=(analyzer.simplify(x) for x in node.args)
                if str(node.dtype)=='bool':
                    return t.And(a,b)
                mask=integer(b)
                if mask is not None and mask>=0 and (mask & (mask+1))==0:
                    return a % (mask+1)
            if isinstance(node,t.Call) and str(node.op.name) in ('tirx.bitwise_xor','tir.bitwise_xor'):
                a,b=(analyzer.simplify(x) for x in node.args)
                if all(analyzer.can_prove(t.And(x>=0,x<=1)) for x in (a,b)):
                    return t.Cast(node.dtype,(a+b)%2)
            return None
        value=t.stmt_functor.ir_transform(t.Evaluate(value),None,parity).value
        return analyzer.simplify(value)
    return simplify, analyzer, q


def occurrences(event, rounds, values=()):
    """Partition guards/constant slot values; retain k as an affine coordinate.

    Only small residue classes and provably constant intervals are accepted.
    The bounded interval subdivision is an analysis limit, never a silently
    truncated loop. Failure preserves a local diagnostic.
    """
    if event.disposition != 'active':
        return ()
    loop = rounds.get(event.loop_refs[0]) if event.loop_refs else None
    minimum = integer(loop.minimum) if loop else 0
    count = integer(loop.extent) if loop else 1
    if minimum is None or count is None or count < 0:
        raise DomainPending('protocol_loop_extent_unresolved')
    if not count:
        return ()
    if loop and loop.source_variable is None:
        raise DomainPending('protocol_loop_coordinate_missing')
    # P1 has already projected participant predicates into this event's exact
    # thread cell.  Re-evaluating (for example) ``tx < 128`` here duplicates
    # participant analysis and can fail merely because the source thread
    # variable is no longer present in the loop-coordinate environment.
    predicates = [(x,p) for x,p,_,kind in event.operation.predicates
                  if kind != 'participant']
    predicates += [(g.effective_expression, g.polarity)
                   for g in event.operation.operand_guards]
    period = _period([x for x,_ in predicates] + list(values)) if loop else 1
    result, visits = [], 0
    def partition(series):
        nonlocal visits
        visits += 1
        if visits > 512:
            raise DomainPending('protocol_domain_partition_limit')
        simplify, analyzer, _ = evaluator(event, loop, series)
        pending = False
        for expression, polarity in predicates:
            v = simplify(expression)
            known = integer(v)
            if known is None:
                from tilelang import tvm
                if analyzer.can_prove(v):
                    known = 1
                elif analyzer.can_prove(tvm.tirx.Not(v)):
                    known = 0
            if known is None:
                pending = True
            elif bool(known) != bool(polarity):
                return
        bound = tuple(integer(simplify(x)) for x in values)
        pending |= any(x is None for x in bound)
        if not pending:
            result.append(Occurrence(event, loop.loop_ref if loop else None, series, bound))
        elif series.count > 1:
            split = series.count // 2
            partition(Series(series.first, series.step, split))
            partition(Series(series.first+split*series.step, series.step, series.count-split))
        else:
            raise DomainPending('protocol_execution_or_slot_unresolved')
    for r in range(min(period, count)):
        partition(Series(minimum+r, period, (count-1-r)//period+1))
    return tuple(result)


def affine_rank(occurrence, peers, order, rounds):
    """Number of peer actions before this occurrence in this physical strand."""
    from tilelang import tvm
    t = tvm.tirx
    series = occurrence.coordinates
    loop = rounds.get(occurrence.loop)
    simplify, analyzer, q = evaluator(occurrence.event, loop, series)
    k = series.first + series.step*q
    value = t.IntImm('int32', 0)
    for peer in peers:
        if peer.loop == occurrence.loop and peer.loop is not None:
            s = peer.coordinates
            inclusive = int(order[peer.event.event_id] < order[occurrence.event.event_id])
            n = t.floordiv(k + inclusive - s.first + s.step - 1, s.step)
            value += t.min(s.count, t.max(0, n))
        elif order[peer.event.event_id] < order[occurrence.event.event_id]:
            value += peer.coordinates.count
    value = analyzer.simplify(value)
    first = integer(analyzer.simplify(t.stmt_functor.substitute(value, {q:t.IntImm('int32',0)})))
    if first is None:
        raise DomainPending('protocol_rank_unresolved')
    if series.count == 1:
        return Series(first, 1, 1)
    second = integer(analyzer.simplify(t.stmt_functor.substitute(value, {q:t.IntImm('int32',1)})))
    step = second-first if second is not None else 0
    if step <= 0 or not analyzer.can_prove(value == first + step*q):
        raise DomainPending('protocol_rank_not_affine')
    return Series(first, step, series.count)
