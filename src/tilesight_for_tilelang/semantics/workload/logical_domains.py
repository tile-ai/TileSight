"""Detached logical-element queries over prepared contexts, never actor edits."""
from dataclasses import dataclass

from ..contracts import EffectiveDomain, ExecutionAxis
from ..dependencies.domains import partition
from ..scoped_context import restore_expressions
from ..value_binding import number


@dataclass(frozen=True)
class LogicalElementDomain:
    count: object = None
    status: str = 'not_applicable'
    issues: tuple = ()
    predicates: tuple = ()
    occurrence_predicates: tuple = ()
    axes: tuple = ()


def variables(expression):
    from tilelang import tvm
    found = set()
    if isinstance(expression, tvm.tirx.PrimExpr):
        tvm.tirx.stmt_functor.post_order_visit(expression,
            lambda x: found.add(x) if isinstance(x, tvm.tirx.Var) else None)
    return found


def separate_predicates(context, predicates):
    """Preserve full predicates elsewhere; separate only positive conjunctions."""
    from tilelang import tvm
    t = tvm.tirx
    elements = {a.variable for a in context.axes
                if a.execution in ('parallel_element', 'serial_element')}
    logical, occurrence = [], []
    def visit(expression, polarity, reference, kind):
        value = expression if polarity or expression is None else t.Not(expression)
        if isinstance(value, t.And):
            visit(value.a, True, reference, kind)
            visit(value.b, True, reference, kind)
        elif variables(value) & elements:
            logical.append((value, reference, kind))
        else:
            occurrence.append((expression, polarity, reference, kind))
    for row in predicates:
        visit(*row)
    return tuple(logical), tuple(occurrence)


def logical_element_domain(node, bindings=(), *, predicates=None):
    """Count selected elements once; bindings never change source provenance.

    With explicit predicates, return a residual occurrence view for WS round
    selection. Without it, preserve the ordinary context-predicate contract.
    """
    from tilelang import tvm
    t = tvm.tirx
    context = node.context
    elements = tuple(a for a in context.axes
                     if a.execution in ('parallel_element', 'serial_element'))
    if not elements:
        return LogicalElementDomain(occurrence_predicates=tuple(predicates or ()))
    env = dict(bindings)
    substitutions = {v: t.const(n, v.dtype) for v, n in env.items()}
    thread_vars = {a.variable for a in context.axes if a.execution == 'thread'}
    element_vars = {a.variable for a in elements}
    logical, occurrence = (separate_predicates(context, predicates)
                           if predicates is not None else ((), ()))
    if predicates is None:
        selected = []
        for p in context.predicates:
            used = variables(p.value if p.value is not None else p.original)
            if used & element_vars:
                selected.append((p.value, p.source if hasattr(p, 'source') else (), 'context'))
        logical = tuple(selected)
    engine = restore_expressions(context.expressions)
    for variable, value in substitutions.items():
        engine.bind_value(variable, value)
    axes, bounds, ranges = [], [], {}
    for a in context.axes:
        lo, extent = a.numeric_minimum, a.numeric_extent
        if lo is None:
            lo = number(getattr(getattr(a, 'minimum', None), 'value', None), env)
        if extent is None:
            extent = number(getattr(getattr(a, 'extent', None), 'value', None), env)
        if a.variable in env:
            lo, extent = env[a.variable], 1
        if type(lo) is int and type(extent) is int:
            ranges[a.variable] = tvm.ir.Range.from_min_extent(t.IntImm(a.variable.dtype, lo), t.IntImm('int64', extent))
            axes.append(ExecutionAxis(a.source, a.variable, lo, extent, a.execution, a.physical_tag))
            if a.variable in element_vars:
                bounds.append((a.variable, lo, extent))
    def result(count=None, status='unresolved', issues=()):
        return LogicalElementDomain(count, status, issues, logical, occurrence, tuple(bounds))
    if len(bounds) != len(elements):
        return result(issues=('logical_element_extent_unresolved',))
    engine = engine.fork(range_overrides=ranges)
    for variable, bounds_range in ranges.items():
        if variable not in engine.ranges:
            engine.bind_range(variable, bounds_range)
    domains = (EffectiveDomain(engine, axes=tuple(axes), empty=context.empty),)
    for expression, _, _ in logical:
        if expression is None:
            return result(issues=('logical_element_predicate_unresolved',))
        value = t.stmt_functor.substitute(expression, substitutions)
        from ..expressions import _safe_value
        if _safe_value(value, engine):
            value = tvm.arith.Analyzer().simplify(value)
        if variables(value) & thread_vars:
            return result(issues=('logical_thread_mixed_predicate_unresolved',))
        narrowed = []
        for domain in domains:
            p = partition(domain, value)
            if not p.complete:
                return result(issues=tuple(dict.fromkeys(r for item in p.unresolved for r in item.gaps)))
            narrowed.extend(p.domains)
        domains = tuple(narrowed)
    total = 0
    for domain in domains:
        if domain.empty:
            continue
        count = 1
        for variable, _, extent in bounds:
            interval = domain.expression_context.ranges.get(variable)
            value = number(interval.extent, env) if interval is not None else extent
            if type(value) is not int:
                return result(issues=('logical_element_extent_unresolved',))
            count *= value
        total += count
    return result(total, 'exact')
