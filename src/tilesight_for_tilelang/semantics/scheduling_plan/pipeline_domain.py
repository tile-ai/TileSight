"""Independent scope facts for cyclic participation, never branch self-proof."""
from ..scoped_context import restore_expressions


def participation_context(execution, plan, item):
    from tilelang import tvm
    t = tvm.tirx
    # Definitions are resolved by use identity in ExpressionResolver. Entry
    # contents/ranges are allowed, but leaf branch-narrowed facts are not.
    context = restore_expressions(plan.node.original.context.expressions)
    log = execution.selected.queries
    chosen = dict(execution.selected.coordinate_bindings)
    bindings = {s.variable: t.IntImm(s.dtype, chosen[s.symbol_id]) for s in log.index.symbols
                if s.symbol_id in chosen} if log else {}
    bindings.update({b.variable: t.IntImm(str(b.variable.dtype), b.actual_value)
                     for b in item.instance.bindings if b.actual_value is not None})
    loop, segment = plan.node.original.loop, plan.node.effective_domain
    bindings.pop(loop.variable, None)
    context.vmap.pop(loop.variable, None)
    context.fixed_coordinates.pop(loop.variable, None)
    # Rebuild ranges independently; never import an operation's narrowed range.
    context.analyzer = tvm.arith.Analyzer()
    context.ranges.pop(loop.variable, None)
    for variable, bounds in context.ranges.items():
        context.analyzer.bind(variable, bounds)
    for axis in item.operation.context.context.axes:
        if axis.variable.same_as(loop.variable) or axis.variable in context.ranges:
            continue
        minimum, extent = axis.minimum.value, axis.extent.value
        if minimum is not None and extent is not None:
            context.bind_range(axis.variable, tvm.ir.Range.from_min_extent(minimum, extent))
    minimum = segment.minimum if segment else loop.minimum.value
    extent = segment.extent if segment else loop.extent.value
    if minimum is not None and extent is not None:
        context.bind_range(loop.variable, tvm.ir.Range.from_min_extent(minimum, extent))
    # Exact P1 bindings are distinct from canonical loop coordinates.
    context.fixed_coordinates.update(bindings)
    return context, bindings


def simplify_participation(value, context, bindings, plan):
    from tilelang import tvm
    from .conditions.simplify import simplify
    segment = plan.node.effective_domain
    if segment is None:
        return simplify(value, context.analyzer, bindings)
    conditions = []
    variable = plan.node.original.loop.variable
    if segment.interval_lower is not None:
        conditions.append(variable >= segment.interval_lower)
    if segment.interval_upper is not None:
        conditions.append(variable < segment.interval_upper)
    if not conditions:
        return simplify(value, context.analyzer, bindings)
    with context.analyzer.constraint_scope(tvm.tirx.all(*conditions)):
        return simplify(value, context.analyzer, bindings)
