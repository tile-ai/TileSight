"""Recognize dependent slot coordinates without executing or flattening a body."""

from ..contracts import SelectorBinding
from .domains import resolve
from .regions import _same, _true
from .scalars import eligible


def recognize(node, axis, outer, probe, *, opaque_scope=False):
    """Return a binding only when the entire original loop selects one slot.

    ``probe`` has the selector range and invalidates every possibly modified
    scalar. It is used only for recognition, never as the executable body state.
    An unmatched form retains its ordinary recursive loop interpretation.
    """
    from tilelang import tvm
    t = tvm.tirx
    if (opaque_scope or axis.physical_tag or axis.extent <= 0
            or node.attribute('kind') != t.ForKind.SERIAL
            or axis.execution not in ('temporal', 'serial_element')):
        return None
    if axis.variable in outer.expression_context.vmap or axis.variable in outer.expression_context.ranges:
        return None
    body = node.child('body')
    gates = tuple(child for _, child in body.children) if body.kind == 'sequence' else (body,)
    if not gates or any(g.kind != 'branch' or any(r == 'else' for r, _ in g.children) for g in gates):
        return None

    def redeclares(source):
        variable = source.attribute('var') if source.kind == 'binding' else (
            source.attribute('loop_var') if source.kind == 'loop' else None)
        if variable is not None and _same(variable, axis.variable):
            return True
        return any(redeclares(child) for _, child in source.children)

    if redeclares(body):
        return None
    ctx = probe.expression_context
    selected = None
    for gate in gates:
        condition = gate.attribute('condition')
        if not isinstance(condition, t.EQ):
            return None
        if _same(condition.a, axis.variable):
            expression = condition.b
        elif _same(condition.b, axis.variable):
            expression = condition.a
        else:
            return None
        # Inspect evaluation before content substitution or simplification.
        # A lexical snapshot already captured outside this loop is safe, but
        # an aliased runtime load/call still evaluated by the gate is not.
        expanded = t.stmt_functor.substitute(condition, ctx.vmap)
        forbidden = []
        def inspect(value):
            if isinstance(value, t.Call) or (
                    isinstance(value, t.BufferLoad) and not eligible(value.buffer, ctx)):
                forbidden.append(value)
        t.stmt_functor.post_order_visit(expanded, inspect)
        if forbidden:
            return None
        _, reason = resolve(condition, probe)
        if reason:
            return None
        value, reason = resolve(expression, probe)
        if reason or not str(value.dtype).startswith(('int', 'uint')):
            return None
        value = ctx.analyzer.simplify(value)
        variables = []
        t.stmt_functor.post_order_visit(value,
            lambda v: variables.append(v) if isinstance(v, t.Var) else None)
        allowed = tuple(a.variable for a in outer.axes
                        if a.execution in ('temporal', 'coherent_parameter'))
        if any(not any(_same(v, a) for a in allowed) for v in variables):
            return None
        # Endpoints are mathematical range bounds, not source-width additions.
        if not (-(2**63) <= axis.start < axis.start + axis.extent < 2**63):
            return None
        wide = t.Cast('int64', value)
        if not _true(t.And(wide >= t.IntImm('int64', axis.start),
                           wide < t.IntImm('int64', axis.start + axis.extent)), ctx):
            return None
        if selected is not None and not _true(t.EQ(selected, value), ctx):
            return None
        selected = value
    return SelectorBinding(node.source, axis.variable, axis.start, axis.extent, selected)
