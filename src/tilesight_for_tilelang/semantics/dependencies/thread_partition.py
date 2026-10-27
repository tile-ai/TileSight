"""Bounded exact boxes for safe predicates over physical thread coordinates.

The caller owns expression resolution and arithmetic safety. This helper never
enumerates temporal axes, evaluates runtime data, or returns a partial result.
"""
from itertools import product
from math import prod

POINT_LIMIT = 4096
BOX_LIMIT = 256


def compact(points, dimensions):
    """Merge adjacent boxes only when every other interval is identical."""
    boxes = [tuple((x, x + 1) for x in point) for point in points]
    for axis in range(dimensions - 1, -1, -1):
        groups = {}
        for box in boxes:
            groups.setdefault(box[:axis] + box[axis + 1:], []).append(box[axis])
        merged = []
        for key, intervals in sorted(groups.items()):
            runs = []
            for lo, hi in sorted(intervals):
                if runs and runs[-1][1] == lo:
                    runs[-1] = (runs[-1][0], hi)
                else:
                    runs.append((lo, hi))
            merged.extend(key[:axis] + (run,) + key[axis:] for run in runs)
        boxes = merged
    return tuple(sorted(boxes))


def thread_boxes(domain, predicate):
    """Return (variables, exact boxes, reason); None boxes retain the predicate."""
    from tilelang import tvm
    t = tvm.tirx
    variables = set()
    t.stmt_functor.post_order_visit(predicate,
        lambda node: variables.add(node) if isinstance(node, t.Var) else None)
    axes = sorted((axis for axis in domain.axes if axis.execution == 'thread'),
                  key=lambda axis: axis.physical_tag or axis.source.node_id)
    ordered = tuple(axis.variable for axis in axes if axis.variable in variables)
    if not variables or set(ordered) != variables:
        return (), None, 'participant_predicate_not_finite_thread_only'
    intervals = []
    for var in ordered:
        bound = domain.expression_context.ranges.get(var)
        if bound is None or not isinstance(bound.min, t.IntImm) or not isinstance(bound.extent, t.IntImm):
            return (), None, 'participant_thread_range_unresolved'
        lo, size = int(bound.min), int(bound.extent)
        if size < 0:
            return (), None, 'participant_thread_range_unresolved'
        if size > POINT_LIMIT:
            return (), None, 'participant_partition_point_budget_exceeded'
        intervals.append(range(lo, lo + size))
    if prod(map(len, intervals)) > POINT_LIMIT:
        return (), None, 'participant_partition_point_budget_exceeded'
    selected = []
    for point in product(*intervals):
        bindings = {var: t.IntImm(var.dtype, value) for var, value in zip(ordered, point)}
        value = domain.expression_context.analyzer.simplify(t.stmt_functor.substitute(predicate, bindings))
        if not isinstance(value, t.IntImm) or str(value.dtype) != 'bool':
            return (), None, 'participant_point_predicate_unresolved'
        if int(value):
            selected.append(point)
    boxes = compact(selected, len(ordered))
    if len(boxes) > BOX_LIMIT:
        return (), None, 'participant_partition_box_budget_exceeded'
    return ordered, boxes, ''
