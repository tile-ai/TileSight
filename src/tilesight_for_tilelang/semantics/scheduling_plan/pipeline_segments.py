"""Contiguous intervals of one Pipeline, using captured expressions only.

This module neither resolves definitions nor changes source coordinates. Decisions
are valid on the nonempty part of an interval; symbolic clipping may make it empty.
"""
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class SegmentPlan:
    key: str
    minimum: Any
    extent: Any
    end: Any
    choices: tuple
    interval_lower: int | None = None
    interval_upper: int | None = None
    variable: Any = field(default=None, repr=False, compare=False)
    boundary_policy: str = 'sequential_segments_no_cross_segment_overlap'


def choice_for(segment, node):
    return dict(segment.choices).get(node.occurrence)


def _affine(expr, variable):
    kind = type(expr).__name__
    if kind == 'IntImm':
        return 0, int(expr)
    if kind == 'Var':
        return (1, 0) if expr.same_as(variable) else None
    if kind in ('Add', 'Sub', 'Mul'):
        left, right = _affine(expr.a, variable), _affine(expr.b, variable)
        if left is None or right is None:
            return None
        a, b = left; c, d = right
        if kind == 'Add':
            return a + c, b + d
        if kind == 'Sub':
            return a - c, b - d
        if a and c:
            return None
        return a*d + c*b, b*d
    return None


def _compare(kind, value):
    return {'LT': value < 0, 'LE': value <= 0, 'GT': value > 0,
            'GE': value >= 0, 'EQ': value == 0, 'NE': value != 0}[kind]


def _compile(expr, variable):
    """Return (immutable predicate, exact integer cut points), or None."""
    kind = type(expr).__name__
    if kind == 'IntImm':
        return ('constant', bool(int(expr))), set()
    if kind in ('And', 'Or'):
        left, right = _compile(expr.a, variable), _compile(expr.b, variable)
        if left is None or right is None:
            return None
        return (kind, left[0], right[0]), left[1] | right[1]
    if kind == 'Not':
        child = _compile(expr.a, variable)
        return None if child is None else (('Not', child[0]), child[1])
    if kind not in ('LT', 'LE', 'GT', 'GE', 'EQ', 'NE'):
        return None
    left, right = _affine(expr.a, variable), _affine(expr.b, variable)
    if left is None or right is None:
        return None
    a, b = left[0]-right[0], left[1]-right[1]
    if not a:
        return ('constant', _compare(kind, b)), set()
    q = (-b) // a
    cuts = {x for x in (q, q+1)
            if _compare(kind, a*(x-1)+b) != _compare(kind, a*x+b)}
    return (kind, a, b), cuts


def _evaluate(predicate, coordinate):
    kind = predicate[0]
    if kind == 'constant':
        return predicate[1]
    if kind == 'Not':
        return not _evaluate(predicate[1], coordinate)
    if kind == 'And':
        return _evaluate(predicate[1], coordinate) and _evaluate(predicate[2], coordinate)
    if kind == 'Or':
        return _evaluate(predicate[1], coordinate) or _evaluate(predicate[2], coordinate)
    return _compare(kind, predicate[1]*coordinate+predicate[2])


def _analyzer(node):
    from tilelang import tvm
    analyzer = tvm.arith.Analyzer()
    for name, values in node.context.expressions.tables:
        if name == 'ranges':
            for variable, bounds in values:
                analyzer.bind(variable, bounds)
    return analyzer


def _barrier(node):
    from ..structure import WS_SCOPE_ATTRIBUTE
    attrs = node.syntax
    if attrs is None:
        return False
    if attrs.kind == 'attribute' and attrs.attribute('attr_key') == WS_SCOPE_ATTRIBUTE:
        return True
    annotations = dict(attrs.attribute('annotations', {}) or {})
    return node.loop is not None and 'tl_pipelined_num_stages' in annotations


def plan_segments(pipeline):
    """Return interval plans, or () when no captured guard can be selected.

    Only the target Pipeline coordinate may survive in an affine guard. Thread,
    outer-loop, modulo and runtime expressions remain guarded unless captured
    range facts already prove them constant. This is not a loop-state resolver.
    """
    from tilelang import tvm
    if pipeline.loop is None:
        return ()
    loop = pipeline.loop
    minimum, extent = loop.minimum.value, loop.extent.value
    if minimum is None or extent is None:
        return ()
    guards, cuts = [], set()

    def collect(node):
        if (_barrier(node) or node.participation is not None
                or node.status == 'inactive' or node.context.empty):
            return
        # Participant groups preserve simultaneous thread subsets, even if the
        # selected condition happens to simplify to a constant here.
        if node.participation is None:
            condition = node.execution_condition or node.branch
            if condition is not None and condition.condition.value is not None:
                expr = _analyzer(node).simplify(condition.condition.value)
                compiled = _compile(expr, loop.variable)
                if compiled is not None:
                    guards.append((node.occurrence, compiled[0]))
                    cuts.update(compiled[1])
        for _, child in node.children:
            collect(child)

    for _, child in pipeline.children:
        collect(child)
    if not guards:
        return ()
    analyzer = _analyzer(pipeline)
    t = tvm.tirx
    end = analyzer.simplify(minimum + extent)
    limits = [None, *sorted(cuts), None]
    result = []
    for index, (lower, upper) in enumerate(zip(limits, limits[1:])):
        start = minimum if lower is None else t.Max(minimum, t.const(lower, loop.variable.dtype))
        stop = end if upper is None else t.Min(end, t.const(upper, loop.variable.dtype))
        start, stop = analyzer.simplify(start), analyzer.simplify(stop)
        if analyzer.can_prove(stop <= start):
            continue
        count = analyzer.simplify(t.Max(t.const(0, loop.variable.dtype), stop-start))
        # This coordinate is used only to evaluate a compiled integer predicate
        # constant throughout its interval. It NEVER becomes a source address.
        sample = lower if lower is not None else upper-1 if upper is not None else 0
        choices = tuple((occurrence, 'then' if _evaluate(predicate, sample) else 'else')
                        for occurrence, predicate in guards)
        result.append(SegmentPlan('segment:' + str(index), start, count, stop, choices,
                                  lower, upper, loop.variable))
    return tuple(result)
