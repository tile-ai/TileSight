"""Immutable execution-scope facts shared by definition creation and use."""
from dataclasses import dataclass

from .regions import _same


def _expression_equal(left, right):
    from tilelang import tvm
    if left is right:
        return True
    if type(left) in (bool, int, float, str) or type(right) in (bool, int, float, str):
        return type(left) is type(right) and left == right
    return bool(tvm.ir.structural_equal(left, right))


@dataclass(frozen=True, eq=False)
class EvaluationScope:
    axes: tuple
    ranges: tuple
    selections: tuple
    predicates: tuple

    def __eq__(self, other):
        if not isinstance(other, EvaluationScope):
            return NotImplemented
        if (len(self.axes), len(self.ranges), len(self.selections), len(self.predicates)) != (
                len(other.axes), len(other.ranges), len(other.selections), len(other.predicates)):
            return False
        for a, b in zip(self.axes, other.axes):
            if (a.source, a.start, a.extent, a.execution, a.physical_tag) != (
                    b.source, b.start, b.extent, b.execution, b.physical_tag) or not _same(a.variable, b.variable):
                return False
        for var, start, extent in self.ranges:
            matches = [(lo, n) for v, lo, n in other.ranges if _same(v, var)]
            if len(matches) != 1 or not all(_expression_equal(a, b)
                    for a, b in zip((start, extent), matches[0])):
                return False
        for a, b in zip(self.selections, other.selections):
            if ((a.source, a.start, a.extent) != (b.source, b.start, b.extent)
                    or not _same(a.variable, b.variable) or not _expression_equal(a.value, b.value)):
                return False
        return all(_expression_equal(a, b) for a, b in zip(self.predicates, other.predicates))

    __hash__ = None


def scope_for(domain):
    from tilelang import tvm
    predicates = tuple(p for p in domain.predicates
        if not (p is True or isinstance(p, tvm.tirx.IntImm) and bool(p)))
    return EvaluationScope(tuple(domain.axes),
        tuple((var, bounds.min, bounds.extent) for var, bounds in domain.expression_context.ranges.items()),
        tuple(domain.selections), predicates)


def binding_context(node):
    """Install the actual binding result; never evaluate or reconstruct it."""
    output = node.binding_output
    if output is None:
        raise ValueError("source node has no successful binding output")
    context = node.domain.expression_context.fork()
    context.vmap[output.variable] = output.definition.value
    context.definitions[output.variable] = output.definition
    return context
