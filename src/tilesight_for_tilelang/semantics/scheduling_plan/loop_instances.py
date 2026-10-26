"""Serial instance coordinates. Representative indices are never addresses."""
import json
from fractions import Fraction

from .contracts import IterationBinding


def binding_key(bindings):
    return json.dumps([(b.occurrence, 'exact' if b.actual_value is not None else 'representative',
                        b.representative_index) for b in bindings], separators=(',', ':'))


def cost_weight(bindings):
    weight = Fraction(1)
    for binding in bindings:
        weight *= Fraction(binding.extent, binding.representative_count)
    return weight.numerator, weight.denominator


def integer_header(expression, bindings):
    if expression.integer_value is not None:
        return expression.integer_value
    if expression.value is None:
        return None
    from tilelang import tvm
    replacements = {b.variable: tvm.tirx.IntImm(b.variable.dtype, b.actual_value)
                    for b in bindings if b.actual_value is not None}
    value = tvm.arith.Analyzer().simplify(tvm.tirx.stmt_functor.substitute(expression.value, replacements))
    return int(value) if type(value).__name__ == 'IntImm' else None


def iterations(node, minimum, extent, mode, *, force_representative=False):
    count = extent if mode == 'full' else min(extent, 16)
    for index in range(count):
        yield IterationBinding(node.source.node_id, node.occurrence, node.loop.variable,
                               minimum, extent, index, count,
                               minimum + index if count == extent and not force_representative else None)
