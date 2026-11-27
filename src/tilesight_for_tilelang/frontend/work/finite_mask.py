"""Bounded counting of a frozen integer predicate, not kernel execution.

The optional launch-average policy uses this evaluator. Unsupported arithmetic,
overflow, memory reads and unbound state decline the policy; no admission gate
is added to the existing workload path.
"""
from math import prod
from ..extraction import key
from .integrate import number


class UnsupportedMask(ValueError):
    pass


def counts(predicate, ctas, elements, symbols, *, budget=16777216):
    """Logical active-element counts per distinct participating CTA coordinate."""
    import numpy as np
    from tilelang import tvm
    t = tvm.tirx
    predicate = t.Evaluate(predicate).value
    analyzer = tvm.arith.Analyzer()
    domains = ctas + elements
    for d in domains:
        lo, n = number(d['lower']), number(d['extent'])
        if type(lo) is not int or type(n) is not int or n <= 0 or d.get('step', 1) != 1:
            raise UnsupportedMask('nonrectangular_mask_domain')
        analyzer.bind(symbols[d['axis_id']], tvm.ir.Range.from_min_extent(lo, n))
    known = {key(symbols[d['axis_id']]) for d in domains}
    used = set()
    binary = {'Add': np.add, 'Sub': np.subtract, 'Mul': np.multiply,
        'FloorDiv': np.floor_divide, 'FloorMod': np.mod,
        'LT': np.less, 'LE': np.less_equal, 'GT': np.greater, 'GE': np.greater_equal,
        'EQ': np.equal, 'NE': np.not_equal, 'And': np.logical_and, 'Or': np.logical_or,
        'Min': np.minimum, 'Max': np.maximum}

    def compile_expr(e):
        kind = type(e).__name__
        dtype = tvm.DataType(e.dtype)
        if dtype.lanes != 1 or not str(e.dtype).startswith(('int', 'uint', 'bool')):
            raise UnsupportedMask('noninteger_mask_expression')
        if str(e.dtype) != 'bool':
            bounds = analyzer.const_int_bound(e)
            low = 0 if str(e.dtype).startswith('uint') else -(1 << (dtype.bits - 1))
            high = (1 << (dtype.bits if low == 0 else dtype.bits - 1)) - 1
            if bounds.min_value < max(low, -(1 << 62)) or bounds.max_value > min(high, (1 << 62) - 1):
                raise UnsupportedMask('mask_arithmetic_range_unproved')
        if kind == 'IntImm':
            return lambda env: int(e)
        if kind in ('Var', 'SizeVar'):
            identity = key(e)
            if identity not in known:
                raise UnsupportedMask('unbound_mask_coordinate')
            used.add(identity)
            return lambda env: env[identity]
        if kind == 'Cast':
            # Range proof above makes integer widening/narrowing value-preserving.
            f = compile_expr(e.value)
            if str(e.dtype) != 'bool' and not (analyzer.can_prove(e.value >= low) and
                                              analyzer.can_prove(e.value <= high)):
                raise UnsupportedMask('wrapping_mask_cast')
            return (lambda env: np.asarray(f(env), dtype=bool)) if str(e.dtype) == 'bool' else f
        if kind == 'Not':
            f = compile_expr(e.a)
            return lambda env: np.logical_not(f(env))
        if kind in binary:
            a, b = compile_expr(e.a), compile_expr(e.b)
            if kind in ('FloorDiv', 'FloorMod') and not analyzer.can_prove(e.b > 0):
                raise UnsupportedMask('mask_divisor_not_positive')
            f = binary[kind]
            return lambda env: f(a(env), b(env))
        if kind == 'Call' and str(e.dtype) == 'bool':
            name = str(getattr(e.op, 'name', '')).rsplit('.', 1)[-1]
            f = {'bitwise_and': np.logical_and, 'bitwise_or': np.logical_or,
                 'bitwise_xor': np.logical_xor}.get(name)
            if f is not None and len(e.args) == 2 and all(str(v.dtype) == 'bool' for v in e.args):
                a, b = (compile_expr(v) for v in e.args)
                return lambda env: f(a(env), b(env))
        raise UnsupportedMask('unsupported_mask_expression:' + kind)

    if str(predicate.dtype) != 'bool':
        raise UnsupportedMask('mask_must_be_boolean')
    evaluate = compile_expr(predicate)
    live_ctas = [d for d in ctas if key(symbols[d['axis_id']]) in used]
    live_elements = [d for d in elements if key(symbols[d['axis_id']]) in used]
    live = live_ctas + live_elements
    shape = [int(number(d['extent'])) for d in live]
    cta_count = prod(int(number(d['extent'])) for d in live_ctas)
    element_count = prod(int(number(d['extent'])) for d in live_elements)
    factor = prod(int(number(d['extent'])) for d in elements if key(symbols[d['axis_id']]) not in used)
    size = prod(shape)
    if size > budget or factor * element_count >= 1 << 62:
        raise UnsupportedMask('finite_mask_budget')
    result = np.zeros(cta_count, dtype=np.int64)
    for start in range(0, size, 262144):
        indices = np.arange(start, min(size, start + 262144), dtype=np.int64)
        remaining, env = indices, {}
        for d, n in reversed(list(zip(live, shape))):
            env[key(symbols[d['axis_id']])] = remaining % n + int(number(d['lower']))
            remaining = remaining // n
        values = np.broadcast_to(evaluate(env), indices.shape).astype(np.int64)
        np.add.at(result, indices // element_count, values)
    return result * factor, size
