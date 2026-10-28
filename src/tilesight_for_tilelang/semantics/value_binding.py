"""Scalar substitution utilities, without control traversal or work policy."""
import json


def operation_identity(site):
    return 'operation:' + json.dumps([site.source.path, site.occurrence, site.expression_path],
                                     separators=(',', ':'), ensure_ascii=True)


def storage(scope):
    if scope.startswith('shared'):
        return 'smem'
    if scope.startswith('local'):
        return 'register'
    return scope


def number(value, bindings):
    if value is None or type(value) in (int, float):
        return value
    from tilelang import tvm
    t = tvm.tirx
    replacements = {v: t.const(n, v.dtype) for v, n in bindings.items()}
    result = tvm.arith.Analyzer().simplify(t.stmt_functor.substitute(value, replacements))
    return result.value if isinstance(result, (t.IntImm, t.FloatImm)) else None
