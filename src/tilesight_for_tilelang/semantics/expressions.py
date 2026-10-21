"""Shared evaluation-preserving expression primitives; no structure traversal."""

from ..errors import Refusal
from .dependencies.regions import _safe


def _tir():
    from tilelang import tvm
    return tvm, tvm.tirx


def _safe_value(expr, context):
    _, t = _tir()
    if isinstance(expr, (t.EQ, t.NE, t.LT, t.LE, t.GT, t.GE)):
        return _safe(expr.a, context) and _safe(expr.b, context)
    if isinstance(expr, (t.And, t.Or)):
        return _safe_value(expr.a, context) and _safe_value(expr.b, context)
    if isinstance(expr, t.Not):
        return _safe_value(expr.a, context)
    if isinstance(expr, t.Var) and str(expr.dtype) == 'bool':
        return True
    return _safe(expr, context)


def expand_preserving_evaluation(expr, domain):
    """Shared expansion with original load-index/predicate checks.

    Callers must still validate the returned arithmetic before interpreting it;
    resolve does so for ordinary expressions, synchronization checks its small
    guarded-count/parity vocabulary. Neither caller may bypass load evaluation.
    """
    _, t = _tir()
    if type(expr) is bool:
        expr = t.const(expr, 'bool')
    if type(expr) is int:
        return expr, ''
    ctx = domain.expression_context.fork()
    bound = t.stmt_functor.substitute(expr, ctx.vmap)
    loads = []
    t.stmt_functor.post_order_visit(bound,
        lambda x: loads.append(x) if isinstance(x, t.BufferLoad) else None)
    for load in loads:
        # _content simplifies indices internally: check the original arithmetic
        # first, even when it could algebraically cancel to a constant.
        predicate = getattr(load, 'predicate', None)
        if (any(not _safe(i, ctx) for i in load.indices) or
                (predicate is not None and not _safe_value(predicate, ctx))):
            return None, 'load_index_or_predicate_not_interpreted'
    try:
        value = ctx.subst(expr, preserve_evaluation=True, symbolic=True)
    except Refusal as error:
        if error.code not in ('SCALAR_STATE_UNSUPPORTED', 'SCALAR_STATE_UNRESOLVED'):
            raise
        return None, 'value_not_interpreted:' + error.code + ':' + error.message
    return value, ''


def resolve(expr, domain):
    """Expand existing bindings without simplifying away unchecked evaluation."""
    value, reason = expand_preserving_evaluation(expr, domain)
    if reason or type(value) is int:
        return value, reason
    if not _safe_value(value, domain.expression_context):
        return None, 'expression_not_interpreted_without_safe_expansion'
    return value, ''


def capture_value(expr, domain):
    """Retain a lexical data value; do not certify it as control or an index.

    Expansion preserves load evaluation. Calls are checked before and after
    alias expansion, including annotation operands, with the shared vocabulary.
    No definition is created here; the recursive binder owns that transition.
    """
    from tvm_ffi.container import Array, Map
    from .operations import _op_name, pure_value_call
    _, t = _tir()

    def call_gap(value):
        pending = [value]
        while pending:
            part = pending.pop()
            if isinstance(part, (tuple, list, Array)):
                pending.extend(part)
            elif isinstance(part, (dict, Map)):
                pending.extend(part.values())
            elif isinstance(part, t.PrimExpr):
                expanded, reason = expand_preserving_evaluation(part, domain)
                if reason:
                    return reason
                calls = []
                for expression in (part, expanded):
                    t.stmt_functor.post_order_visit(
                        expression, lambda node: calls.append(node) if isinstance(node, t.Call) else None)
                for call in calls:
                    name = _op_name(call)
                    if not pure_value_call(name):
                        return 'definition_call_not_value_only:' + name
                    pending.append(getattr(call, 'annotations', None))
        return ''

    reason = call_gap(expr)
    if reason:
        return None, reason
    return expand_preserving_evaluation(expr, domain)
