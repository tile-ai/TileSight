"""Captured expressions and loop headers for the scoped-context owner.

No statement traversal, work counting, dependency solve or target conversion.
The staged P0 visitor is not switched by this contract-only implementation.
"""

from .contracts import EffectiveDomain, ExpressionSnapshot, LoopDomain, ScopedExpr
from ..progress import fact


_TABLES = ('vmap', 'fixed_coordinates', 'loads', 'contents', 'content_views', 'ranges', 'scalar_buffers', 'unknown_loads',
           'unknown_values', 'definitions')
_SETS = ('temporal_vars', 'data_buffers', 'writes', 'input_symbols', 'input_buffers')


def _freeze(value):
    from collections.abc import Mapping
    from types import MappingProxyType
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze(child) for key, child in value.items()})
    if isinstance(value, (tuple, list)):
        return tuple(_freeze(child) for child in value)
    if isinstance(value, (set, frozenset)):
        return frozenset(_freeze(child) for child in value)
    return value  # immutable compiler nodes/definition records are not copied


def snapshot_expressions(context):
    return ExpressionSnapshot(
        tuple((name, tuple((key, _freeze(value)) for key, value in getattr(context, name).items()))
              for name in _TABLES),
        tuple((name, frozenset(getattr(context, name))) for name in _SETS))


def restore_expressions(snapshot):
    from .context import ExpressionContext
    result = ExpressionContext({})
    for name, entries in snapshot.tables:
        if name == 'ranges':
            for variable, bounds in entries:
                result.bind_range(variable, bounds)
        else:
            setattr(result, name, dict(entries))
    for name, values in snapshot.sets:
        setattr(result, name, set(values))
    return result


def _scratch(context, protected_variables):
    child = context.fork()
    for variable in protected_variables:
        child.vmap.pop(variable, None)
        child.definitions.pop(variable, None)
    child.temporal_vars.update(protected_variables)
    return child


def _capture(expr, context, scope, protected_variables):
    from tilelang import tvm
    # Reuse the existing evaluation-preserving primitive, not a second parser.
    from .expressions import capture_value, _safe_value

    t = tvm.tirx
    original = expr
    if type(expr) in (int, bool):
        expr = t.const(expr, 'bool' if type(expr) is bool else 'int32')
    references = context.definition_refs(expr)
    value, reason = capture_value(expr, EffectiveDomain(context))
    if reason:
        return ScopedExpr(original, None, scope, references, protected_variables,
                          'unresolved', (reason,))
    # Safety is checked before optional simplification. Ranges can justify
    # arithmetic, but must never specialize canonical coordinates.
    if _safe_value(value, context):
        value = tvm.arith.Analyzer().simplify(value)
    status = 'constant' if isinstance(value, (t.IntImm, t.FloatImm, t.StringImm)) else 'symbolic'
    return ScopedExpr(original, value, scope, references, protected_variables, status)


def capture_expression(expr, context, *, scope, protected_variables=()):
    """Capture against a private entry snapshot, protecting symbolic axes.

    Callers must capture lexical aliases before any numeric specialization of
    active axes; already erased coordinates cannot be recovered from a literal.
    """
    protected = tuple(dict.fromkeys((*context.temporal_vars, *protected_variables)))
    return _capture(expr, _scratch(context, protected), scope, protected)


def classify_branch_expression(condition, axes):
    """Classify dependencies, not truth, arithmetic safety or evaluability.

    A pure Call inherits the dependencies of its operands and annotations.
    Runtime buffer values and unrecognized/effectful calls are never assumed
    thread-uniform. Capture already preserves unavailable alias diagnostics.
    """
    from tilelang import tvm
    from tvm_ffi.container import Array, Map
    from .operations import _op_name, pure_value_call
    t = tvm.tirx
    if condition.status == 'runtime':
        return 'runtime'
    if condition.status == 'unresolved':
        return 'unresolved'
    if condition.value is None:
        return 'unresolved'
    variables, runtime = [], []
    pending = [condition.value]

    def inspect(part):
        if isinstance(part, t.Var):
            variables.append(part)
        elif isinstance(part, t.BufferLoad):
            runtime.append(part)
        elif isinstance(part, t.Call):
            if not pure_value_call(_op_name(part)):
                runtime.append(part)
            pending.append(getattr(part, 'annotations', None))

    while pending:
        value = pending.pop()
        if isinstance(value, (dict, Map)):
            pending.extend(value.values())
        elif isinstance(value, (tuple, list, Array)):
            pending.extend(value)
        elif isinstance(value, t.PrimExpr):
            t.stmt_functor.post_order_visit(value, inspect)
    if runtime:
        return 'unresolved'
    return ('participant_partition' if any(v.same_as(a.variable) for v in variables
            for a in axes if a.execution == 'thread') else 'uniform')


def capture_loop_domain(node, context, *, protected_variables=(), execution=None):
    """Capture both For bounds against one parent state; do not enter its body."""
    from tilelang import tvm
    protected = tuple(dict.fromkeys((*context.temporal_vars, *protected_variables)))
    parent = _scratch(context, protected)
    minimum = _capture(node.attribute('min'), parent, node.source, protected)
    extent = _capture(node.attribute('extent'), parent, node.source, protected)
    binding = node.attribute('thread_binding')
    tag = str(binding.thread_tag) if binding is not None else None
    if execution is None:
        execution = ('coherent_parameter' if tag and tag.startswith('blockIdx.') else
                     'thread' if tag else
                     'parallel_element' if node.attribute('kind') == tvm.tirx.ForKind.PARALLEL else
                     'temporal')
    return LoopDomain(node.source, node.attribute('loop_var'), minimum, extent, execution, tag)


def scoped_expression_report(expression):
    """JSON-safe projection only; strings are not a TIR deserialization format."""
    return fact(dict(scope=expression.scope.node_id, status=expression.status, query_ref=expression.query_ref,
                original=str(expression.original),
                value=None if expression.value is None else str(expression.value),
                dtype=None if expression.value is None else str(getattr(expression.value, 'dtype', '')),
                protected_variables=[str(v) for v in expression.protected_variables],
                definition_refs=[dict(available=d is not None,
                                      scope=None if d is None else str(d.scope))
                                 for d in expression.definition_refs],
                diagnostics=list(expression.diagnostics), integer_value=expression.integer_value,
                **({'upper_bound': expression.upper_bound} if expression.upper_bound is not None else {})))


def loop_domain_report(domain):
    return fact(dict(source=domain.source.node_id, variable=str(domain.variable),
                execution=domain.execution, physical_tag=domain.physical_tag,
                minimum=scoped_expression_report(domain.minimum),
                extent=scoped_expression_report(domain.extent),
                numeric_minimum=domain.numeric_minimum, numeric_extent=domain.numeric_extent))
