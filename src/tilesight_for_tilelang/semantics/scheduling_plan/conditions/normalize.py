"""Resolve operation guards once in P1, preserving symbolic loop coordinates."""
from ...contracts import ExpressionQuery
from ...expression_query import ExpressionResolver
from ...operations import pure_value_call
from ...scoped_context import restore_expressions
from ..pipeline_participants import integer
from .contracts import ConditionDecision, ConditionalOperation
from .simplify import simplify


def normalize_conditions(execution):
    from tilelang import tvm
    t = tvm.tirx
    log = execution.selected.queries
    index = log.index if log else None
    resolver = ExpressionResolver(index) if index else None
    uses = {(u.source, u.operand): u for u in index.uses} if index else {}
    sources = {o.operation_id: o for o in execution.operations}
    output = []
    for instance in execution.instances:
        source = sources[instance.source_operation_id]
        site, node = source.site, source.context
        if not site.guards or instance.disposition != 'retained':
            continue
        value_only = (site.kind in ('load', 'scalar') or
                      site.kind == 'call' and pure_value_call(site.name))
        context = restore_expressions(node.context.expressions)
        bindings = {b.variable: t.IntImm(str(b.variable.dtype), b.actual_value)
                    for b in instance.bindings if b.actual_value is not None}
        decisions = []
        for guard in site.guards:
            use = uses.get((site.source, guard.operand))
            query, value = None, None
            if resolver is not None and use is not None:
                query = resolver.resolve(ExpressionQuery(use.use_id, 'execution-structure', site.occurrence,
                    child_path=guard.path), context,
                    protected_coordinates=tuple(a.variable for a in node.context.axes))
                value = simplify(query.value, context.analyzer, bindings)
            known = integer(value)
            if known is not None and guard.polarity is not None:
                status = 'active' if bool(known) == guard.polarity else 'inactive'
            elif value_only and guard.kind in ('lazy_branch', 'access_predicate'):
                status = 'conservative_union'
            elif site.kind == 'store' and guard.kind == 'access_predicate':
                status = 'conservative_write'
            else:
                status = 'unresolved_effect'
            decisions.append(ConditionDecision(guard.kind, guard.operand, tuple(guard.path),
                guard.polarity, str(value), status, query))
        active = all(d.status != 'inactive' for d in decisions)
        definite = active and all(d.status == 'active' for d in decisions)
        modeled = active and all(d.status != 'unresolved_effect' for d in decisions)
        output.append(ConditionalOperation(instance.instance_id, active, definite, modeled,
                                           value_only, tuple(decisions)))
    return tuple(output)
