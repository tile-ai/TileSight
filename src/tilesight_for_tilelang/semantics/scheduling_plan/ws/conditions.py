"""Prepare indexed operand guards for WS; no dependency or barrier policy."""
from .contracts import PreparedGuard
from ...contracts import ExpressionQuery
from ...expression_query import ExpressionResolver
from ...expression_index import expression_children
from ...operations import pure_value_call
from ...scoped_context import restore_expressions


def prepare_operand_guards(site, node, bindings, index, *, inactive=False):
    if not site.guards:
        return ()
    from tilelang import tvm
    t=tvm.tirx
    uses={(u.source,u.operand):u for u in index.uses} if index is not None else {}
    resolver=ExpressionResolver(index) if index is not None else None
    context=None if inactive else restore_expressions(node.context.expressions)
    env={b.variable:t.IntImm(b.variable.dtype,b.actual_value) for b in bindings if b.actual_value is not None}
    output=[]
    value_only = site.kind in ('load', 'scalar') or site.kind == 'call' and pure_value_call(site.name)
    excluded = inactive
    for guard in site.guards:
        query=None
        original=None
        expression=effective=None
        status='inactive' if excluded else 'unresolved'
        reasons=()
        if not excluded:
            use=uses.get((site.source,guard.operand))
            if use is None or resolver is None:
                reasons=('operand_guard_query_unavailable',)
            else:
                original=use.expression
                for component in guard.path:
                    original=dict(expression_children(original)).get(component)
                    if original is None:
                        break
                query=resolver.resolve(ExpressionQuery(use.use_id,'ws-preparation',site.occurrence,
                    child_path=guard.path,ws_scope=node.context.ws_scope),context,
                    protected_coordinates=tuple(a.variable for a in node.context.axes))
                expression=query.value
                if query.status in ('constant','symbolic') and expression is not None:
                    effective=tvm.arith.Analyzer().simplify(t.stmt_functor.substitute(expression,env)) if isinstance(expression,t.PrimExpr) else expression
                    status='prepared'
                else:
                    reasons=tuple(query.reasons) or ('operand_guard_'+query.status,)
                    if original is not None and guard.kind=='lazy_branch' and value_only:
                        status='conservative_union'
        if status=='prepared' and guard.polarity is not None and (
                type(effective).__name__=='IntImm' or type(effective) in (int,bool)):
            excluded = bool(int(effective)) != guard.polarity
        output.append(PreparedGuard(guard.kind,guard.operand,tuple(guard.path),guard.polarity,
                                   expression,effective,status,reasons,query,original))
    return tuple(output)


def excludes_operation(guards):
    for guard in guards:
        value=guard.effective_expression
        if guard.status=='prepared' and guard.polarity is not None and (type(value).__name__=='IntImm' or type(value) in (int,bool)):
            if bool(int(value)) != guard.polarity:
                return True
    return False
