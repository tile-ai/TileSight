"""Local-data occurrence policy; protocol and thread domains stay exact."""
from dataclasses import replace
from .domains import occurrences, DomainPending
from ...operations import pure_value_call


def possible_read(event):
    site=event.operation.site
    return (site.kind in ('load','scalar') or site.kind=='call' and pure_value_call(site.name)) and all(
        a.mode=='read' and all(e.mode=='read' for e in a.effects) for a in site.accesses)


def ordinary_data_value(event):
    site=event.operation.site
    return site.kind in ('load','store','scalar') or site.kind=='call' and pure_value_call(site.name)


def unresolved_data_predicate(event,predicate,rounds):
    expression,_,_,kind=predicate
    if kind not in ('coordinate','data'):
        return False
    if expression is None:
        return True
    from tilelang import tvm
    t=tvm.tirx
    if not isinstance(expression,t.PrimExpr):
        return not isinstance(expression,(int,bool))
    substitutions={b.variable:t.IntImm(b.variable.dtype,b.actual_value)
                   for b in event.operation.bindings if b.actual_value is not None}
    expression=t.stmt_functor.substitute(expression,substitutions)
    allowed=[]
    if event.loop_refs:
        loop=rounds.get(event.loop_refs[0])
        if loop is not None and loop.source_variable is not None:
            allowed.append(loop.source_variable)
    context=getattr(getattr(event.operation,'context',None),'context',None)
    # evaluator() binds only physical participant axes. Inner serial/vector
    # axes remain element coordinates and therefore require conservative
    # support when they survive into an ordinary data predicate.
    allowed.extend(a.variable for a in getattr(context,'axes',())
                   if getattr(a,'physical_tag',None))
    variables=[]
    t.stmt_functor.post_order_visit(expression,
        lambda x:variables.append(x) if isinstance(x,t.Var) else None)
    return any(not any(x.same_as(a) for a in allowed) for x in variables)


def data_occurrences(event,rounds,assumptions,values=()):
    try:
        return occurrences(event,rounds,values)
    except DomainPending as exc:
        if not ordinary_data_value(event):
            raise
        op=event.operation
        guards=event.operation.operand_guards
        union_guards=bool(guards) and all(g.kind=='lazy_branch' for g in guards)
        removed_indices={i for i,p in enumerate(op.predicates)
                         if unresolved_data_predicate(event,p,rounds)}
        removed_predicates=tuple(p for i,p in enumerate(op.predicates) if i in removed_indices)
        predicates=tuple(p for i,p in enumerate(op.predicates) if i not in removed_indices)
        union_predicates=bool(removed_predicates)
        if not union_guards and not union_predicates:
            raise
        # Ordinary data/value events use the union of unresolved element masks.
        # Participant/task predicates, protocol events and requested address
        # values stay exact. This is occurrence support, never a proof that a
        # conditional write happened or a workload invocation count.
        op=replace(op,predicates=predicates,
                   operand_guards=() if union_guards else op.operand_guards)
        modeled=replace(event,source=replace(event.source,operation=op))
        result=occurrences(modeled,rounds,values)
        reason=('possible_masked_read_union' if possible_read(event) and union_guards and not union_predicates
                else 'possible_data_condition_union')
        assumptions.append((event.event_id,reason,str(exc),
            tuple((g.path,g.polarity,str(g.effective_expression)) for g in guards) if union_guards else (),
            tuple((str(x),p,k) for x,p,_,k in removed_predicates)))
        return tuple(replace(o,event=event) for o in result)
