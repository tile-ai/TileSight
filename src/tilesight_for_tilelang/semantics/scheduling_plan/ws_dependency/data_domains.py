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


def data_occurrences(event,rounds,assumptions,values=()):
    try:
        return occurrences(event,rounds,values)
    except DomainPending as exc:
        if not ordinary_data_value(event):
            raise
        op=event.operation
        guards=event.operation.operand_guards
        union_guards=bool(guards) and all(g.kind=='lazy_branch' for g in guards)
        removed_predicates=tuple(p for p in op.predicates if p[3] in ('coordinate','data'))
        predicates=tuple(p for p in op.predicates if p[3] not in ('coordinate','data'))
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
