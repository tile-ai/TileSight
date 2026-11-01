"""Local-data occurrence policy; protocol and thread domains stay exact."""
from dataclasses import replace
from .domains import occurrences, DomainPending
from ...operations import pure_value_call


def possible_read(event):
    site=event.operation.site
    return (site.kind in ('load','scalar') or site.kind=='call' and pure_value_call(site.name)) and all(
        a.mode=='read' and all(e.mode=='read' for e in a.effects) for a in site.accesses)


def data_occurrences(event,rounds,assumptions,values=()):
    try:
        return occurrences(event,rounds,values)
    except DomainPending as exc:
        guards=event.operation.operand_guards
        if not guards or not possible_read(event) or any(g.kind!='lazy_branch' for g in guards):
            raise
        # Only the value-selection mask is modeled. The retained structure,
        # issuer and requested address values must still admit a finite domain.
        op=replace(event.operation,operand_guards=())
        modeled=replace(event,source=replace(event.source,operation=op))
        result=occurrences(modeled,rounds,values)
        assumptions.append((event.event_id,'possible_masked_read_union',str(exc),
            tuple((g.path,g.polarity,str(g.effective_expression)) for g in guards)))
        return tuple(replace(o,event=event) for o in result)
