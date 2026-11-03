"""Project established dependency-only controls out of the timing model.

Slot-selector heads come from P1 topology. Other pure integer bookkeeping must
carry the explicit workload cost policy. Ordinary value comparisons remain
costed; neither operation names nor sparse occurrence domains classify them.
"""
from dataclasses import replace
from .relations import intersection
from ..scheduling_plan.ws_dependency.series import Series, select


def selector_events(plan, operations):
    selectors = {p for e in plan.prepared.handoff_endpoints for p in e.selector_loops}
    heads = set()
    def collect(node):
        heads.update(node.operations)
        for _,child in node.children:collect(child)
    def visit(node, inside=False):
        inside |= node.occurrence in selectors
        children=dict(node.children)
        condition,domains=children.get('condition'),children.get('domains')
        if inside and condition is not None and domains is not None and domains.kind=='guarded_group':
            syntax=getattr(getattr(condition,'original',None),'syntax',None)
            if domains.condition_kind=='coordinate' and syntax is not None and syntax.attribute('selection_condition_use'):
                collect(condition)
            return
        if inside and node.kind=='guarded_group':
            if node.condition_kind=='coordinate':
                heads.update(node.operations)
            return
        for _,child in node.children:
            visit(child,inside)
    visit(plan.prepared.root)
    def dependency_only(operation):
        return (dict(operation.attributes).get('cost_policy') == 'dependency_only_integer_bookkeeping'
                or operation.family == 'control' and not operation.quantities)
    return tuple(e.event_id for e in plan.events if e.event_id in operations
        and operations[e.event_id].family in ('scalar','control')
        and all(a.mode=='read' for a in operations[e.event_id].accesses)
        and (e.endpoint_ref in heads or dependency_only(operations[e.event_id])))


def _pullback(coordinates, common):
    if not coordinates.step:
        if coordinates.count!=1:
            raise ValueError('dispatch middle coordinate repeats')
        return Series(0,0,1)
    return Series((common.first-coordinates.first)//coordinates.step,
                  common.step//coordinates.step,common.count)


def eliminate_controls(relations, identities):
    """One elimination per identified event; compose at the middle coordinate."""
    current = list(relations)
    audit = []
    for identity in identities:
        incoming = [r for r in current if r.target==identity and r.kind!='empty']
        outgoing = [r for r in current if r.source==identity and r.kind!='empty']
        if any(r.source==r.target for r in incoming+outgoing):
            raise ValueError('selector control has a self recurrence')
        replacement = []
        for left in incoming:
            for right in outgoing:
                a,b = left.target_domain,right.source_domain
                if a is None or b is None or (a.source_axis,a.kind)!=(b.source_axis,b.kind):
                    raise ValueError('selector middle domains disagree')
                common = intersection(a.coordinates,b.coordinates)
                if common is None: continue
                source = None if left.source_domain is None else replace(left.source_domain,
                    coordinates=select(left.source_domain.coordinates,_pullback(a.coordinates,common)))
                target = None if right.target_domain is None else replace(right.target_domain,
                    coordinates=select(right.target_domain.coordinates,_pullback(b.coordinates,common)))
                # Barrier flips intentionally have no ordinary loop coordinate.
                # Preserve that open endpoint; Product C binds it from the
                # already-solved peer occurrence after control contraction.
                boundary = (source is None or target is None or
                            source.kind=='one_time' or target.kind=='one_time')
                distance = None if boundary else target.coordinates.first-source.coordinates.first
                replacement.append(replace(left,relation_ref='dispatch:'+str(len(audit))+':'+str(len(replacement)),
                    target=right.target,target_event=right.target_event,source_domain=source,target_domain=target,
                    kind='boundary' if boundary else 'periodic' if common.count>1 else 'point',
                    distance=distance,reason='selector_control_projection',issues=left.issues+right.issues,
                    provenance=tuple(dict.fromkeys(left.provenance+right.provenance))))
        current = [r for r in current if identity not in (r.source,r.target)] + replacement
        audit.append((identity,len(incoming),len(outgoing),len(replacement)))
    return tuple(current),tuple(audit)
