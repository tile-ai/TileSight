"""Thin WS P2 output join. No IR, dependency, buffer or protocol interpretation."""
from collections import defaultdict
from dataclasses import dataclass, replace
from fractions import Fraction
import json
from ..workload.ws_counts.means import instance_sources
from .work import bind_symbolic_work


@dataclass(frozen=True)
class WorkLink:
    operation_ref: str
    endpoint_refs: tuple
    event_refs: tuple


@dataclass(frozen=True)
class WSWorkBinding:
    scope_id: str
    original: object
    average: object
    links: tuple
    issues: tuple = ()


@dataclass(frozen=True)
class ScheduledMeasure:
    operation_ref: str
    owner_ref: str
    invocations: tuple | None
    allocation_fraction: tuple = (1,1)
    domain: str = 'per_owner_task'


def attach_workload(plan, scope, ledger, average):
    """Attach a numeric product after P2; preserve every semantic field by identity."""
    if not (plan.scope_id == scope.scope_id == ledger.scope_id == average.scope_id):
        raise ValueError('WS binding scopes differ')
    normal = bind_symbolic_work(plan,ledger)
    mapping = instance_sources(scope)
    endpoints, events = defaultdict(list), defaultdict(list)
    for event in plan.events:
        if event.source.work_ownership != 'local': continue
        original = mapping.get(event.endpoint_ref)
        if original is not None:
            endpoints[original].append(event.endpoint_ref)
            events[original].append(event.event_id)
    links = tuple(WorkLink(row.operation_ref,tuple(dict.fromkeys(endpoints[row.operation_ref])),
                          tuple(events[row.operation_ref])) for row in average.operations)
    issues = tuple((row.operation_ref,'average_work_endpoint_missing') for row,link in zip(average.operations,links)
                   if not link.endpoint_refs and any(q.value not in (None,0) for q in row.quantities))
    return replace(plan,workload_binding=WSWorkBinding(plan.scope_id,normal,average,links,issues))


def replace_quantities(operation, average=None, measure=None):
    """Replace, never add, work. S and M must both be per the same owner task."""
    if average is None:
        return operation
    issues = list(average.issues)
    if (measure is None or measure.operation_ref != average.operation_ref or
        measure.owner_ref != average.owner_ref or measure.domain != average.quantity_domain or
        operation.source_id != average.source_ref):
        raise ValueError('average replacement identity or measurement domain mismatch')
    repetitions = Fraction(*measure.invocations) if measure.invocations is not None else None
    fraction = Fraction(*measure.allocation_fraction)
    if not 0 <= fraction <= 1 or repetitions is not None and repetitions < 0:
        raise ValueError('invalid scheduled workload measure')
    if repetitions is None: issues.append('scheduled_work_count_unresolved')
    if repetitions == 0 and any(q.value not in (None,0) for q in average.quantities):
        issues.append('positive_average_work_without_scheduled_invocation')
    if any(q.value is None for q in average.quantities): issues.append('average_work_quantity_unresolved')
    quantities = tuple(replace(q,value=None if issues else
        float(q.value*fraction/repetitions) if repetitions else 0.) for q in average.quantities)
    provenance = json.dumps(dict(operation=average.operation_ref,owner=average.owner_ref,
        quantity_domain=average.quantity_domain,scheduled_invocations=measure.invocations,
        allocation_fraction=measure.allocation_fraction,assumptions=average.assumptions))
    return replace(operation,quantities=quantities,issues=tuple(dict.fromkeys((*operation.issues,*issues))),
        attributes=operation.attributes+(('ws_average_binding',provenance),))


def replace_workloads(operations, averages, targets):
    """Apply a complete template allocation table, checking each source budget once."""
    by_source = {a.operation_ref:a for a in averages}
    if len(by_source)!=len(averages) or len({o.instance_id for o in operations})!=len(operations):
        raise ValueError('duplicate workload replacement identity')
    if set(targets)-{o.instance_id for o in operations}:
        raise ValueError('workload target operation missing')
    fractions = defaultdict(Fraction)
    for target in targets.values():
        if target.operation_ref not in by_source:
            raise ValueError('workload target average missing')
        fractions[target.operation_ref] += Fraction(*target.allocation_fraction)
    if set(fractions)!=set(by_source) or any(f!=1 for f in fractions.values()):
        raise ValueError('average work allocation fractions do not conserve source budget')
    return tuple(replace_quantities(op,by_source[targets[op.instance_id].operation_ref],targets[op.instance_id])
                 if op.instance_id in targets else op for op in operations)
