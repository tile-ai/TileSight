"""Bind source-event work to logical WS operation templates."""
from dataclasses import replace
from math import isclose

from .conversion_contracts import TemplateWorkProjection, WorkAllocation
from .operation_templates import maps


def bind_template_work(templates, event_work, periodic_count, upstream_status='complete'):
    operations,event_map,regions = maps(templates)
    by_operation = {}
    for event_ref,operation_ref in event_map.items():
        by_operation.setdefault(operation_ref,[]).append(event_ref)
    result,allocations,requirements,audit = [],[],[],[]
    if upstream_status != 'complete':
        requirements.append(('work_projection','source_work_binding_incomplete'))
    for operation_ref,operation in operations.items():
        event_refs = tuple(by_operation.get(operation_ref,()))
        rows = [event_work[event_ref] for event_ref in event_refs if event_ref in event_work]
        missing = tuple(event_ref for event_ref in event_refs if event_ref not in event_work)
        if missing:
            requirements.append((operation_ref,'work_event_binding_missing',missing))
        inherited=tuple(dict.fromkeys(issue for row in rows for issue in getattr(row,'issues',())))
        requirements.extend((operation_ref,'work_source_allocation_unresolved',issue)
                            for issue in inherited)
        region = regions[operation_ref]
        divisor = periodic_count if region == 'body' else 1
        quantities=[]
        issues=[]
        for index,quantity in enumerate(operation.quantities):
            values=[]
            identities=[]
            for row in rows:
                if index >= len(row.total_quantities):
                    issues.append('work_quantity_shape_mismatch');continue
                value=row.total_quantities[index]
                identities.append((value.metric,value.unit,value.basis,value.storage,value.buffer))
                values.append(value.value)
            expected=(quantity.metric,quantity.unit,quantity.basis,quantity.storage,quantity.buffer)
            if identities and any(identity != expected for identity in identities):
                issues.append('work_quantity_identity_mismatch')
            value = None if not values or any(v is None for v in values) else sum(values)/divisor
            if value is None:
                issues.append('work_quantity_unresolved')
            quantities.append(replace(quantity,value=value))
        bound=replace(operation,quantities=tuple(quantities),issues=tuple(dict.fromkeys((*operation.issues,*issues))))
        result.append(bound)
        allocation=WorkAllocation(operation_ref,event_refs,
            tuple(dict.fromkeys(getattr(row,'source_work_ref',None) for row in rows
                                if getattr(row,'source_work_ref',None) is not None)),region,bound.quantities,
            tuple(dict.fromkeys((*missing,*inherited,*issues))))
        allocations.append(allocation)
        for index,quantity in enumerate(bound.quantities):
            values=[row.total_quantities[index].value for row in rows
                    if index < len(row.total_quantities)]
            total=None if not values or any(v is None for v in values) else sum(values)
            represented=None if quantity.value is None else quantity.value*divisor
            conserved=(total is not None and represented is not None and
                       isclose(total,represented,rel_tol=1e-9,abs_tol=1e-9))
            audit.append((operation_ref,index,total,represented,conserved))
            if total is not None and represented is not None and not conserved:
                requirements.append((operation_ref,'work_quantity_not_conserved',index))
        for issue in dict.fromkeys(issues):
            requirements.append((operation_ref,issue))
    return TemplateWorkProjection(tuple(result),tuple(allocations),
        tuple(dict.fromkeys(requirements)),tuple(audit))
