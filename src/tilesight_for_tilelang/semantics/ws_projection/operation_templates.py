"""Project P2 event-domain families to logical operation templates."""
from dataclasses import replace

from .conversion_contracts import EventDisposition, OperationTemplateProjection
from .templates import domain_coverage


def signature(operation):
    """Typed equivalence excluding numeric quantity values."""
    return (operation.actor, operation.family, operation.name, operation.dtype,
        tuple((q.metric,q.unit,q.basis,q.storage,q.buffer) for q in operation.quantities),
        operation.attributes,
        tuple((a.buffer,a.storage,a.mode,a.dtype,a.shape,a.extents,a.element_bytes)
              for a in operation.accesses))


def project_operation_templates(scope_id, families, event_operations, placements,
                                minimum, count, controls=(), control_projection=()):
    operations, dispositions, requirements = {}, [], []

    def add(members, region, operation, domains=(), disposition='operation'):
        identity = scope_id + ':periodic:' + str(len(operations))
        operations[identity] = replace(operation,instance_id=identity)
        for member in members:
            dispositions.append(EventDisposition(member,identity,region,disposition,
                                                  tuple(domains.get(member,())) if isinstance(domains,dict) else ()))
        return identity

    for family in families:
        present = [member for member in family.members if member.event_ref in event_operations]
        if not present:
            continue
        domains = {member.event_ref:member.coordinates for member in present}
        if family.loop_ref is None:
            for member in present:
                region = placements.get(member.event_ref)
                if region not in ('pre','post'):
                    requirements.append((member.event_ref,'template_one_time_placement_missing'))
                    dispositions.append(EventDisposition(member.event_ref,None,region,'unresolved',member.coordinates))
                    continue
                add((member.event_ref,),region,event_operations[member.event_ref],domains)
            continue
        equivalent = (family.dense_domain and
            all(signature(event_operations[m.event_ref]) == signature(event_operations[present[0].event_ref])
                for m in present))
        if equivalent:
            add(tuple(m.event_ref for m in present),'body',event_operations[present[0].event_ref],domains)
            continue
        for member in present:
            complete, reasons = domain_coverage(member.coordinates,minimum,count)
            if not complete:
                requirements.append((member.event_ref,'template_slot_equivalence_pending',reasons))
                dispositions.append(EventDisposition(member.event_ref,None,'body','unresolved',member.coordinates))
                continue
            add((member.event_ref,),'body',event_operations[member.event_ref],domains)

    for event_ref in controls:
        dispositions.append(EventDisposition(event_ref,None,None,'dependency_only_control'))

    active = set(event_operations)
    accounted = {row.event_ref for row in dispositions}
    requirements.extend((event_ref,'template_event_unaccounted') for event_ref in sorted(active-accounted))
    inventory = tuple((row.event_ref,row.disposition,row.operation_ref,row.region)
                      for row in dispositions)
    audit = (('active_events',len(active)),('accounted_events',len(active & accounted)),
             ('control_events',len(controls)),('operation_templates',len(operations)),
             ('control_projection',tuple(control_projection)))
    return OperationTemplateProjection(operations=tuple(operations.values()),
        dispositions=tuple(dispositions),control_projection=tuple(control_projection),
        inventory=inventory,requirements=tuple(dict.fromkeys(requirements)),audit=audit)


def maps(product):
    operations = {operation.instance_id:operation for operation in product.operations}
    event_map = {row.event_ref:row.operation_ref for row in product.dispositions if row.operation_ref is not None}
    regions = {row.operation_ref:row.region for row in product.dispositions if row.operation_ref is not None}
    return operations,event_map,regions
