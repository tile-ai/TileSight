"""Order a finite region for complete-before-next execution, retaining events."""
from dataclasses import replace
from graphlib import TopologicalSorter, CycleError
from .model_facts import Dependency


def serialize_region(operations, dependencies):
    rows, endpoints, audit = {}, {}, []
    for op in operations:
        # Only explicitly modeled zero-work protocol endpoints may be split.
        split = op.family in ('control','synchronization') and not op.quantities and not op.issues
        if split:
            for event in ('start','done'):
                key=op.instance_id+':serial:'+event
                rows[key]=replace(op,instance_id=key,accesses=(),
                    family='synchronization',name='serial_protocol_endpoint',
                    disposition='control_endpoint',attributes=op.attributes+(
                        ('original_event',event),('original_instance',op.instance_id)))
                endpoints[op.instance_id,event]=key
        else:
            rows[op.instance_id]=op
            for event in ('start','done'):endpoints[op.instance_id,event]=op.instance_id
        audit.append((op.instance_id,endpoints[op.instance_id,'start'],endpoints[op.instance_id,'done']))
    graph={i:set() for i in rows}
    edges=[]
    for original,start,done in audit:
        if start!=done:
            graph[done].add(start)
            edges.append(Dependency(start,'done',done,'start',0))
    issues=[]
    for e in dependencies:
        if e.distance:
            issues.append((e.source,e.target,'serial_region_has_recurrence'));continue
        a,b=endpoints[e.source,e.source_event],endpoints[e.target,e.target_event]
        if a==b:
            if (e.source_event,e.target_event)==('done','start'):
                issues.append((e.source,'serial_self_completion_cycle'))
            continue
        graph[b].add(a)
        edges.append(replace(e,source=a,target=b))
    try:order=tuple(TopologicalSorter(graph).static_order())
    except CycleError as error:
        return (),(),tuple(audit),(('serial_region_event_cycle',tuple(error.args[1])),)
    return tuple(rows[i] for i in order),tuple(dict.fromkeys(edges)),tuple(audit),tuple(issues)
