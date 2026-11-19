"""Task/inner-loop inventory for WS, before any protocol or cost modeling.

Source loop membership remains available independently of the solver's carrier
coordinate. A singleton task wrapper can be removed exactly; a multi-task
wrapper cannot be removed merely because its inner pipeline looks repetitive.
"""
from ..facts import integer


def identify(prepared):
    protocols = {p['event_ref'] for p in prepared.protocol_inputs}
    tasks = []
    for ref, loop in prepared.loops.items():
        children = tuple(r for r, x in prepared.loops.items() if x['parent_loop_ref'] == ref)
        nested = tuple(r for r in children if prepared.loops[r]['protocol_event_refs'])
        if not nested:
            continue
        axis = loop['axis']
        lo = integer(axis['lower'].value) if axis else None
        count = integer(axis['extent'].value) if axis else None
        own = tuple(e for e in loop['event_refs'] if e in protocols and
                    prepared.event_placements[e]['loop_refs'][-1] == ref)
        tasks.append(dict(task_loop_ref=ref, task_axis=axis,
            inner_protocol_loop_refs=nested, task_boundary_protocol_refs=own,
            lower=lo, count=count,
            classification='singleton_task' if count == 1 else 'repeated_task_candidate' if count is not None and count > 1
                           else 'task_domain_unresolved',
            basis='nested_temporal_protocol_structure',
            interpretation='candidate_not_persistent_semantic_proof',
            source_event_refs=tuple(loop['event_refs'])))
    return tuple(tasks)


def prepare_tasks(prepared):
    tasks = identify(prepared)
    # Exact simplification only. Repeated task domains are retained until their
    # boundary state and inner-carrier mapping have been proved.
    transparent = {r['task_loop_ref'] for r in tasks if r['classification'] == 'singleton_task'
                   and r['lower'] is not None and r['task_axis'].get('step', 1) == 1}
    for p in prepared.event_placements.values():
        p['source_loop_refs'] = p['loop_refs']
        p['loop_refs'] = tuple(r for r in p['loop_refs'] if r not in transparent)
    for ref, loop in prepared.loops.items():
        loop['source_parent_loop_ref'] = loop['parent_loop_ref']
    for ref, loop in prepared.loops.items():
        parent = loop['source_parent_loop_ref']
        while parent in transparent:
            parent = prepared.loops[parent]['source_parent_loop_ref']
        loop['parent_loop_ref'] = parent
        loop['transparent_task_wrapper'] = ref in transparent
    prepared.task_analysis = dict(schema='frontend-ws-tasks/v1', tasks=tasks,
        transparent_loop_refs=tuple(sorted(transparent)),
        main_loop_expansion=False,
        repeated_tasks='retained_source_domain')
