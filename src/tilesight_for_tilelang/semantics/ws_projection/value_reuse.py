"""Project workload CSE completion identities without rediscovering expressions."""
from collections import defaultdict
from ..scheduling_plan.composition.program_table.contracts import Dependency


def reuse_dependencies(mapping, events, sources):
    index, issues, edges = defaultdict(list), [], []

    def key(instance, source=None):
        event = events[instance.event_ref]
        if not instance.endpoint_ref.startswith(instance.source_work_ref):
            raise ValueError('prepared instance lacks its source identity prefix')
        occurrence = instance.endpoint_ref[len(instance.source_work_ref):]
        p = event.participants
        return (source or instance.source_work_ref, occurrence, instance.axis_ref,
                instance.coordinate, p.frame, p.box.bounds)

    local = [i for i in mapping.instances if i.kind == 'thread_event' and i.work_ownership == 'local']
    for instance in local:
        index[key(instance)].append(instance)
    for instance in local:
        source = sources.get(instance.source_work_ref)
        reuse = dict(source.fact.attributes).get('reuse_source') if source else None
        if reuse is None:
            continue
        candidates = index.get(key(instance, str(reuse)), ())
        if len(candidates) != 1:
            issues.append((instance.endpoint_ref, 'ws_reused_value_instance_missing')); continue
        edges.append(Dependency(mapping.scope_id + ':' + candidates[0].instance_id, 'done',
                                mapping.scope_id + ':' + instance.instance_id, 'start', 0))
    return tuple(edges), tuple(issues)
