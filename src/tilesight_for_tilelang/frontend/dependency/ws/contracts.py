"""S6-owned WS inputs. These are not an alternate assembly interface."""
from dataclasses import dataclass, field


@dataclass
class WSInputs:
    source_node_ref: str
    structure: dict
    events: dict
    event_placements: dict
    actor_streams: dict
    loops: dict
    protocol_inputs: tuple
    barrier_initializations: tuple
    external_protocol_refs: tuple
    role_hints: dict
    policy: dict
    loop_selection: dict = field(default_factory=dict)
    protocol_analysis: dict = field(default_factory=dict)
    queue_analysis: dict = field(default_factory=dict)
    named_analysis: dict = field(default_factory=dict)
    memory_analysis: dict = field(default_factory=dict)
    graph_analysis: dict = field(default_factory=dict)
    projection_analysis: dict = field(default_factory=dict)
    schema: str = 'frontend-ws-preparation/v1'
    status: str = 'prepared_not_solved'
    task_analysis: dict = field(default_factory=dict)


def validate_inputs(module, prepared):
    """Structural reference audit only, never a semantic precision gate."""
    errors, visited = [], []
    def walk(node):
        visited.extend(node['event_refs'])
        for _, child in node['children']:
            walk(child)
    walk(prepared.structure)
    if len(visited) != len(set(visited)) or set(visited) != prepared.events.keys():
        errors.append('ws_structure_event_inventory_mismatch')
    if prepared.event_placements.keys() != prepared.events.keys():
        errors.append('ws_placement_inventory_mismatch')
    streams = [ref for stream in prepared.actor_streams.values() for ref in stream['event_refs']]
    if len(streams) != len(set(streams)) or set(streams) != prepared.events.keys():
        errors.append('ws_actor_stream_inventory_mismatch')
    for ref, event in prepared.events.items():
        op = module.operations.get(event.operation_ref)
        if op is None or not op.active or op.source_id != event.source_operation_ref:
            errors.append('ws_source_operation_reference_mismatch')
            continue
        if event.context_ref != op.execution_context_ref or event.context_ref not in module.contexts:
            errors.append('ws_context_reference_mismatch')
        if event.participants is not op.participants:
            projection = prepared.task_analysis.get('averaging', {}).get('participant_projection', {}).get(ref)
            if (not projection or projection['operation_ref'] != op.instance_id
                    or projection['context_ref'] != op.execution_context_ref
                    or projection['source_frame'] != tuple(op.participants.value.get('frame', ()))
                    or tuple(event.participants.value.get('frame', ())) != projection['source_frame']):
                errors.append('ws_participants_rebound')
        if event.work_profile_refs != tuple(op.work.get('profile_refs', ())):
            errors.append('ws_work_rebound')
        if any(ref not in module.work_profiles for ref in event.work_profile_refs):
            errors.append('ws_work_reference_missing')
        placement = prepared.event_placements.get(ref, {})
        if any(loop not in prepared.loops for loop in placement.get('loop_refs', ())):
            errors.append('ws_loop_reference_missing')
    for p in prepared.protocol_inputs:
        if p['event_ref'] not in prepared.events:
            errors.append('ws_protocol_event_missing')
    for relation in prepared.protocol_analysis.get('relations', ()):
        batch=relation.get('generation_batch')
        pair_count=(batch['occurrence_count'] if batch else relation['generations']['count'])
        if batch and (batch['kind']!='finite_section_to_generation'
                      or batch['loop_ref']!=relation['source_loop_ref']
                      or relation['generations']['count']!=1
                      or relation['target_coordinates']['step']!=0):
            errors.append('ws_protocol_batch_mapping_invalid')
        for side in ('source','target'):
            external={r['operation_ref'] for r in prepared.external_protocol_refs}
            if relation[side] not in prepared.events and not (
                    relation.get(side+'_location')=='external' and relation[side] in external):
                errors.append('ws_protocol_relation_event_missing')
            loop=relation[side+'_loop_ref'];coordinates=relation[side+'_coordinates']
            if loop is not None and loop not in prepared.loops:
                errors.append('ws_protocol_relation_loop_missing')
            if loop is None and (coordinates.get('kind')!='once' or
                                (coordinates['step']!=0 if batch else coordinates['count']!=1)):
                errors.append('ws_protocol_boundary_coordinate_invalid')
            if coordinates['count']!=pair_count or coordinates['count']<=0 or (
                    coordinates['step']<0 if batch and side=='target' else coordinates['step']<=0):
                errors.append('ws_protocol_relation_domain_invalid')
    for strand in prepared.queue_analysis.get('strands', ()):
        for relation in (*strand['relations'],*strand.get('read_completions',())):
            counts=[]
            for side in ('source','target'):
                if relation[side] not in prepared.events:
                    errors.append('ws_queue_relation_event_missing')
                loop=relation[side+'_loop_ref'];coordinates=relation[side+'_coordinates']
                if loop is not None and loop not in prepared.loops:
                    errors.append('ws_queue_relation_loop_missing')
                if loop is None and (coordinates['kind']!='once' or coordinates['step']!=0):
                    errors.append('ws_queue_boundary_coordinate_invalid')
                if coordinates['count']<=0 or coordinates['step']<0:
                    errors.append('ws_queue_relation_domain_invalid')
                counts.append(coordinates['count'])
            if counts[0]!=counts[1]:errors.append('ws_queue_relation_domain_mismatch')
    memory=prepared.memory_analysis
    for relation in (*memory.get('local_relations',()),*memory.get('handoff_relations',())):
        counts=[]
        for side in ('source','target'):
            if relation[side] not in prepared.events:errors.append('ws_memory_event_missing')
            view=memory['views'].get(relation[side+'_domain_ref'])
            if view is None or view['source_event_ref']!=relation[side]:errors.append('ws_memory_domain_missing')
            if relation[side+'_access_ref'] not in memory['accesses']:errors.append('ws_memory_access_missing')
            domain=relation[side+'_coordinates'];counts.append(domain['count'])
            if domain['count']<=0 or domain['step']<0:errors.append('ws_memory_domain_invalid')
        if counts[0]!=counts[1]:errors.append('ws_memory_domain_mismatch')
    graph=prepared.graph_analysis
    for relation in graph.get('relations',()):
        counts=[]
        for side in ('source','target'):
            domain=graph['domains'].get(relation[side+'_domain_ref'])
            if domain is None or domain['source_event_ref']!=relation[side]:errors.append('ws_graph_endpoint_missing')
            value=relation[side+'_coordinates'];counts.append(value['count'])
            if value['count']<=0 or value['step']<0:errors.append('ws_graph_coordinate_invalid')
            elif domain is not None:
                span=domain['coordinates'];end=value['first']+value['step']*(value['count']-1)
                limit=span['first']+span['step']*(span['count']-1)
                if (value['first']<span['first'] or end>limit
                        or (value['first']-span['first'])%span['step']
                        or value['count']>1 and value['step']%span['step']):
                    errors.append('ws_graph_coordinate_outside_domain')
        if counts[0]!=counts[1]:errors.append('ws_graph_pair_count_mismatch')
        if relation['source_event'] not in ('start','done') or relation['target_event']!='start':errors.append('ws_graph_event_invalid')
    return sorted(set(errors))
