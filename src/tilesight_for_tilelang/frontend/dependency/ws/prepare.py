"""Prepare guarded WS event streams without executing or unrolling loops.

This is input to the WS solver, not a scheduled Region or an alternative S7
entry. Source order is only order within the retained structure; no inter-actor
edge follows from this traversal. Participant domains and work references stay
on the common Event contract. All conditions retain their context references.
"""
from .contracts import WSInputs
from ..facts import integer


MBARRIER_ACTIONS = {
    'tl.mbarrier_wait_parity': 'wait', 'tl.barrier_wait': 'wait',
    'tirx.ptx_arrive_barrier': 'arrive', 'tl.ptx_arrive_barrier': 'arrive',
    'tl.mbarrier_arrive': 'arrive', 'tl.barrier_arrive': 'arrive',
    'tirx.ptx_arrive_barrier_expect_tx': 'arrive_expect_tx',
    'tl.mbarrier_expect_tx': 'expect_tx',
    'tl.ptx_cp_async_barrier_noinc': 'associate_cp_async',
}
QUEUE_ACTIONS = {
    'tl.wait_wgmma': ('wgmma_group', 'wait'),
    'tl.warpgroup_wait': ('wgmma_group', 'wait'),
    'tl.warpgroup_commit_batch': ('wgmma_group', 'commit'),
    'tirx.ptx_commit_group': ('cp_async_group', 'commit'),
    'tl.cp_async_commit': ('cp_async_group', 'commit'),
    'tirx.ptx_wait_group': ('cp_async_group', 'wait'),
    'tl.cp_async_wait': ('cp_async_group', 'wait'),
}


def protocol_input(facts, event):
    op = facts.m.operations[event.operation_ref]
    name = op.semantics['opcode']
    if event.completion_contract:
        return dict(event_ref=event.event_id, **event.completion_contract)
    transfer = op.semantics.get('transfer') or {}
    submit = transfer.get('completion_protocol') == 'cp_async_group'
    tile_async = name == 'tl.tileop.async_copy'
    rendezvous = name in ('tirx.tvm_storage_sync', 'tir.tvm_storage_sync')
    named_arrive = name == 'tl.named_barrier_arrive'
    operand_fence = name == 'tl.warpgroup_fence_operand'
    proxy_fence = name == 'tl.fence_proxy_async'
    if name == 'tl.warpgroup_arrive':
        return dict(event_ref=event.event_id, mechanism='wgmma_issue_fence', action='fence',
                    async_completion=False, rule_ref='ptx/wgmma.fence.sync.aligned')
    if not submit and not tile_async and not rendezvous and not named_arrive and not operand_fence and not proxy_fence and name not in MBARRIER_ACTIONS and name not in QUEUE_ACTIONS:
        return None
    values = {p.operand_id.rsplit('/', 1)[-1]: dict(operand_ref=p.operand_id,
              expr_ref=p.expr_ref, value=p.resolved_value) for p in op.operands if p.role != 'resource'}
    if proxy_fence:
        return dict(event_ref=event.event_id, mechanism='async_proxy', action='fence',
                    parameters=values, memory_scope='shared::cta', async_completion=False,
                    rule_ref='tilelang/fence.proxy.async.shared::cta')
    if submit or tile_async:
        implicit = tile_async and integer((op.semantics.get('annotations') or {}).get(
            'no_implicit_async_commit_wait', 0)) == 0
        return dict(event_ref=event.event_id,
                    mechanism='cp_async_group' if not tile_async or implicit else 'async_copy_unknown', action='submit',
                    parameters=values, access_refs=tuple(a.access_id for a in event.accesses),
                    annotations=op.semantics.get('annotations'),
                    implicit_commit=implicit, implicit_wait=implicit)
    if rendezvous:
        # The solver interprets scope/id/count with this event's participants;
        # inventory does not assume a full-CTA rendezvous or async completion.
        return dict(event_ref=event.event_id, mechanism='named_barrier' if len(op.operands)==3 else 'storage_sync', action='rendezvous',
                    parameters=values)
    if named_arrive or operand_fence:
        return dict(event_ref=event.event_id,mechanism='named_barrier' if named_arrive else 'register_fence',
                    action='arrive' if named_arrive else 'fence',parameters=values)
    if name in QUEUE_ACTIONS:
        mechanism, action = QUEUE_ACTIONS[name]
        return dict(event_ref=event.event_id, mechanism=mechanism, action=action, parameters=values)
    p = next((p for p in op.operands if p.role == 'resource'), None)
    a = p.address.value if p and isinstance(p.address.value, dict) else {}
    return dict(event_ref=event.event_id, mechanism='mbarrier', action=MBARRIER_ACTIONS[name],
        resource=dict(operand_ref=p.operand_id if p else None, expr_ref=p.expr_ref if p else None,
                      storage_ref=a.get('storage_ref'), view_ref=a.get('view_ref'),
                      offsets=tuple(a.get('offsets', ())),
                      precision=p.address.certainty if p else None), parameters=values)


def prepare(facts, root, *, select_loops=True):
    from .boundaries import source_order
    m = facts.m
    order=source_order(facts)
    events, placements, loops, streams, stream_keys, protocols = {}, {}, {}, {}, {}, []
    included = set()

    def walk(node, loop_stack=(), branch_path=()):
        included.add(node.node_id)
        temporal = node.kind in ('loop', 'while') and node.attributes.get('axis_kind') == 'temporal_loop'
        axis = facts.axis(node) if temporal else None
        if temporal:
            loops[node.node_id] = dict(node_ref=node.node_id, axis=axis,
                parent_loop_ref=loop_stack[-1] if loop_stack else None,
                empty=bool(node.attributes.get('empty_iteration_domain')),
                protocol_event_refs=[], event_refs=[])
        own = []
        for oid in node.operation_refs:
            if not m.operations[oid].active:
                continue
            e = facts.event(oid, {}, '')
            events[e.event_id] = e
            own.append(e.event_id)
            placements[e.event_id] = dict(node_ref=node.node_id, loop_refs=loop_stack,
                                          branch_path=branch_path, source_ordinal=order[oid])
            key = facts.actor_key(e)
            sid = stream_keys.setdefault(key, root.node_id + '/actor:' + str(len(stream_keys)))
            stream = streams.setdefault(sid, dict(stream_id=sid, participant_fact_refs=[], event_refs=[]))
            stream['event_refs'].append(e.event_id)
            # The event is authoritative: activation can differ between events
            # sharing the same physical domain. Do not copy one event's guards
            # onto its entire actor stream.
            stream['participant_fact_refs'].append(e.operation_ref)
            record = protocol_input(facts, e)
            if record:
                protocols.append(record)
            for ref in loop_stack:
                loops[ref]['event_refs'].append(e.event_id)
                if record:
                    loops[ref]['protocol_event_refs'].append(e.event_id)
        children = []
        for edge, ref in node.children:
            if node.selected_edge and edge != node.selected_edge:
                continue
            path = branch_path + ((node.node_id, edge),) if node.kind == 'branch' else branch_path
            children.append((edge, walk(m.nodes[ref], loop_stack + (node.node_id,) if temporal else loop_stack, path)))
        return dict(node_ref=node.node_id, kind=node.kind, event_refs=tuple(own), children=tuple(children),
                    entry_context_ref=node.entry_context_ref, exit_context_ref=node.exit_context_ref,
                    selected_edge=node.selected_edge, loop_ref=node.node_id if temporal else None,
                    predicate_ref=node.expr_refs.get('predicate'),
                    branch_classification=node.attributes.get('branch_classification'))

    structure = walk(root)
    resources = {p['resource']['storage_ref'] for p in protocols if p.get('resource')}
    resources.discard(None)
    initializations = []
    # Initialization metadata is owned by S1 and may be on an enclosing block.
    for node in m.nodes.values():
        for symbol, thresholds in node.attributes.get('barrier_initialization', ()):
            for ref, storage in m.storages.items():
                if ref in resources and storage['symbol_ref'] == symbol:
                    initializations.append(dict(source_node_ref=node.node_id, storage_ref=ref,
                                                threshold_by_slot=tuple(thresholds)))
    external = []
    for op in m.operations.values():
        if not op.active or op.owner_node_ref in included:
            continue
        if (op.semantics['opcode'] not in MBARRIER_ACTIONS
                and op.semantics['opcode'] != 'tl.tileop.tma_copy'
                and (op.semantics.get('transfer') or {}).get('completion_protocol') != 'mbarrier'):
            continue
        e = facts.event(op.instance_id, {}, '')
        p = protocol_input(facts, e)
        if p and (p.get('resource') or {}).get('storage_ref') in resources:
            external.append(dict(operation_ref=op.instance_id, context_ref=e.context_ref,
                                 source_node_ref=op.owner_node_ref, protocol=p))
    role_hints = {ref: m.nodes[ref].attributes['ws'] for ref in included if 'ws' in m.nodes[ref].attributes}
    prepared = WSInputs(source_node_ref=root.node_id, structure=structure, events=events,
                event_placements=placements, actor_streams=streams, loops=loops,
                protocol_inputs=tuple(protocols), barrier_initializations=tuple(initializations),
                external_protocol_refs=tuple(external), role_hints=role_hints,
                policy=dict(main_loop_expansion=False, work_profiles='reference_only',
                            source_order_is_inter_actor_order=False,
                            guards='consume_event_context', primary_loop_selection='protocol_coupling_then_domain_validation'))
    from .tasks import prepare_tasks
    prepare_tasks(prepared)
    if select_loops:
        from .selection import select
        prepared.loop_selection = select(facts, prepared)
    return prepared
