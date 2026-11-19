"""Locate WS carrier-loop candidates from protocol object coupling.

Membership is not a dependency proof. This step neither closes generations nor
uses workload, graph reachability or source traversal order to invent a release.
Unknown loop bounds must not turn a carrier loop into an auxiliary serial loop.
"""
from collections import defaultdict
from ..facts import integer
from .normalize import Pending, slot_expression, check_arithmetic


def slot_bounds(facts, event, resource):
    """Independent possible slot ranges, never same-round slot equality.

    The same source variable can occur on both roles, but the matching rounds
    can differ. Range separation is safe; comparing k%2 to (k%2)^1 in one
    shared variable frame would incorrectly exclude cross-round coupling.
    """
    try:
        expr = slot_expression(facts, resource)
        analyzer = facts.q.tvm.arith.Analyzer()
        for axis in facts.m.contexts[event.context_ref].axes:
            lo, n = integer(axis['lower'].value), integer(axis['extent'].value)
            if lo is not None and n is not None and n > 0 and axis.get('step', 1) == 1:
                analyzer.bind(facts.m.symbol_objects[axis['axis_id']], facts.q.tvm.ir.Range(lo,n))
        check_arithmetic(facts, analyzer, expr)
        bound = analyzer.const_int_bound(expr)
        if -(1<<63) < bound.min_value <= bound.max_value < (1<<63)-1:
            return (bound.min_value, bound.max_value)
    except Pending:
        pass
    return None


def inventory(facts, prepared):
    rows = []
    for record in prepared.protocol_inputs:
        mechanism, action = record['mechanism'], record['action']
        if mechanism not in ('mbarrier','named_barrier'):
            continue
        event = prepared.events[record['event_ref']]
        chain = prepared.event_placements[event.event_id]['loop_refs']
        if any(prepared.loops[r]['empty'] for r in chain):
            continue
        # Proven inactive protocol actions do not create candidate membership.
        domain = event.participants.value or {}
        if any(f and f.state == 'known' and integer(f.value) == 0
               for f in (domain.get('activation'), domain.get('count'))):
            continue
        channel, slots = None, None
        if mechanism == 'mbarrier':
            resource = record.get('resource') or {}
            if resource.get('storage_ref'):
                channel = (mechanism,resource['storage_ref'])
                slots = slot_bounds(facts,event,resource)
            contributes = action in ('arrive','arrive_expect_tx','expect_tx','submit','associate_cp_async')
            waits = action == 'wait'
        else:
            operands = facts.m.operations[event.operation_ref].operands
            value = operands[-2].resolved_value if len(operands) >= 2 else None
            identity = integer(value.value) if value and value.state == 'known' else None
            if identity is not None:
                channel,slots = (mechanism,identity),(identity,identity)
            contributes = action in ('arrive','rendezvous')
            waits = action == 'rendezvous'
        if contributes or waits:
            rows.append(dict(event_ref=event.event_id,loop_ref=chain[0] if chain else None,
                loop_stack=tuple(chain),channel=channel,slot_bounds=slots,
                contributes=contributes,waits=waits))
    return tuple(rows)


def group(rows, loops, actor_overlap, owner):
    """Pure candidate grouping. The callback reads frozen participant facts."""
    buckets = defaultdict(list)
    for row in rows:
        if row['channel'] is not None:
            buckets[row['channel']].append(row)
    links, boundary_links, neighbors = [], [], defaultdict(set)
    for channel, actions in buckets.items():
        for source in actions:
            if not source['contributes']:
                continue
            for target in actions:
                if not target['waits'] or source['event_ref'] == target['event_ref']:
                    continue
                a,b = source['slot_bounds'],target['slot_bounds']
                if a is not None and b is not None and (a[1]<b[0] or b[1]<a[0]):
                    continue
                overlap = actor_overlap(source['event_ref'],target['event_ref'])
                if overlap is True:
                    continue
                left,right = source['loop_ref'],target['loop_ref']
                evidence = dict(source_event_ref=source['event_ref'],target_event_ref=target['event_ref'],
                    source_loop_ref=left,target_loop_ref=right,channel=channel,
                    source_slot_bounds=a,target_slot_bounds=b,
                    actor_relation='disjoint' if overlap is False else 'unresolved',
                    interpretation='candidate_object_coupling_not_generation_order')
                if left is None or right is None:
                    boundary_links.append(evidence)
                else:
                    links.append(evidence)
                    neighbors[left].add(right); neighbors[right].add(left)
    components, visited = [], set()
    for seed in sorted(neighbors):
        if seed in visited:
            continue
        pending, members = [seed], set()
        while pending:
            ref = pending.pop()
            if ref in members:
                continue
            members.add(ref);pending.extend(neighbors[ref]-members)
        visited.update(members)
        components.append(dict(component_ref=owner+'/loop-group:'+str(len(components)),
            loop_refs=tuple(sorted(members)),
            coupling_refs=tuple(i for i,e in enumerate(links)
                                if e['source_loop_ref'] in members and e['target_loop_ref'] in members)))
    # A protocol-bearing loop lacking a matched peer is unresolved, not proven
    # auxiliary. In particular this preserves unknown main axes in FP8 cases.
    bearing={r['loop_ref'] for r in rows if r['loop_ref'] is not None}
    unmatched=tuple(sorted(bearing-visited))
    roots={ref for ref,loop in loops.items() if loop.get('parent_loop_ref') is None
           and not loop.get('empty') and not loop.get('transparent_task_wrapper')}
    return dict(schema='frontend-ws-loop-selection/v1',components=tuple(components),
        candidate_loop_refs=tuple(sorted(visited)),auxiliary_loop_refs=tuple(sorted(roots-bearing)),
        unmatched_protocol_loop_refs=unmatched,couplings=tuple(links),
        boundary_couplings=tuple(boundary_links),protocol_inventory=rows,
        requirements=tuple(dict(code='ws_loop_protocol_peer_unresolved',owner=ref) for ref in unmatched),
        selection_basis='protocol_object_coupling_before_extent_validation')


def select(facts, prepared):
    rows = inventory(facts,prepared)
    return group(rows,prepared.loops,
        lambda a,b:facts.actor_overlap(prepared.events[a],prepared.events[b]),prepared.source_node_ref)
