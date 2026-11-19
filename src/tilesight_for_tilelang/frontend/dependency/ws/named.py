"""Named-barrier generations from disjoint contributor strands.

bar.sync both arrives and waits. Its arrival is distinct from release; two
sync contributors must never wait for one another's completed sync operation.
Ranks cover prefix, periodic body and suffix without expanding iterations.
"""
from collections import defaultdict
from ..facts import integer
from ..synchronization import complete_warps
from .domains import occurrences
from .queues import sections,coordinate,endpoint_bindings
from .series import intersection,last
from .normalize import Pending


def analyze(facts,prepared):
    groups=defaultdict(list);requirements=[];invalid=set()
    def pending(code,owner,identity=None):
        requirements.append(dict(code=code,owner=owner,identity=identity,consumer='ws_named_barrier'))
        invalid.add(identity)
    for record in prepared.protocol_inputs:
        if record['mechanism']!='named_barrier':continue
        event=prepared.events[record['event_ref']];op=facts.m.operations[event.operation_ref]
        args=op.operands[-2:];identity=None
        try:
            if len(op.operands)!=(3 if record['action']=='rendezvous' else 2):
                raise Pending('ws_named_arguments_unresolved')
            if record['action']=='rendezvous':
                scope=op.operands[0].resolved_value
                if scope.state!='known' or str(scope.value).strip('"') not in ('shared','shared.dyn'):
                    raise Pending('ws_named_scope_unresolved')
            identity,count=(integer(p.resolved_value.value) if p.resolved_value.state=='known' else None for p in args)
            if identity is None or not 0<=identity<16 or count is None or count<=0 or count%32:
                raise Pending('ws_named_arguments_unresolved')
            if not complete_warps(facts,event):raise Pending('ws_named_participants_unresolved')
            key=facts.actor_key(event)
            if len(key)!=3 or key[1]!='points':raise Pending('ws_named_participants_unresolved')
            domain=occurrences(facts,prepared,event)
            if not domain:continue
            place=prepared.event_placements[event.event_id]
            groups[identity].append(dict(event_ref=event.event_id,kind=record['action'],
                actor=key,credit=len(key[2]),threshold=count,source_ordinal=place['source_ordinal'],
                loop_ref=place['loop_refs'][0] if place['loop_refs'] else None,occurrences=domain))
        except Pending as exc:pending(str(exc),event.event_id,identity)
    channels=[];relations=[]
    for identity,actions in groups.items():
        channel=dict(identity=identity,status='unresolved',strands=[],exit_arrivals=[])
        channels.append(channel)
        if identity in invalid or None in invalid:continue
        try:
            # An unconsumed external use must not silently reset generation 0.
            for external in prepared.external_protocol_refs:
                r=external['protocol']
                if r['mechanism']=='named_barrier':
                    op=facts.m.operations[external['operation_ref']]
                    value=op.operands[-2].resolved_value
                    if value.state!='known' or integer(value.value)==identity:
                        raise Pending('ws_named_entry_generation_unresolved')
            threshold=actions[0]['threshold'];channel['threshold']=threshold
            if any(a['threshold']!=threshold for a in actions):raise Pending('ws_named_threshold_varies')
            actors=defaultdict(list)
            for a in actions:actors[a['actor']].append(a)
            keys=list(actors)
            if any(a[0]!=b[0] or set(a[2])&set(b[2]) for i,a in enumerate(keys) for b in keys[i+1:]):
                raise Pending('ws_named_contributors_overlap')
            if sum(len(a[2]) for a in actors)!=threshold:raise Pending('ws_named_credit_mismatch')
            # A finite bar.arrive can seed the first rendezvous of its own
            # actor. The peer's first arrive then belongs to generation 1,
            # not generation 0. Credits are instruction occurrences: counting
            # one fixed contribution per actor would shift every later wait.
            bootstrap = None
            if len(actors) == 2 and all(len(k[2]) * 2 == threshold for k in actors):
                for key, items in actors.items():
                    ordered = sorted(items, key=lambda a: a['source_ordinal'])
                    first = ordered[0]
                    peer = next(k for k in actors if k != key)
                    if (first['kind'] == 'arrive' and first['loop_ref'] is None
                            and len(first['occurrences']) == 1 and first['occurrences'][0]['count'] == 1
                            and len(ordered) > 1 and all(a['kind'] == 'rendezvous' for a in ordered[1:])
                            and all(a['kind'] == 'arrive' for a in actors[peer])):
                        bootstrap = (key, first)
                        # The peer must be blocked on the opposite channel
                        # until this actor has passed its first rendezvous.
                        # Without that evidence the finite credit could race
                        # with the peer, and its generation cannot be inferred.
                        releases = []
                        sync = ordered[1]
                        peer_first = min(actors[peer], key=lambda a: a['source_ordinal'])
                        for other_id, other in groups.items():
                            if other_id == identity or other_id in invalid:
                                continue
                            senders = [a for a in other if a['actor'] == key]
                            receivers = [a for a in other if a['actor'] == peer]
                            if (senders and receivers and len(senders)+len(receivers) == len(other)
                                    and all(a['threshold'] == threshold and a['loop_ref'] is not None for a in other)
                                    and all(a['kind'] == 'arrive' and a['loop_ref'] == sync['loop_ref']
                                            and a['source_ordinal'] > sync['source_ordinal'] for a in senders)
                                    and all(a['kind'] == 'rendezvous' and a['loop_ref'] == peer_first['loop_ref']
                                            and a['source_ordinal'] < peer_first['source_ordinal'] for a in receivers)):
                                releases.append(other_id)
                        if not releases:
                            bootstrap = None
                            continue
                        channel['initial_credit'] = dict(event_ref=first['event_ref'], credit=first['credit'],
                            generation=0, ordering_channels=tuple(releases), rule='finite_seed_then_peer_handoff')
                        break
            ranked=[];totals=[]
            for key,items in actors.items():
                base=0 if bootstrap is None or key == bootstrap[0] else 1
                rows=[]
                if bootstrap is not None and key == bootstrap[0]:
                    seed = bootstrap[1]
                    part = sections(prepared, [seed], facts)[0]
                    rows.append(dict(action=seed, section=part, generations=dict(first=0, step=1, count=1)))
                    items = [a for a in items if a is not seed]
                for part in sections(prepared,items,facts):
                    q=len(part['actions'])
                    for i,a in enumerate(part['actions']):
                        rank=dict(first=base+i,step=q,count=part['count'])
                        rows.append(dict(action=a,section=part,generations=rank))
                    base+=q*part['count']
                totals.append(base);ranked.extend(rows)
                channel['strands'].append(dict(participant_ref=items[0]['event_ref'],credit=len(key[2]),
                    generation_count=base,event_refs=tuple(a['event_ref'] for a in items)))
            closed=min(totals);channel['closed_generation_count']=closed
            ready=dict(first=0,step=1,count=closed)
            # A strand's nth arrive contributes to generation n. Unmatched
            # finite-tail credits are retained, never folded into round zero.
            for row in ranked:
                rank=row['generations'];a=row['action']
                if last(rank)>=closed:
                    start=max(0,(closed-rank['first']+rank['step']-1)//rank['step'])
                    channel['exit_arrivals'].append(dict(event_ref=a['event_ref'],credit=a['credit'],
                        inner_bindings=a.get('inner_bindings',()),
                        generations=dict(first=rank['first']+start*rank['step'],step=rank['step'],count=rank['count']-start)))
                if a['kind']!='rendezvous':continue
                if last(rank)>=closed:raise Pending('ws_named_wait_generation_incomplete')
            local=[]
            for target in ranked:
                if target['action']['kind']!='rendezvous':continue
                for source in ranked:
                    hit=intersection(source['generations'],target['generations'])
                    if not hit:continue
                    hit=intersection(hit,ready)
                    if not hit:continue
                    def endpoint(row):
                        ranks=row['generations'];first=(hit['first']-ranks['first'])//ranks['step']
                        step=hit['step']//ranks['step'] if hit['count']>1 else 1
                        return coordinate(row['section'],first,step,hit['count'],row['action'])
                    local.append(dict(source=source['action']['event_ref'],target=target['action']['event_ref'],
                        source_event='start',target_event='start',source_coordinates=endpoint(source),
                        target_coordinates=endpoint(target),source_loop_ref=source['section']['loop_ref'],
                        target_loop_ref=target['section']['loop_ref'],generations=hit,identity=identity,
                        **endpoint_bindings(source['action'],'source'),
                        **endpoint_bindings(target['action'],'target'),
                        source_is_sync=source['action']['kind']=='rendezvous',reason='named_barrier_release'))
            relations.extend(local);channel['status']='closed'
        except Pending as exc:pending(str(exc),actions[0]['event_ref'],identity)
    return dict(channels=channels,relations=relations,requirements=requirements,main_loop_expansion=False)
