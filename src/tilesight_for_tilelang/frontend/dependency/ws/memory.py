"""WS role-local access frontiers over immutable source-operation facts.

Occurrence views bind only finite inner coordinates. Main axes stay symbolic;
the output refers to source events and explicit occurrence domains. Address
uncertainty is a conservative overlap, not an admission gate.
"""
from dataclasses import replace
from collections import defaultdict
from math import lcm
from ..facts import integer
from ..participation import local_order, conditional_domain_order
from .domains import occurrences
from .normalize import Pending
from .series import intersection


def order_key(facts, prepared, event, bindings):
    ref=prepared.event_placements[event.event_id]['node_ref'];path=[]
    while ref is not None:
        node=facts.m.nodes[ref];parent=node.parent_ref
        if ref in bindings:path.append(bindings[ref])
        if parent is not None:path.append(next(i for i,(_,r) in enumerate(facts.m.nodes[parent].children) if r==ref))
        ref=parent
    node=facts.m.nodes[prepared.event_placements[event.event_id]['node_ref']]
    return tuple(reversed(path))+(-1,node.operation_refs.index(event.operation_ref))


def section_ref(prepared,eid):
    place=prepared.event_placements[eid]
    if place['loop_refs']:return place['loop_refs'][0]
    # A loop is a boundary for the local frontier. Its effects must not be
    # skipped by pretending prefix and suffix form one straight-line region.
    prior=sum(bool(loop['event_refs']) and max(prepared.event_placements[r]['source_ordinal']
        for r in loop['event_refs'])<place['source_ordinal'] for loop in prepared.loops.values())
    return prepared.source_node_ref+'/boundary-section:'+str(prior)


def prepare_views(facts, prepared, *, include_all=False):
    views={};events={};requirements=[]
    for eid,event in prepared.events.items():
        if not include_all and not event.accesses:continue
        try:rows=occurrences(facts,prepared,event,data=True)
        except Pending as exc:
            requirements.append(dict(code=str(exc).replace('ws_queue_','ws_data_'),owner=eid,consumer='ws_memory_domain'))
            continue
        chain=prepared.event_placements[eid]['loop_refs'];loop=chain[0] if chain else None
        for i,row in enumerate(rows):
            ref=eid+'/memory-domain:'+str(i)
            bindings={prepared.loops[r]['axis']['axis_id']:v for r,v in row['inner_bindings']}
            accesses=tuple(replace(a,access_id=a.access_id+'/domain:'+str(i),event_ref=ref,
                offsets=tuple(facts.substitute(x,bindings) for x in a.offsets),
                extents=tuple(facts.substitute(x,bindings) for x in a.extents)) for a in event.accesses)
            e=replace(event,event_id=ref,bindings={**event.bindings,**bindings},accesses=accesses)
            events[ref]=e
            views[ref]=dict(source_event_ref=eid,loop_ref=loop,coordinates={k:row[k] for k in ('first','step','count')},
                section_ref=section_ref(prepared,eid),
                bindings=bindings,inner_bindings=row['inner_bindings'],assumptions=row['assumptions'],
                order=order_key(facts,prepared,event,dict(row['inner_bindings'])))
    return views,events,requirements


def ordered(facts, a, b, events):
    left,right=events[a.event_ref],events[b.event_ref]
    overlap=facts.actor_overlap(left,right)
    if overlap is True:return ()
    if a.scope.startswith('local') and b.scope.startswith('local'):
        result=local_order(facts,left,right)
    else:result=conditional_domain_order(left,right)
    return result.assumptions if result.disposition=='emit' else None


def paired_domains(left,right,distance=0):
    shifted=dict(right['coordinates'],first=right['coordinates']['first']-distance)
    if hit:=intersection(left['coordinates'],shifted):
        return hit,dict(hit,first=hit['first']+distance)
    return None


def edge(a,b,kind,views,source,target,assumptions=(),proof='actor_order'):
    x,y=views[a.event_ref],views[b.event_ref]
    def coordinate(view,domain):
        return dict(domain,kind='iteration' if view['loop_ref'] else 'once',step=domain['step'] if view['loop_ref'] else 0)
    return dict(source=x['source_event_ref'],target=y['source_event_ref'],source_event='done',target_event='start',
        source_access_ref=a.access_id,target_access_ref=b.access_id,
        source_domain_ref=a.event_ref,target_domain_ref=b.event_ref,
        source_loop_ref=x['loop_ref'],target_loop_ref=y['loop_ref'],
        source_coordinates=coordinate(x,source),target_coordinates=coordinate(y,target),reason=kind,
        distance=target['first']-source['first'] if x['loop_ref'] and x['loop_ref']==y['loop_ref'] else None,
        assumptions=tuple(sorted(set((*assumptions,*x['assumptions'],*y['assumptions'])))),proof=proof)


def analyze_local(facts, prepared, views, events):
    groups=defaultdict(list)
    for ref,view in views.items():groups[(view['loop_ref'],view['section_ref'])].append(ref)
    relations=[];requirements=[];boundaries=[];geometry=facts.regions
    for (loop,section),refs in groups.items():
        refs.sort(key=lambda ref:views[ref]['order'])
        axis=prepared.loops[loop]['axis'] if loop else None
        extent=integer(axis['extent'].value) if axis else 1
        writes,reads,incoming,first_writes=[],[],[],[]

        def relate(a,b,kind,distance=0,assumptions=()):
            if a.event_ref==b.event_ref and distance==0:return
            order=ordered(facts,a,b,events)
            if order is None:return
            pair=paired_domains(views[a.event_ref],views[b.event_ref],distance)
            if not pair:return
            status,_=facts.compare(a,b,events,axis=axis,distance=distance)
            if status=='disjoint':return
            relations.append(edge(a,b,kind,views,*pair,(*order,*assumptions,
                *(() if status=='overlap' else ('possible_address_overlap',)))))
            return True

        def remaining(access,covers):
            result=(access,);v=views[access.event_ref]
            for cover in covers:
                c=views[cover.event_ref]
                # A conditional write cannot erase another possible execution.
                if c['assumptions'] or v['coordinates']!=c['coordinates']:continue
                if not facts.actor_covers(events[cover.event_ref],events[access.event_ref]):continue
                if ordered(facts,cover,access,events)!=():continue
                result=tuple(p for part in result for p in geometry.subtract(part,cover,events))
            return result

        for ref in refs:
            accesses=events[ref].accesses
            rs=[a for a in accesses if a.mode=='read'];ws=[a for a in accesses if a.mode=='write']
            for a in rs:
                for b in writes:relate(b,a,'RAW')
                incoming.extend(remaining(a,writes))
            for a in ws:
                first_writes.extend(remaining(a,writes))
                for b in reads:relate(b,a,'WAR')
                for b in writes:relate(b,a,'WAW')
            reads=[part for a in reads for part in remaining(a,ws)]+rs
            writes=[part for a in writes for part in remaining(a,ws)]+ws
        # Closure only compares residual frontiers, never all pairs of rounds.
        if extent and extent>1:
            for kind,left,right in (('RAW',writes,incoming),('WAW',writes,first_writes),('WAR',reads,first_writes)):
                for a in left:
                    for b in right:
                        if ordered(facts,a,b,events) is None:continue
                        result=geometry.candidates(a,b,events,axis,extent)
                        if result.status=='empty':continue
                        assumptions=()
                        if result.status in ('exact','bounded'):
                            start,stop=result.family.first,result.family.last
                        else:
                            start,stop=1,extent-1;assumptions=('positive_distance_one','possible_address_overlap')
                        stride=lcm(views[a.event_ref]['coordinates']['step'],views[b.event_ref]['coordinates']['step'])
                        if stride>256:
                            requirements.append(dict(code='ws_memory_distance_domain_budget',owner=views[b.event_ref]['source_event_ref']))
                            continue
                        emitted=False
                        for distance in range(max(1,start),min(stop,extent-1,start+stride-1)+1):
                            if paired_domains(views[a.event_ref],views[b.event_ref],distance):
                                if distance!=1 and assumptions:assumptions=('nearest_positive_occurrence','possible_address_overlap')
                                if relate(a,b,kind,distance,assumptions):emitted=True;break
                        if not emitted and result.status not in ('exact',):
                            requirements.append(dict(code='ws_memory_distance_family_unclosed',
                                owner=views[b.event_ref]['source_event_ref'],source_access=a.access_id,
                                target_access=b.access_id,relation=kind))
        boundaries.append(dict(loop_ref=loop,section_ref=section,incoming_reads=tuple(a.access_id for a in incoming),
            first_writes=tuple(a.access_id for a in first_writes),outgoing_writes=tuple(a.access_id for a in writes),
            outstanding_reads=tuple(a.access_id for a in reads),
            regions=dict(incoming_reads=tuple(incoming),first_writes=tuple(first_writes),
                         outgoing_writes=tuple(writes),outstanding_reads=tuple(reads))))
    return dict(relations=relations,requirements=requirements,boundaries=tuple(boundaries))


def analyze(facts,prepared):
    views,events,requirements=prepare_views(facts,prepared)
    local=analyze_local(facts,prepared,views,events)
    from .handoffs import analyze as analyze_handoffs
    handoffs=analyze_handoffs(facts,prepared,views,events)
    return dict(views=views,accesses={a.access_id:a for e in events.values() for a in e.accesses},
        local_relations=tuple(local['relations']),handoff_relations=tuple(handoffs['relations']),
        handoff_proofs=tuple(handoffs['proofs']),boundaries=local['boundaries'],
        requirements=requirements+local['requirements']+handoffs['requirements'],main_loop_expansion=False,
        status='partial',remaining_checks=('cross_actor_hazard_coverage','cross_section_frontiers',
                                          'value_and_issue_constraints','unified_region_projection'))
