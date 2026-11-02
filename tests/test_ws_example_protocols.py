"""Finite reference audits of real examples; production keeps symbolic families."""
from collections import defaultdict,deque
from unittest.mock import patch
import pytest
from conftest import needs_tilelang

pytestmark=needs_tilelang


@pytest.mark.parametrize('name,flip_count,reuse_distances',[('gemm',6,{3}),('gqa',11,{1,2})])
def test_real_WS_event_graph_is_acyclic_and_preserves_reuse(name,flip_count,reuse_distances):
    from examples.run import request
    from tilesight_for_tilelang.staged import profile_staged_request
    from tilesight_for_tilelang.semantics.scheduling_plan import ws_dependency
    from tilesight_for_tilelang.semantics.scheduling_plan.ws_dependency.domains import occurrences
    captured=[];original=ws_dependency.analyze_ws_scope
    def capture(scope):
        result=original(scope);captured.append(result);return result
    with patch.object(ws_dependency,'analyze_ws_scope',capture):
        profile=profile_staged_request(request(name),table_only=True)
    assert profile.failure is None
    plan,=captured
    assert not plan.diagnostics,plan.diagnostics
    assert len(plan.flips)==flip_count
    rounds={r.loop_ref:r for r in plan.rounds}
    active={e.event_id:{o.coordinates.first+i*o.coordinates.step
        for o in occurrences(e,rounds) for i in range(o.coordinates.count)}
        for e in plan.events if e.disposition=='active'}
    event_by_id={e.event_id:e for e in plan.events}
    flips={f.event_id for f in plan.flips}
    graph=defaultdict(set)
    def edge(a,ae,b,be):
        graph[(a,ae)].add((b,be));graph[(b,be)]
    for identity,coords in active.items():
        for k in coords:edge((identity,k),'start',(identity,k),'done')
    def instance(identity,k):
        assert identity in flips or k in active[identity],(identity,k)
        return identity,k
    expanded=[]
    for r in plan.protocol_relations:
        a,b=r.source_coordinates,r.target_coordinates
        assert a.count==b.count
        for i in range(a.count):
            source=instance(r.source,a.first+a.step*i);target=instance(r.target,b.first+b.step*i)
            edge(source,r.source_event,target,r.target_event)
            expanded.append((source,target,r.reason,r.source_loop,r.target_loop))
    for wrapped in plan.relations:
        r=wrapped.edge
        for k in active[r.source]:
            if k+r.distance in active[r.target]:
                edge((r.source,k),r.source_event,(r.target,k+r.distance),r.target_event)
    for r in plan.boundaries:
        if active.get(r.source) and active.get(r.target):
            edge((r.source,max(active[r.source])),r.source_event,(r.target,min(active[r.target])),r.target_event)
    indegree={node:0 for node in graph}
    for targets in graph.values():
        for target in targets:indegree[target]+=1
    queue=deque(node for node,value in indegree.items() if value==0)
    visited=0
    while queue:
        current=queue.popleft();visited+=1
        for target in graph[current]:
            indegree[target]-=1
            if indegree[target]==0:queue.append(target)
    assert visited==len(graph),[(event_by_id[n[0][0]].operation.site.name if n[0][0] in event_by_id else 'flip',n[0][1],n[1])
                               for n,v in indegree.items() if v][:25]
    arrivals=defaultdict(list);waits=defaultdict(list)
    for source,target,reason,sl,tl in expanded:
        if reason=='arrival_contribution' and sl is not None:
            arrivals[target].append(source)
        if reason=='barrier_wait_completion' and tl is not None:
            waits[source].append(target)
    actual=set()
    for flip,sources in arrivals.items():
        for target in waits[flip]:
            target_domain=event_by_id[target[0]].participants.box.bounds[0]
            for source in sources:
                source_domain=event_by_id[source[0]].participants.box.bounds[0]
                if source_domain[0]<128 and target_domain[0]>=256 or name=='gemm' and source_domain[0]>=128 and target_domain[0]<128:
                    actual.add(target[1]-source[1])
    assert actual==reuse_distances
    # The adapter consumes published domains, never the parser used by this
    # independent finite reference above. Compare full endpoint identities.
    from tilesight_for_tilelang.semantics.ws_projection import build_finite_mapping
    with patch('tilesight_for_tilelang.semantics.scheduling_plan.ws_dependency.domains.occurrences',
               side_effect=AssertionError('adapter invoked P2 parser')):
        projected=build_finite_mapping(plan)
    assert projected.status=='complete',(projected.issues,[r for r in projected.relations if r.issues])
    ids={i.instance_id:(i.event_ref,i.coordinate) for i in projected.instances}
    expected_inventory={(identity,k) for identity,coords in active.items() for k in coords}
    for generation in plan.barrier_result.generations:
        if generation.plan_id in flips:
            s=generation.closed_generations
            expected_inventory.update((generation.plan_id,s.first+s.step*i) for i in range(s.count))
    assert set(ids.values())==expected_inventory
    expected_edges={(a,ae,b,be) for (a,ae),targets in graph.items() for b,be in targets
                    if not (a==b and ae=='start' and be=='done')}
    assert {(ids[e.source],e.source_event,ids[e.target],e.target_event)
            for e in projected.edges}==expected_edges
