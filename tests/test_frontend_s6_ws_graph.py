"""WS graph edges preserve phases, actor ownership and finite coordinates."""
import random
import pytest
from conftest import needs_tilelang
from tilesight_for_tilelang.frontend.dependency.ws.graph_series import subtract


def numbers(domain):return set(range(domain['first'],domain['first']+domain['step']*domain['count'],domain['step']))


def assert_acyclic(graph):
    """Small finite reference for tests only; production keeps compact spans."""
    from collections import defaultdict,deque
    degree={};edges=defaultdict(set)
    for ref,v in graph['domains'].items():
        for k in numbers(v['coordinates']):
            degree[ref,k,'start']=0;degree[ref,k,'done']=0
    def add(a,b):
        assert a in degree and b in degree
        if b not in edges[a]:edges[a].add(b);degree[b]+=1
    for ref,k,phase in degree:
        if phase=='start':add((ref,k,'start'),(ref,k,'done'))
    for row in graph['relations']:
        a,b=row['source_coordinates'],row['target_coordinates']
        assert a['count']==b['count']
        for i in range(a['count']):
            add((row['source_domain_ref'],a['first']+i*a['step'],row['source_event']),
                (row['target_domain_ref'],b['first']+i*b['step'],row['target_event']))
    queue=deque(v for v,n in degree.items() if not n);seen=0
    while queue:
        v=queue.popleft();seen+=1
        for w in edges[v]:
            degree[w]-=1
            if not degree[w]:queue.append(w)
    assert seen==len(degree)


def test_domain_subtraction_matches_finite_reference():
    rng=random.Random(701)
    for _ in range(300):
        a=dict(first=rng.randrange(-5,6),step=rng.randrange(1,9),count=rng.randrange(1,30))
        b=dict(first=rng.randrange(-5,6),step=rng.randrange(1,9),count=rng.randrange(1,30))
        parts=subtract(a,b)
        assert set().union(*(numbers(p) for p in parts))==numbers(a)-numbers(b)
        assert sum(len(numbers(p)) for p in parts)==len(numbers(a)-numbers(b))


@needs_tilelang
@pytest.mark.parametrize('count',[8,8192])
def test_ring_graph_preserves_barrier_data_and_iteration_issue_edges(count):
    from test_frontend_s6_ws_memory import ring
    m,p,_=ring(count);g=p.graph_analysis
    assert not g['requirements']
    reasons={reason for r in g['relations'] for reason in r['reasons']}
    assert {'issue_order','wait_release','iteration_issue_order','barrier_arrival','RAW','WAR','WAW'}<=reasons
    for r in g['relations']:
        if 'issue_order' in r['reasons'] or 'iteration_issue_order' in r['reasons']:
            assert r['source_loop_ref']==r['target_loop_ref']
        if 'wait_release' in r['reasons']:assert r['source_event']=='done'
    assert g['boundary']['entry_domains'] and g['boundary']['exit_obligations']
    assert len(g['domains'])<100 and len(g['relations'])<300
    if count==8:assert_acyclic(g)


@needs_tilelang
def test_prefix_and_suffix_link_through_loop_without_evaluating_exit_value():
    from test_frontend_s3 import api
    from test_frontend_s5 import bind
    from tilesight_for_tilelang.frontend.dependency import analyze_dependencies
    from tilesight_for_tilelang.frontend.contracts import payload
    from tilesight_for_tilelang.frontend.pipeline import validate
    tvm,t=api();tx=t.Var('tx','int32');k=t.Var('k','int32')
    iv=t.IterVar(tvm.ir.Range(0,128),tx,t.IterVar.ThreadIndex,'threadIdx.x')
    state=t.decl_buffer((1,),'int32',name='state',scope='local')
    out=t.decl_buffer((1,),'int32',name='out')
    body=t.SeqStmt([t.BufferStore(state,3,[0]),
        t.For(k,0,8,t.ForKind.SERIAL,t.BufferStore(state,state[0]+1,[0])),t.BufferStore(out,state[0],[0])])
    scope=t.AttrStmt(tvm.runtime.convert([128]),'kWarpSpecializationScope',0,body)
    m=bind(t.AttrStmt(iv,'thread_extent',128,scope),(out,));before=payload(m)
    result=analyze_dependencies(m);assert payload(m)==before and not validate(result)
    g=next(iter(result.dependency_plan.preparations.values())).graph_analysis
    assert not g['requirements']
    rows=[r for r in g['relations'] if 'section_RAW' in r['reasons']]
    assert any(r['source_loop_ref'] is None and r['target_loop_ref'] is not None for r in rows)
    assert any(r['source_loop_ref'] is not None and r['target_loop_ref'] is None
               and r['source_coordinates']['count']==8 and r['target_coordinates']['step']==0 for r in rows)
    assert all('cross_section_access_hull' in r['assumptions'] for r in rows)
    assert_acyclic(g)


@needs_tilelang
def test_common_predicates_do_not_join_independent_role_launches():
    from test_frontend_s3 import api
    from test_frontend_s5 import bind
    from tilesight_for_tilelang.frontend.dependency import analyze_dependencies
    tvm,t=api();tx=t.Var('tx','int32');a=t.Var('a','int32');b=t.Var('b','int32')
    iv=t.IterVar(tvm.ir.Range(0,64),tx,t.IterVar.ThreadIndex,'threadIdx.x')
    x=t.decl_buffer((1,),'int32',name='x',scope='local')
    body=t.SeqStmt([t.BufferStore(x,0,[0]),
        t.IfThenElse(tx<32,t.For(a,0,4,t.ForKind.SERIAL,t.BufferStore(x,x[0]+1,[0])),None),
        t.IfThenElse(tx>=32,t.For(b,0,4,t.ForKind.SERIAL,t.BufferStore(x,x[0]+2,[0])),None)])
    scope=t.AttrStmt(tvm.runtime.convert([32,32]),'kWarpSpecializationScope',0,body)
    m=analyze_dependencies(bind(t.AttrStmt(iv,'thread_extent',64,scope),()))
    p=next(iter(m.dependency_plan.preparations.values()));g=p.graph_analysis
    assert not g['requirements']
    assert any('/actor-domain:' in ref for ref in g['domains'])
    # Every instruction here is thread-local. No source/value/issue/memory
    # edge may turn the common predicate or initialization into a join.
    for r in g['relations']:
        left=g['domains'][r['source_domain_ref']]['actor_cells']
        right=g['domains'][r['target_domain_ref']]['actor_cells']
        assert set(left)&set(right)
    assert_acyclic(g)


@needs_tilelang
def test_data_guard_arithmetic_uncertainty_is_not_protocol_admission(monkeypatch):
    from test_frontend_s6_ws_memory import ring
    from dataclasses import replace
    from tilesight_for_tilelang.frontend.contracts import Fact
    from tilesight_for_tilelang.frontend.dependency.facts import Facts
    from tilesight_for_tilelang.frontend.dependency.ws import domains
    from tilesight_for_tilelang.frontend.dependency.ws.normalize import Pending
    m,p,_=ring();facts=Facts(m)
    event=next(e for e in p.events.values() if p.event_placements[e.event_id]['loop_refs'])
    ref=next(iter(m.expressions))
    participants=dict(event.participants.value,activation_guards=((ref,True),),
        exact_membership_when_active=True,joint_guards=(),activation=Fact.known(True))
    event=replace(event,participants=Fact.known(participants))
    monkeypatch.setattr(facts.q,'resolve',lambda *args,**kwargs:Fact.known(facts.t.const(True,'bool')))
    def fail(*args):raise Pending('ws_protocol_integer_overflow_unresolved')
    monkeypatch.setattr(domains,'check_arithmetic',fail)
    rows=domains.occurrences(facts,p,event,data=True)
    assert sum(r['count'] for r in rows)==8
    assert all('data_activation_possible' in r['assumptions'] for r in rows)
    with pytest.raises(Pending,match='integer_overflow'):
        domains.occurrences(facts,p,event,data=False)


@needs_tilelang
def test_graph_contract_rejects_coordinates_outside_source_occurrences():
    from test_frontend_s6_ws_memory import ring
    from tilesight_for_tilelang.frontend.dependency.ws.contracts import validate_inputs
    m,p,_=ring();row=p.graph_analysis['relations'][0]
    row['source_coordinates']=dict(row['source_coordinates'],first=100000)
    assert 'ws_graph_coordinate_outside_domain' in validate_inputs(m,p)
