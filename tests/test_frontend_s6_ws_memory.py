"""Source-grounded WS data dependencies, including ready/free slot reuse."""
import pytest
from conftest import needs_tilelang
from test_frontend_s3 import api
from test_frontend_s5 import bind
from test_frontend_call_effects import intrin
from tilesight_for_tilelang.frontend.contracts import payload
from tilesight_for_tilelang.frontend.dependency import analyze_dependencies
from tilesight_for_tilelang.frontend.pipeline import validate

pytestmark=needs_tilelang


def ring(count=8, opposite=False):
    tvm,t=api();tx=t.Var('tx','int32')
    iv=t.IterVar(tvm.ir.Range(0,256),tx,t.IterVar.ThreadIndex,'threadIdx.x')
    bar=t.decl_buffer((4,),'uint64',name='bar',scope='shared.barrier')
    buf=t.decl_buffer((2,),'int32',name='data',scope='shared')
    out=t.decl_buffer((1,),'int32',name='out',scope='local')
    k=t.Var('k','int32');j=t.Var('j','int32')
    arrive=lambda x:t.Evaluate(intrin(t,'handle','tirx.ptx_arrive_barrier',bar[x]))
    wait=lambda x,p:t.Evaluate(intrin(t,'handle','tl.mbarrier_wait_parity',bar[x],p))
    producer=t.For(k,0,count,t.ForKind.SERIAL,t.SeqStmt([
        wait(k%2+2,(k//2%2)^1),t.BufferStore(buf,k,[k%2]),arrive(k%2)]))
    consumer=t.For(j,0,count,t.ForKind.SERIAL,t.SeqStmt([
        wait(j%2,j//2%2),t.BufferStore(out,buf[(j%2)^1 if opposite else j%2],[0]),arrive(j%2+2)]))
    scope=t.AttrStmt(tvm.runtime.convert([128,128]),'kWarpSpecializationScope',0,t.IfThenElse(tx<128,producer,consumer))
    m=bind(t.AttrStmt(iv,'thread_extent',256,scope))
    storage=next(v for v in m.storages.values() if v['name']=='bar')
    m.nodes[m.root_ref].attributes['barrier_initialization']=((storage['symbol_ref'],(128,)*4),)
    before=payload(m);result=analyze_dependencies(m)
    assert payload(m)==before and not validate(result)
    p=next(iter(result.dependency_plan.preparations.values()))
    data=next(k for k,v in m.storages.items() if v['name']=='data')
    return m,p,data


def data_edges(p,storage,kind,collection):
    memory=p.memory_analysis
    return [r for r in memory[collection] if r['reason']==kind
        and memory['accesses'][r['source_access_ref']].storage_ref==storage
        and memory['accesses'][r['target_access_ref']].storage_ref==storage]


@pytest.mark.parametrize('count',[8,8192])
def test_ready_and_free_protocols_establish_different_data_directions(count):
    m,p,data=ring(count)
    assert not p.protocol_analysis['requirements'] and not p.memory_analysis['requirements']
    raw=data_edges(p,data,'RAW','handoff_relations')
    war=data_edges(p,data,'WAR','handoff_relations')
    assert sum(r['source_coordinates']['count'] for r in raw)==count
    assert sum(r['source_coordinates']['count'] for r in war)==count-2
    assert all(r['target_coordinates']['first']==r['source_coordinates']['first'] for r in raw)
    assert all(r['target_coordinates']['first']-r['source_coordinates']['first']==2 for r in war)
    assert all(r['proof']=='barrier_handoff' for r in raw+war)
    recurrence=data_edges(p,data,'WAW','local_relations')
    assert recurrence and all(r['distance']==2 for r in recurrence)
    assert len(p.memory_analysis['views'])<20


def test_handoff_does_not_override_proved_different_buffer_slots():
    _,p,data=ring(opposite=True)
    assert not data_edges(p,data,'RAW','handoff_relations')
    assert not data_edges(p,data,'WAR','handoff_relations')


def test_unknown_address_precision_does_not_block_actor_local_order():
    from dataclasses import replace
    from tilesight_for_tilelang.frontend.dependency.facts import Facts
    from tilesight_for_tilelang.frontend.dependency.ws.memory import analyze
    m,p,data=ring()
    for event in p.events.values():
        event.accesses=tuple(replace(a,exact=False,offsets=(),extents=()) if a.storage_ref==data else a for a in event.accesses)
    result=analyze(Facts(m),p)
    assert any(r['reason']=='WAW' and 'possible_address_overlap' in r['assumptions'] for r in result['local_relations'])
    assert not result['requirements']


def test_partial_coordinate_family_survives_ws_closure():
    from dataclasses import replace
    from tilesight_for_tilelang.frontend.dependency.facts import Facts
    from tilesight_for_tilelang.frontend.dependency.ws.memory import analyze
    m,p,data=ring()
    f=Facts(m);i=f.t.Var('retained_i','int32')
    for event in p.events.values():
        new=[]
        for a in event.accesses:
            if a.storage_ref==data:
                m.views[a.view_ref]=dict(m.views[a.view_ref],shape=(f.t.IntImm('int32',2),f.t.IntImm('int32',16)),strides=())
                a=replace(a,exact=False,offsets=(*a.offsets,i),extents=(*a.extents,f.t.IntImm('int32',1)))
            new.append(a)
        event.accesses=tuple(new)
    result=analyze(f,p)
    access=result['accesses']
    rows=[r for r in result['local_relations'] if r['distance'] and access[r['source_access_ref']].storage_ref==data]
    assert rows and {r['distance'] for r in rows}=={2}
    assert all('minimum_possible_distance' in r['assumptions'] for r in rows)
    assert not result['requirements']


def test_failed_occurrence_projection_keeps_source_inventory(monkeypatch):
    from tilesight_for_tilelang.frontend.dependency.facts import Facts
    from tilesight_for_tilelang.frontend.dependency.ws import memory
    from tilesight_for_tilelang.frontend.dependency.ws.normalize import Pending
    m,p,_=ring();original=memory.occurrences
    event=next(e for e in p.events.values() if e.accesses)
    def missing(facts,prepared,item,**kw):
        if item.event_id==event.event_id:raise Pending('ws_queue_loop_domain_unresolved')
        return original(facts,prepared,item,**kw)
    monkeypatch.setattr(memory,'occurrences',missing)
    views,events,requirements,pending=memory.prepare_views(Facts(m),p,include_all=True)
    assert len(pending)==1 and pending[0]['source_event_ref']==event.event_id
    assert pending[0]['operation_ref']==event.operation_ref and pending[0]['access_refs']
    assert views and events and requirements


def test_pending_internal_value_source_is_not_an_external_input():
    from types import SimpleNamespace
    from tilesight_for_tilelang.frontend.dependency.ws.execution import Graph, values
    view=dict(source_event_ref='target',coordinates=dict(first=0,step=1,count=4))
    graph=Graph(None,{'target-domain':view},(dict(source_event_ref='source'),))
    facts=SimpleNamespace(m=SimpleNamespace(operations={'target':object()}),value_sources=lambda op,guards:('source','outside'))
    values(facts,None,graph,{'target-domain':SimpleNamespace(operation_ref='target',guards=())})
    assert [r['source_operation_ref'] for r in graph.pending_value_relations]==['source']
    assert [r['source_operation_ref'] for r in graph.external_values]==['outside']


def test_ws_data_predicate_keeps_physical_actor_bound_without_counting_it():
    from tilesight_for_tilelang.frontend.dependency.facts import Facts
    tvm,t=api();tx=t.Var('tx','int32')
    iv=t.IterVar(tvm.ir.Range(0,256),tx,t.IterVar.ThreadIndex,'threadIdx.x')
    local=t.decl_buffer((1,),'int32',name='state',scope='local')
    out=t.decl_buffer((1,),'int32',name='out',scope='local')
    scope=t.AttrStmt(tvm.runtime.convert([128,128]),'kWarpSpecializationScope',0,
        t.IfThenElse(t.And(tx>=128,local[0]>0),t.BufferStore(out,local[0],[0]),None))
    m=bind(t.AttrStmt(iv,'thread_extent',256,scope))
    op=next(o for o in m.operations.values() if o.semantics['opcode']=='buffer_store')
    domain=op.participants.value
    assert domain['candidate_domain']['exact_points']==tuple((i,) for i in range(128,256))
    assert domain['count'].state=='unresolved' and not domain['exact_membership_when_active']
    assert domain['unresolved_guards']
    f=Facts(m);event=f.event(op.instance_id,{},'')
    assert not f.executes_when_participating(event)
    result=analyze_dependencies(m)
    p=next(iter(result.dependency_plan.preparations.values()))
    assert not any(r['code']=='ws_issue_participants_unresolved' for r in p.graph_analysis['requirements'])


def test_no_protocol_means_no_invented_cross_actor_direction():
    from tilesight_for_tilelang.frontend.dependency.facts import Facts
    from tilesight_for_tilelang.frontend.dependency.ws.memory import analyze
    m,p,_=ring();p.protocol_analysis['relations']=()
    result=analyze(Facts(m),p)
    assert not result['handoff_relations']
    assert result['status']=='partial' and 'cross_actor_hazard_coverage' in result['remaining_checks']


def test_tma_credit_and_transaction_keep_two_proofs_not_duplicate_data_edges():
    tvm,t=api();tx=t.Var('tx','int32')
    iv=t.IterVar(tvm.ir.Range(0,256),tx,t.IterVar.ThreadIndex,'threadIdx.x')
    bar=t.decl_buffer((1,),'uint64',name='bar',scope='shared.barrier')
    src=t.decl_buffer((16,),'float16',name='src')
    buf=t.decl_buffer((16,),'float16',name='data',scope='shared')
    out=t.decl_buffer((1,),'float16',name='out',scope='local')
    addr=lambda x:intrin(t,'handle','tirx.address_of',x[0])
    copy=t.Evaluate(t.Call('handle',tvm.ir.Op.get('tl.tileop.tma_copy'),[addr(src),addr(buf)],
        annotations={'barrier':bar[0],'emit_arrive':t.IntImm('int32',1)}))
    wait=t.Evaluate(intrin(t,'handle','tl.mbarrier_wait_parity',bar[0],0))
    scope=t.AttrStmt(tvm.runtime.convert([128,128]),'kWarpSpecializationScope',0,
        t.IfThenElse(tx<128,copy,t.SeqStmt([wait,t.BufferStore(out,buf[0],[0])])))
    m=bind(t.AttrStmt(iv,'thread_extent',256,scope),(src,))
    storage=next(v for v in m.storages.values() if v['name']=='bar')
    m.nodes[m.root_ref].attributes['barrier_initialization']=((storage['symbol_ref'],(1,)),)
    result=analyze_dependencies(m);assert not validate(result)
    p=next(iter(result.dependency_plan.preparations.values()))
    data=next(k for k,v in m.storages.items() if v['name']=='data')
    assert not p.protocol_analysis['requirements']
    assert len(data_edges(p,data,'RAW','handoff_relations'))==1
    assert len(p.memory_analysis['handoff_proofs'])==2


def test_nonfunctional_boundary_join_is_explicitly_pending():
    from tilesight_for_tilelang.frontend.dependency.ws.handoffs import compose
    from tilesight_for_tilelang.frontend.dependency.ws.normalize import Pending
    left=dict(source_coordinates=dict(first=0,step=1,count=3),target_coordinates=dict(first=0,step=0,count=3))
    right=dict(source_coordinates=dict(first=0,step=0,count=4),target_coordinates=dict(first=0,step=1,count=4))
    with pytest.raises(Pending,match='ws_handoff_cartesian_domain_pending'):compose(left,right)


def test_boundary_frontier_does_not_skip_intervening_loop_writes():
    tvm,t=api();tx=t.Var('tx','int32');k=t.Var('k','int32')
    iv=t.IterVar(tvm.ir.Range(0,128),tx,t.IterVar.ThreadIndex,'threadIdx.x')
    local=t.decl_buffer((1,),'int32',name='local',scope='local')
    out=t.decl_buffer((1,),'int32',name='out')
    body=t.SeqStmt([t.BufferStore(local,7,[0]),t.For(k,0,4,t.ForKind.SERIAL,t.BufferStore(local,k,[0])),
                   t.BufferStore(out,local[0],[0])])
    scope=t.AttrStmt(tvm.runtime.convert([128]),'kWarpSpecializationScope',0,body)
    m=bind(t.AttrStmt(iv,'thread_extent',128,scope),(out,))
    p=next(iter(analyze_dependencies(m).dependency_plan.preparations.values()))
    memory=p.memory_analysis
    prefix=next(r for r,v in memory['views'].items() if v['loop_ref'] is None
                and any(a.mode=='write' and a.scope=='local' for a in memory['accesses'].values() if a.event_ref==r))
    assert not any(r['source_domain_ref']==prefix and r['reason']=='RAW' for r in memory['local_relations'])
    assert len([b for b in memory['boundaries'] if b['loop_ref'] is None])==2
    assert 'cross_section_frontiers' in memory['remaining_checks']
