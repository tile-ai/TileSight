"""Entry/steady/drain generation sequences share a single actor strand."""
import pytest
from conftest import needs_tilelang
from test_frontend_s3 import api
from test_frontend_s5 import bind
from test_frontend_call_effects import intrin
from tilesight_for_tilelang.frontend.dependency import analyze_dependencies
from tilesight_for_tilelang.frontend.contracts import payload
from tilesight_for_tilelang.frontend.pipeline import validate

pytestmark=needs_tilelang


def prepare(body,bar,thresholds,params=(),*,select=True,return_plan=False):
    if select:m=bind(body,params)
    else:
        from test_frontend_s3 import analyze
        from tilesight_for_tilelang.frontend.work import bind_work
        # Isolate S6's consistency check: S4 prunes this control-only fixture
        # before it reaches the dependency consumer.
        m=bind_work(analyze(body,params))
        m.stages['S5']=dict(status='completed')
    storage=next(v for v in m.storages.values() if v['name']==str(bar.name))
    m.nodes[m.root_ref].attributes['barrier_initialization']=((storage['symbol_ref'],tuple(thresholds)),)
    before=payload(m);result=analyze_dependencies(m)
    assert payload(m)==before and not validate(result)
    p=next(iter(result.dependency_plan.preparations.values()))
    return (p,p.protocol_analysis,result.dependency_plan) if return_plan else (p,p.protocol_analysis)


@pytest.mark.parametrize('count',[8,9,8192])
def test_prefix_wait_and_arrive_then_steady_then_tail(count):
    tvm,t=api();tx=t.Var('tx','int32')
    iv=t.IterVar(tvm.ir.Range(0,256),tx,t.IterVar.ThreadIndex,'threadIdx.x')
    bar=t.decl_buffer((4,),'uint64',name='bar',scope='shared.barrier')
    k=t.Var('k','int32');j=t.Var('j','int32')
    arrive=lambda x:t.Evaluate(intrin(t,'handle','tirx.ptx_arrive_barrier',bar[x]))
    wait=lambda x,p:t.Evaluate(intrin(t,'handle','tl.mbarrier_wait_parity',bar[x],p))
    producer=t.For(k,0,count,t.ForKind.SERIAL,t.SeqStmt([wait(k%2+2,(k//2%2)^1),arrive(k%2)]))
    consumer=t.SeqStmt([wait(0,0),arrive(2),
        t.For(j,1,count-2,t.ForKind.SERIAL,t.SeqStmt([wait(j%2,j//2%2),arrive(j%2+2)])),
        wait((count-1)%2,((count-1)//2)%2),arrive((count-1)%2+2)])
    scope=t.AttrStmt(tvm.runtime.convert([128,128]),'kWarpSpecializationScope',0,t.IfThenElse(tx<128,producer,consumer))
    p,r=prepare(t.AttrStmt(iv,'thread_extent',256,scope),bar,[128]*4)
    assert not r['requirements'] and all(c['status']=='closed' for c in r['channels'])
    assert len(p.loops)==2
    assert any(e['target_location']=='boundary' and e['generations']['first']==0 for e in r['relations'])
    assert any(e['target_location']=='boundary' and e['generations']['first']==(count-1)//2 for e in r['relations'])
    assert any(e['source_location']=='boundary' and e['target_coordinates']['first']==2 for e in r['relations'])
    assert all(e['distance'] is None for e in r['relations'] if 'boundary' in (e['source_location'],e['target_location']))
    for c in r['channels']:
        assert c['exit_state']['next_generation']==(count+1-c['slot']%2)//2
        assert c['exit_state']['condition']=='after_all_arrivals_and_transactions_complete'
    # Finite endpoints occur once. Periodic event identity is never copied.
    assert all(e[s+'_coordinates']['count']==1 for e in r['relations'] for s in ('source','target')
               if e[s+'_location']=='boundary')


@pytest.mark.parametrize('inside_loop,phase',[(False,0),(True,0),(False,1)])
def test_external_tma_prefix_requires_same_invocation(inside_loop,phase):
    tvm,t=api();tx=t.Var('tx','int32')
    iv=t.IterVar(tvm.ir.Range(0,128),tx,t.IterVar.ThreadIndex,'threadIdx.x')
    src=t.decl_buffer((16,),'float16',name='src');dst=t.decl_buffer((16,),'float16',name='dst',scope='shared')
    bar=t.decl_buffer((1,),'uint64',name='bar',scope='shared.barrier')
    addr=lambda x:intrin(t,'handle','tirx.address_of',x[0])
    copy=t.Evaluate(t.Call('handle',tvm.ir.Op.get('tl.tileop.tma_copy'),[addr(src),addr(dst)],
        annotations={'barrier':bar[0],'emit_arrive':t.IntImm('int32',1)}))
    if inside_loop:copy=t.For(t.Var('k','int32'),0,2,t.ForKind.SERIAL,copy)
    scope=t.AttrStmt(tvm.runtime.convert([128]),'kWarpSpecializationScope',0,
        t.Evaluate(intrin(t,'handle','tl.mbarrier_wait_parity',bar[0],phase)))
    _,r,plan=prepare(t.AttrStmt(iv,'thread_extent',128,t.SeqStmt([copy,scope])),bar,[1],(src,),return_plan=True)
    unresolved=[q for region in plan.regions.values() for q in region.requirements
                if q['code']=='tma_completion_generation_unresolved']
    resolutions=[q for region in plan.regions.values() for q in region.boundary.get('tma_completion_resolutions',())]
    assert bool(unresolved)==(inside_loop or phase==1)
    assert bool(resolutions)==(not inside_loop and phase==0)
    if inside_loop:
        assert any(q['code']=='ws_external_protocol_placement_unresolved' for q in r['requirements'])
        assert not r['relations']
    elif phase==1:
        assert any(q['code']=='ws_wait_generation_uncovered' for q in r['requirements'])
        assert not r['initial_waits'] and not r['relations']
    else:
        assert not r['requirements']
        assert {e['reason'] for e in r['relations']}=={'barrier_arrival','tma_transaction_complete'}
        assert all(e['source_location']=='external' and e['target_location']=='boundary' for e in r['relations'])


def test_external_other_thread_arm_is_not_a_sequential_prefix():
    from tilesight_for_tilelang.frontend.dependency.facts import Facts
    from tilesight_for_tilelang.frontend.dependency.ws.boundaries import external_position
    tvm,t=api();tx=t.Var('tx','int32')
    iv=t.IterVar(tvm.ir.Range(0,256),tx,t.IterVar.ThreadIndex,'threadIdx.x')
    bar=t.decl_buffer((1,),'uint64',name='bar',scope='shared.barrier')
    arrive=t.Evaluate(intrin(t,'handle','tirx.ptx_arrive_barrier',bar[0]))
    scope=t.AttrStmt(tvm.runtime.convert([128]),'kWarpSpecializationScope',0,
        t.Evaluate(intrin(t,'handle','tl.mbarrier_wait_parity',bar[0],0)))
    m=bind(t.AttrStmt(iv,'thread_extent',256,t.IfThenElse(tx<128,arrive,scope)))
    a=next(o for o in m.operations.values() if o.semantics['opcode']=='tirx.ptx_arrive_barrier')
    w=next(o for o in m.operations.values() if o.semantics['opcode']=='tl.mbarrier_wait_parity')
    assert external_position(Facts(m),a.owner_node_ref,w.owner_node_ref) is None


def test_external_suffix_cannot_release_wait_before_scope_finishes():
    tvm,t=api();tx=t.Var('tx','int32')
    iv=t.IterVar(tvm.ir.Range(0,128),tx,t.IterVar.ThreadIndex,'threadIdx.x')
    bar=t.decl_buffer((1,),'uint64',name='bar',scope='shared.barrier')
    arrive=t.Evaluate(intrin(t,'handle','tirx.ptx_arrive_barrier',bar[0]))
    scope=t.AttrStmt(tvm.runtime.convert([128]),'kWarpSpecializationScope',0,
        t.Evaluate(intrin(t,'handle','tl.mbarrier_wait_parity',bar[0],0)))
    _,r=prepare(t.AttrStmt(iv,'thread_extent',128,t.SeqStmt([scope,arrive])),bar,[128],select=False)
    assert any(q['code']=='ws_external_sequence_dependency_conflict' for q in r['requirements']),r['requirements']
    assert not r['relations']
