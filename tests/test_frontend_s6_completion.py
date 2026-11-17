"""Completion contracts preserve async obligations, actors and queue identity."""
import pytest
from conftest import needs_tilelang
from test_frontend_s6 import api, analyze
from test_frontend_s5 import bind
from test_frontend_call_effects import intrin

pytestmark = needs_tilelang


def setup(threads=128):
    tvm,t=api()
    tx=t.Var('tx','int32');iv=t.IterVar(tvm.ir.Range(0,threads),tx,t.IterVar.ThreadIndex,'threadIdx.x')
    a=t.decl_buffer((16,16),'float16',name='a',scope='shared')
    b=t.decl_buffer((16,16),'float16',name='b',scope='shared')
    c=t.decl_buffer((16,16),'float32',name='c',scope='local')
    addr=lambda x:intrin(t,'handle','tirx.address_of',x[0,0])
    def mma():
        return t.Evaluate(intrin(t,'handle','tl.tileop.wgmma_gemm',addr(a),addr(b),addr(c),
            False,False,16,16,16,0,False,16,16,0,0,1,-1,0,0,0))
    wait=lambda n:t.Evaluate(intrin(t,'handle','tl.wait_wgmma',n))
    wrap=lambda body:t.AttrStmt(iv,'thread_extent',threads,body)
    return t,mma,wait,wrap


def reqs(plan):
    return [q for r in plan.regions.values() for q in r.requirements]


def test_wgmma_tiles_commit_separate_groups_and_wait_keeps_newest():
    t,mma,wait,wrap=setup()
    plan=analyze(wrap(t.SeqStmt([mma(),mma(),wait(1)])))
    r=next(iter(plan.regions.values()))
    submissions=[a['event'] for a in r.boundary['async_protocol']['actions'] if a['kind']=='submit']
    edges=[e for e in r.constraints if 'async_wait_complete' in e.reasons]
    assert len(submissions)==2 and {e.source for e in edges}=={submissions[0]}
    assert submissions[1] in r.boundary['async_protocol']['pending_copies']
    assert all(e.source_event=='done' and e.distance==0 for e in edges)
    assert not any(q['code']=='completion_not_lowered' for q in reqs(plan))


def test_wgmma_retained_group_yields_distance_one_without_unrolling():
    t,mma,wait,wrap=setup();k=t.Var('k','int32')
    plan=analyze(wrap(t.For(k,0,16,t.ForKind.SERIAL,t.SeqStmt([mma(),wait(1)]))))
    r=next(iter(plan.regions.values()))
    assert len([a for a in r.boundary['async_protocol']['actions'] if a['kind']=='submit'])==1
    assert any('async_wait_complete' in e.reasons and e.distance==1 for e in r.constraints)
    assert r.boundary['async_protocol']['finite_tail_obligations']
    assert not reqs(plan)


@pytest.mark.parametrize('count,retained', [(4,0),(128,0),(128,1)])
def test_wgmma_wait_outside_loop_consumes_all_committed_groups(count,retained):
    t,mma,wait,wrap=setup();k=t.Var('k','int32')
    plan=analyze(wrap(t.SeqStmt([t.For(k,0,count,t.ForKind.SERIAL,mma()),wait(retained)])))
    edges=[e for e in plan.async_protocol['links'] if e['reason']=='async_wait_complete']
    assert edges and all(e['mechanism']=='wgmma_group' for e in edges)
    assert len(edges)==1
    assert list(edges[0]['source']['iterations'].values())==[dict(start=0,stop=count-retained,step=1)]
    assert len(plan.async_protocol['finite_tail_obligations'])==retained
    assert plan.async_protocol['loop_summaries'][0]['transfer_steps']==1
    assert not reqs(plan)


def test_cp_async_wait_never_completes_wgmma():
    t,mma,_,wrap=setup()
    cpwait=t.Evaluate(intrin(t,'int32','tirx.ptx_wait_group',0))
    plan=analyze(wrap(t.SeqStmt([mma(),cpwait])))
    assert not any('async_wait_complete' in e.reasons for r in plan.regions.values() for e in r.constraints)
    assert any(q.get('mechanism')=='wgmma_group' and q['code']=='async_group_crosses_region_boundary' for q in reqs(plan))


def test_partial_warpgroup_cannot_supply_collective_wait():
    t,mma,wait,wrap=setup(64)
    plan=analyze(wrap(t.SeqStmt([mma(),wait(0)])))
    assert any(q['code']=='wgmma_group_participants_unresolved' for q in reqs(plan))
    assert not any('async_wait_complete' in e.reasons for r in plan.regions.values() for e in r.constraints)


def test_tma_barrier_identity_is_exported_without_inventing_completion():
    tvm,t=api();src=t.decl_buffer((16,),'float16',name='src')
    dst=t.decl_buffer((16,),'float16',name='dst',scope='shared')
    bar=t.decl_buffer((2,),'uint64',name='bar',scope='shared.barrier')
    addr=lambda x:intrin(t,'handle','tirx.address_of',x[0])
    copy=t.Call('handle',tvm.ir.Op.get('tl.tileop.tma_copy'),[addr(src),addr(dst)],
                annotations={'barrier':bar[1],'emit_arrive':t.IntImm('int32',1)})
    plan=analyze(t.Evaluate(copy),(src,))
    r=next(iter(plan.regions.values()));row=r.boundary['tma_protocol_inputs'][0]
    contract=row['contract']
    assert contract['mechanism']=='mbarrier' and not contract['missing_fields']
    assert int(contract['resource']['offsets'][0])==1
    assert contract['resource']['storage_ref']
    assert contract['annotations']['emit_arrive']['value'].state=='known'
    assert any(q['code']=='tma_completion_generation_unresolved' for q in reqs(plan))
    assert not any(q['code']=='completion_not_lowered' for q in reqs(plan))
    assert r.events[row['event_ref']].completion=='asynchronous'


@pytest.mark.parametrize('name', ['tl.annotate_producer_reg_dealloc','tl.annotate_consumer_reg_alloc',
                                 'tileops::uniform_wgmma_bases'])
def test_fixed_compiler_markers_have_no_memory_effect_or_work(name):
    _,t=api()
    call=t.call_extern('void',name) if name.startswith('tileops::') else intrin(t,'handle',name,24)
    out=t.decl_buffer((1,),'int32',name='out')
    body=t.SeqStmt([t.Evaluate(call),t.BufferStore(out,1,[0])])
    m=bind(body,(out,))
    op=next(o for o in m.operations.values() if o.active and o.semantics['kind']=='control')
    assert op.semantics['kind']=='control' and op.semantics['completion']=='immediate'
    assert not op.semantics['effects'] and op.work['disposition']=='dependency_only'
    assert not reqs(analyze(body,(out,)))
