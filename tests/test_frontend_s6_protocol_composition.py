"""Protocol ownership and occurrence coordinates survive region boundaries."""
import pytest
from conftest import needs_tilelang
from test_frontend_s6 import api, analyze
from test_frontend_call_effects import intrin

pytestmark = needs_tilelang


def setup():
    _,t=api()
    src=t.decl_buffer((8,), 'float32',name='src')
    dst=t.decl_buffer((8,), 'float32',name='dst',scope='shared')
    scratch=t.decl_buffer((1,), 'float32',name='scratch',scope='local')
    def copies(name,count=8):
        i=t.Var(name,'int32')
        ptr=lambda b,mask:intrin(t,'handle','tl.access_ptr',b[i],1,mask)
        return t.For(i,0,count,t.ForKind.UNROLLED,
                     t.Evaluate(intrin(t,'void','tl.ptx_cp_async',ptr(dst,2),ptr(src,1),4)))
    commit=lambda:t.Evaluate(intrin(t,'int32','tirx.ptx_commit_group'))
    wait=lambda n:t.Evaluate(intrin(t,'int32','tirx.ptx_wait_group',n))
    return t,src,dst,scratch,copies,commit,wait


def requirements(plan):
    return [q for r in plan.regions.values() for q in r.requirements]


def links(plan,reason):
    return [e for e in plan.async_protocol['links'] if e['reason']==reason]


def test_copy_loop_commit_outside_and_later_wait_form_one_group():
    t,src,dst,scratch,copies,commit,wait=setup()
    plan=analyze(t.SeqStmt([copies('i'),t.BufferStore(scratch,1.0,[0]),commit(),wait(0)]),(src,))
    assert not requirements(plan)
    commits=links(plan,'async_commit');completed=links(plan,'async_wait_complete')
    assert len(commits)==len(completed)==1
    assert list(commits[0]['source']['iterations'].values())==[dict(start=0,stop=8,step=1)]
    assert commits[0]['target']['iterations']=={}
    assert commits[0]['source_event']=='start' and completed[0]['source_event']=='done'
    assert commits[0]['source']['region']!=commits[0]['target']['region']
    assert len(plan.async_protocol['resolutions'])==1
    r=plan.regions[commits[0]['source']['region']]
    assert r.boundary['completion_policy']=='async_protocol_obligations_exported'


def test_nonadjacent_commit_and_wait_keep_empty_groups_in_fifo():
    t,src,dst,scratch,copies,commit,wait=setup()
    # The second group is empty. Retaining one group must still complete all
    # eight copies in the first group, not treat the copies as eight groups.
    plan=analyze(t.SeqStmt([copies('i'),commit(),t.For(t.Var('j','int32'),0,2,t.ForKind.SERIAL,
        t.BufferStore(scratch,1.0,[0])),commit(),wait(1)]),(src,))
    assert not requirements(plan)
    assert len(links(plan,'async_wait_complete'))==1
    assert not plan.async_protocol['finite_tail_obligations']


@pytest.mark.parametrize('count',[4,10000])
def test_double_buffer_queue_has_entry_steady_and_finite_tail_without_event_expansion(count):
    t,src,dst,scratch,copies,commit,wait=setup()
    k=t.Var('k','int32')
    body=t.SeqStmt([copies('j'),commit(),wait(1),t.BufferStore(scratch,dst[0],[0])])
    plan=analyze(t.SeqStmt([copies('i'),commit(),t.For(k,0,count,t.ForKind.SERIAL,body)]),(src,))
    assert not requirements(plan)
    complete=links(plan,'async_wait_complete')
    first=next(e for e in complete if not any(isinstance(v,int) for v in e['source']['iterations'].values()))
    assert 0 in first['target']['iterations'].values()
    general=next(e for e in complete if e['parameters'])
    axis=next(iter(general['parameters']))
    assert general['source']['iterations'][axis]==dict(parameter=axis,offset=-1)
    assert general['target']['iterations'][axis]==dict(parameter=axis,offset=0)
    assert general['parameters'][axis]['stop']==count
    assert plan.async_protocol['loop_summaries'][0]['transfer_steps']==2
    assert len(plan.async_protocol['finite_tail_obligations'])==1
    tail=plan.async_protocol['finite_tail_obligations'][0]
    assert tail['source']['iterations'][axis]==count-1
    assert sum(e.completion=='asynchronous' for r in plan.regions.values() for e in r.events.values())==2
    assert links(plan,'async_wait_release')


def test_no_future_commit_stays_unresolved():
    t,src,dst,scratch,copies,commit,wait=setup()
    plan=analyze(t.SeqStmt([copies('i'),wait(0)]),(src,))
    codes={q['code'] for q in requirements(plan)}
    assert 'async_uncommitted_at_region_exit' in codes
    assert 'async_queue_entry_unresolved' in codes
    assert not links(plan,'async_wait_complete')


def test_other_thread_group_cannot_commit_previous_threads_copies():
    tvm,_=api();t,src,dst,scratch,copies,commit,wait=setup()
    tx=t.Var('tx','int32');iv=t.IterVar(tvm.ir.Range(0,64),tx,t.IterVar.ThreadIndex,'threadIdx.x')
    body=t.SeqStmt([t.IfThenElse(tx<32,copies('i'),None),
        t.IfThenElse(tx>=32,t.SeqStmt([commit(),wait(0)]),None)])
    plan=analyze(t.AttrStmt(iv,'thread_extent',64,body),(src,))
    assert any(q['code']=='async_uncommitted_at_region_exit' for q in requirements(plan))
    assert not links(plan,'async_commit')


def test_uncommitted_final_occurrence_cannot_be_hidden_by_earlier_matching():
    t,src,dst,scratch,copies,commit,wait=setup()
    k=t.Var('k','int32')
    body=t.SeqStmt([commit(),wait(0),copies('i')])
    plan=analyze(t.For(k,0,4,t.ForKind.SERIAL,body),(src,))
    assert links(plan,'async_commit')
    assert any(q['code']=='async_uncommitted_at_region_exit' for q in requirements(plan))
