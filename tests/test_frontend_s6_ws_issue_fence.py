"""A WGMMA fence orders register access without retiring queued groups."""
import pytest
from conftest import needs_tilelang

pytestmark=needs_tilelang


@pytest.mark.parametrize('looped',[False,True])
def test_issue_fence_keeps_queue_pending_and_orders_registers(looped):
    from test_frontend_s6_completion import setup
    from test_frontend_s3 import api
    from test_frontend_s5 import bind
    from test_frontend_call_effects import intrin
    from tilesight_for_tilelang.frontend.dependency import analyze_dependencies
    from tilesight_for_tilelang.frontend.pipeline import validate
    tvm,_=api();t,mma,_,wrap=setup()
    local=t.decl_buffer((1,),'float32',name='scratch',scope='local')
    fence=t.Evaluate(intrin(t,'handle','tl.warpgroup_arrive'))
    body=t.SeqStmt([t.BufferStore(local,1.0,[0]),mma(),fence,mma()])
    if looped:body=t.For(t.Var('k','int32'),0,8,t.ForKind.SERIAL,body)
    scope=t.AttrStmt(tvm.runtime.convert([128]),'kWarpSpecializationScope',0,body)
    out=analyze_dependencies(bind(wrap(scope)))
    assert not validate(out)
    p=next(iter(out.dependency_plan.preparations.values()));g=p.graph_analysis
    assert not any(r['code']=='ws_completion_not_lowered' for r in g['requirements'])
    assert len(g['issue_fences'])==1 and not g['issue_fences'][0]['async_completion']
    ref=g['issue_fences'][0]['domain_ref']
    edges=[r for r in g['relations'] if 'wgmma_issue_fence_order' in r['reasons']]
    assert any(r['target_domain_ref']==ref and r['source_event']=='done' for r in edges)
    assert any(r['source_domain_ref']==ref and r['source_event']=='start' for r in edges)
    for r in edges:
        if r['target_domain_ref']==ref:
            source=g['events'][r['source_domain_ref']]
            if source.completion not in ('synchronous','immediate'):
                assert r['source_event']=='start'
    strand=p.queue_analysis['strands'][0]
    assert strand['exit_state']['committed_group_count']==(16 if looped else 2)
    assert strand['exit_state']['retired_through']==-1
    assert not any(r['reason']=='async_wait_complete' for r in strand['relations'])
