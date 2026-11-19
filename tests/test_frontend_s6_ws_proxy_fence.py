"""Proxy visibility is neither an async wait nor a CTA rendezvous."""
import pytest
from conftest import needs_tilelang
from test_frontend_s3 import api
from test_frontend_s5 import bind
from test_frontend_call_effects import intrin
from test_frontend_s6_ws_graph import assert_acyclic
from tilesight_for_tilelang.frontend.dependency import analyze_dependencies
from tilesight_for_tilelang.frontend.pipeline import validate

pytestmark=needs_tilelang


def fixture():
    tvm,t=api();tx=t.Var('tx','int32')
    iv=t.IterVar(tvm.ir.Range(0,256),tx,t.IterVar.ThreadIndex,'threadIdx.x')
    shared=t.decl_buffer((256,),'float32',name='shared',scope='shared')
    out=t.decl_buffer((256,),'float32',name='out')
    fence=t.Evaluate(intrin(t,'handle','tl.fence_proxy_async'))
    a=t.SeqStmt([t.BufferStore(shared,1.0,[tx]),fence,t.BufferStore(out,shared[tx],[tx])])
    b=t.BufferStore(shared,2.0,[tx])
    scope=t.AttrStmt(tvm.runtime.convert([128,128]),'kWarpSpecializationScope',0,t.IfThenElse(tx<128,a,b))
    result=analyze_dependencies(bind(t.AttrStmt(iv,'thread_extent',256,scope),(out,)))
    assert not validate(result)
    p=next(iter(result.dependency_plan.preparations.values()))
    return result,p


def test_proxy_fence_orders_shared_accesses_only_for_its_issuers():
    m,p=fixture();g=p.graph_analysis
    assert not g['requirements']
    record=next(r for r in p.protocol_inputs if r['mechanism']=='async_proxy')
    assert record['action']=='fence' and not record['async_completion']
    assert g['proxy_fences'] and all(not r['rendezvous'] for r in g['proxy_fences'])
    fence=g['proxy_fences'][0]['domain_ref']
    edges=[r for r in g['relations'] if 'proxy_fence_order' in r['reasons']]
    assert any(r['target_domain_ref']==fence and r['source_event']=='done' for r in edges)
    assert any(r['source_domain_ref']==fence and r['source_event']=='done' for r in edges)
    for r in edges:
        for ref in (r['source_domain_ref'],r['target_domain_ref']):
            assert all(point[0]<128 for point in g['events'][ref].participants.value['exact_points'])
    assert_acyclic(g)


def test_proxy_fence_does_not_turn_an_async_issue_into_completion():
    from dataclasses import replace
    from tilesight_for_tilelang.frontend.dependency.facts import Facts
    from tilesight_for_tilelang.frontend.dependency.ws.execution import Graph
    from tilesight_for_tilelang.frontend.dependency.ws.sync_graph import proxy_fences
    m,p=fixture();original=p.graph_analysis
    g=Graph(p,dict(original['domains']))
    events=dict(original['events'])
    fence=original['proxy_fences'][0]['domain_ref']
    prior=next(r['source_domain_ref'] for r in original['relations']
               if 'proxy_fence_order' in r['reasons'] and r['target_domain_ref']==fence)
    events[prior]=replace(events[prior],completion='asynchronous')
    proxy_fences(Facts(m),p,g,events)
    rows=[r for r in g.rows.values() if r['source_domain_ref']==prior and r['target_domain_ref']==fence]
    assert rows and all(r['source_event']=='start' for r in rows)
    assert events[prior].completion=='asynchronous'
