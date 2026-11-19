"""Ordinary and WS proxy fences share phase and issuer semantics."""
from types import SimpleNamespace
import pytest
from conftest import needs_tilelang
from tilesight_for_tilelang.frontend.dependency.proxy_fence import phase


@pytest.mark.parametrize('scope,covered,completion,before,expected', [
    ('shared', True, 'synchronous', True, 'done'),
    ('shared.dyn', True, 'asynchronous', True, 'start'),
    ('shared', True, 'asynchronous', False, 'done'),
    ('shared', False, 'synchronous', True, None),
    ('shared.barrier', True, 'synchronous', True, None),
    ('global', True, 'synchronous', True, None),
])
def test_common_proxy_policy(scope, covered, completion, before, expected):
    facts=SimpleNamespace(actor_covers=lambda a,b:covered)
    peer=SimpleNamespace(completion=completion,accesses=(SimpleNamespace(scope=scope),))
    assert phase(facts,object(),peer,before=before)==expected
    assert peer.completion==completion


@needs_tilelang
def test_ordinary_proxy_fence_before_named_sync_is_not_an_async_gap():
    from test_frontend_s3 import api
    from test_frontend_s5 import bind
    from test_frontend_call_effects import intrin
    from tilesight_for_tilelang.frontend.dependency import analyze_dependencies
    tvm,t=api();tx=t.Var('tx','int32')
    iv=t.IterVar(tvm.ir.Range(0,128),tx,t.IterVar.ThreadIndex,'threadIdx.x')
    shared=t.decl_buffer((128,),'float32',name='shared',scope='shared')
    out=t.decl_buffer((128,),'float32',name='out')
    body=t.SeqStmt([t.BufferStore(shared,1.0,[tx]),
        t.Evaluate(intrin(t,'handle','tl.fence_proxy_async')),
        t.Evaluate(intrin(t,'int32','tirx.tvm_storage_sync',t.StringImm('shared'),8,128)),
        t.BufferStore(out,shared[tx],[tx])])
    result=analyze_dependencies(bind(t.AttrStmt(iv,'thread_extent',128,body),(out,)))
    regions=list(result.dependency_plan.regions.values())
    assert regions and not [r for region in regions for r in region.requirements]
    proxy=[r for region in regions for r in region.boundary.get('proxy_fences',())]
    assert len(proxy)==1 and not proxy[0]['async_completion'] and not proxy[0]['rendezvous']
    rows=[e for region in regions for e in region.constraints if 'proxy_fence_order' in e.reasons]
    assert any(e.target==proxy[0]['event_ref'] for e in rows)
    assert any(e.source==proxy[0]['event_ref'] for e in rows)
