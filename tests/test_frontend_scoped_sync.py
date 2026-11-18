from types import SimpleNamespace as NS
from tilesight_for_tilelang.frontend.contracts import Fact
from tilesight_for_tilelang.frontend.dependency.contracts import Region, Event, Edges
from tilesight_for_tilelang.frontend.dependency.scoped_sync import ScopedSynchronization
from conftest import needs_tilelang
import pytest


def test_cluster_arrive_is_not_a_release_and_wait_requires_a_pair():
    region = Region('r','segment','n','test')
    for name in ('before','arrive','between','wait','after'):
        region.events[name] = Event(name,name,name,'ctx',Fact.known({'full_cta_when_active':True}),(),{},(),completion='synchronous')
    edges, gaps = Edges(), []
    facts = NS(executes_when_participating=lambda e:True)
    sync = ScopedSynchronization(facts,region,edges,lambda r,c,e:gaps.append(c))
    op = lambda name:NS(semantics={'opcode':'tl.cluster_'+name})
    assert sync.visit(region.events['wait'],op('wait'),[])[1] == 'cluster_wait_without_arrive'
    assert sync.visit(region.events['arrive'],op('arrive'),['before'])[0] == 'arrive'
    assert not any(e.target=='between' for e in edges.snapshot())
    assert sync.visit(region.events['wait'],op('wait'),['before','arrive','between'])[0] is True
    assert any(e.source=='arrive' and e.target=='wait' for e in edges.snapshot())
    sync.close()
    assert not gaps
    assert region.events['wait'].completion_contract['scope']=='cluster'


@needs_tilelang
@pytest.mark.parametrize('scope',['grid','cluster'])
def test_scoped_sync_emits_local_completion_edges_and_reported_projection(scope):
    from test_frontend_s3 import api
    from test_frontend_s6 import analyze
    tvm,t=api()
    tx=t.Var('tx','int32')
    out=t.decl_buffer((64,),'int32',name='out')
    iv=t.IterVar(tvm.ir.Range(0,32),tx,t.IterVar.ThreadIndex,'threadIdx.x')
    names=['tl.sync_grid'] if scope=='grid' else ['tl.cluster_arrive','tl.cluster_wait']
    calls=[t.Evaluate(t.call_intrin('handle' if scope=='grid' else 'void',tvm.ir.Op.get(n))) for n in names]
    body=t.SeqStmt([t.BufferStore(out,1,[tx]),*calls,t.BufferStore(out,2,[tx+32])])
    plan=analyze(t.AttrStmt(iv,'thread_extent',32,body),(out,))
    region=next(iter(plan.regions.values()))
    assert not region.requirements
    assert scope+'_sync_single_cta_projection' in region.assumptions
    assert 'remote_cta_wait_and_sync_cost_not_modeled' in region.assumptions
    assert any('scoped_barrier' in edge.reasons and edge.source_event=='done' for edge in region.constraints)
    assert any('barrier_release' in edge.reasons for edge in region.constraints)
