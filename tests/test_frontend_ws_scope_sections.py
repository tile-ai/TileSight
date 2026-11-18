"""WS recognition and common composition preserve independent source loops."""
import pytest
from conftest import needs_tilelang
from test_frontend_s3 import api, analyze
from test_frontend_call_effects import intrin


@needs_tilelang
@pytest.mark.parametrize('submission', ['arrive', 'cp_async'])
def test_s1_object_coupling_does_not_require_local_slot_values(submission):
    tvm,t=api();tx=t.Var('tx','int32')
    iv=t.IterVar(tvm.ir.Range(0,256),tx,t.IterVar.ThreadIndex,'threadIdx.x')
    bar=t.decl_buffer((3,), 'uint64', name='bar',scope='shared.barrier')
    slot=t.decl_buffer((1,), 'int32',name='slot',scope='local')
    name='tirx.ptx_arrive_barrier' if submission=='arrive' else 'tl.ptx_cp_async_barrier_noinc'
    body=t.IfThenElse(tx<128,t.Evaluate(intrin(t,'handle',name,bar[slot[0]%3])),
                     t.Evaluate(intrin(t,'handle','tl.mbarrier_wait_parity',bar[slot[0]%3],0)))
    m=analyze(t.AttrStmt(iv,'thread_extent',256,body))
    scopes=[n for n in m.nodes.values() if 'ws' in n.attributes]
    assert len(scopes)==1
    assert scopes[0].attributes['ws']['precision']=='object_coupling_not_generation_proof'
    assert scopes[0].attributes['ws']['protocol_channels'][0][1] is None


def test_independent_suffix_loop_is_not_flattened_or_nested_in_ws_pipeline():
    from test_frontend_s6_ws_output import fixture
    from tilesight_for_tilelang.frontend.dependency.ws.output import export
    from tilesight_for_tilelang.frontend.dependency.contracts import Event,Region
    from tilesight_for_tilelang.frontend.contracts import Fact
    p=fixture();g=p.graph_analysis
    for i,name in enumerate(('before','loop','after')):
        g['domains'][name]=dict(source_event_ref=name,loop_ref='tail' if name=='loop' else None,
            coordinates=dict(first=0,step=1,count=128 if name=='loop' else 1),actor_cells=(1,),order=(9,i))
        g['events'][name]=Event(name,name,name,'ctx',Fact.known({}),(),{},('work:'+name,))
        p.projection_analysis['domains'][name]=(dict(part='suffix',coordinates=g['domains'][name]['coordinates']),)
    p.projection_analysis['independent_sections']=(dict(loop_ref='tail',domain_refs=('loop',),part='suffix'),)
    called=[]
    def compose(ref):
        called.append(ref)
        r=Region('tail-region','pipeline',ref,'explicit_pipelined',dict(extent=Fact.known(128)))
        r.events={'tail-event':g['events']['loop']}
        return {r.region_id:r},dict(kind='region',region_ref=r.region_id)
    regions,tree,pending=export(p,compose_loop=compose)
    assert not pending and called==['tail']
    assert [regions[x['region_ref']].kind for x in tree['items']]==['pipeline','segment','pipeline','segment']
    assert list(regions[tree['items'][1]['region_ref']].events.values())[0].operation_ref=='before'
    assert list(regions[tree['items'][3]['region_ref']].events.values())[0].operation_ref=='after'
    assert sum(e.operation_ref=='loop' for r in regions.values() for e in r.events.values())==1


@needs_tilelang
def test_ws_reduction_result_uses_first_branch_without_erasing_provenance():
    from test_frontend_ws_branch_policy import select
    _,t=api();k=t.Var('k','int32');i=t.Var('i','int32')
    x=t.decl_buffer((4,), 'float32',name='x',scope='local')
    sums=t.decl_buffer((1,), 'float32',name='sums',scope='local')
    copied=t.decl_buffer((1,), 'float32',name='copied',scope='local')
    out=t.decl_buffer((1,), 'float32',name='out')
    region=lambda b,n,mode:intrin(t,'handle','tl.tileop.region',b[0],mode,n)
    reduce=t.Evaluate(intrin(t,'handle','tl.tileop.reduce',region(x,4,1),region(sums,1,2),'sum',0,True))
    prefix=t.For(k,0,8,t.ForKind.SERIAL,t.SeqStmt([
        t.For(i,0,4,t.ForKind.PARALLEL,t.BufferStore(x,t.if_then_else(i<k,1.0,0.0),[i])),reduce]))
    copy=t.Evaluate(intrin(t,'handle','tl.tileop.copy',region(sums,1,1),region(copied,1,2)))
    m=select(t.SeqStmt([prefix,copy,t.IfThenElse(copied[0]>0,t.BufferStore(out,1.0/copied[0],[0]),t.BufferStore(out,0.0,[0]))]),(out,))
    selected=[n for n in m.nodes.values() if n.kind=='branch' and n.selected_edge=='then'
              and n.attributes.get('ws_branch_policy',{}).get('policy')=='modeled_first']
    assert len(selected)==1
    assert m.selections[selected[0].node_id]['selection_bindings']=={}
    assert selected[0].attributes['predicate_attribution']['value_axis_ids']
