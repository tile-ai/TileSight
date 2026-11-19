"""Named-barrier arrival and release have separate graph identities."""
import pytest
from conftest import needs_tilelang
from test_frontend_s3 import api
from test_frontend_s5 import bind
from test_frontend_call_effects import intrin
from test_frontend_s6_ws_graph import assert_acyclic
from tilesight_for_tilelang.frontend.dependency import analyze_dependencies
from tilesight_for_tilelang.frontend.pipeline import validate

pytestmark=needs_tilelang


def fixture(count=8,threshold=256,two_sync=False):
    tvm,t=api();tx=t.Var('tx','int32');k=t.Var('k','int32');j=t.Var('j','int32')
    iv=t.IterVar(tvm.ir.Range(0,256),tx,t.IterVar.ThreadIndex,'threadIdx.x')
    out=t.decl_buffer((256,),'int32',name='out')
    sync=lambda n:t.Evaluate(intrin(t,'int32','tirx.tvm_storage_sync',t.StringImm('shared'),n,threshold))
    arrive=lambda n:t.Evaluate(intrin(t,'handle','tl.named_barrier_arrive',n,threshold))
    a=t.For(k,0,count,t.ForKind.SERIAL,t.SeqStmt([t.BufferStore(out,k,[tx]),
        sync(1) if two_sync else t.SeqStmt([sync(1),arrive(2)])]))
    b=t.For(j,0,count,t.ForKind.SERIAL,t.SeqStmt([t.BufferStore(out,j,[tx]),
        sync(1) if two_sync else t.SeqStmt([arrive(1),sync(2)])]))
    body=t.AttrStmt(tvm.runtime.convert([128,128]),'kWarpSpecializationScope',0,t.IfThenElse(tx<128,a,b))
    result=analyze_dependencies(bind(t.AttrStmt(iv,'thread_extent',256,body),(out,)))
    assert not validate(result)
    return next(iter(result.dependency_plan.preparations.values())).graph_analysis


@pytest.mark.parametrize('two_sync',[False,True])
@pytest.mark.parametrize('count',[8,8192])
def test_disjoint_contributors_close_generations_without_expansion(two_sync,count):
    graph=fixture(count,two_sync=two_sync)
    assert not graph['requirements']
    channels=graph['named_barriers']['channels']
    assert len(channels)==(1 if two_sync else 2)
    assert all(c['status']=='closed' and c['closed_generation_count']==count for c in channels)
    assert all(sum(s['credit'] for s in c['strands'])==256 for c in channels)
    assert any(d.get('internal_kind')=='named_barrier_arrival' for d in graph['domains'].values())
    assert len(graph['domains'])<30 and len(graph['relations'])<100
    if count==8:assert_acyclic(graph)


def test_wrong_threshold_retains_generation_requirement():
    graph=fixture(threshold=384)
    assert 'ws_named_credit_mismatch' in {r['code'] for r in graph['requirements']}
    assert not graph['named_barriers']['relations']
    assert not any('named_barrier_release' in r['reasons'] for r in graph['relations'])


@pytest.mark.parametrize('dtype,expected',[('float32',True),('float16',False)])
def test_register_operand_fence_does_not_complete_async_work(dtype,expected):
    tvm,t=api();tx=t.Var('tx','int32')
    iv=t.IterVar(tvm.ir.Range(0,128),tx,t.IterVar.ThreadIndex,'threadIdx.x')
    registers=t.decl_buffer((4,),'float32',name='registers',scope='local')
    out=t.decl_buffer((128,),'float32',name='out')
    fence=t.Evaluate(intrin(t,'handle','tl.warpgroup_fence_operand',t.StringImm(dtype),registers.data,0,4))
    body=t.SeqStmt([t.BufferStore(registers,1.0,[0]),fence,t.BufferStore(out,registers[0],[tx])])
    scope=t.AttrStmt(tvm.runtime.convert([128]),'kWarpSpecializationScope',0,body)
    result=analyze_dependencies(bind(t.AttrStmt(iv,'thread_extent',128,scope),(out,)))
    graph=next(iter(result.dependency_plan.preparations.values())).graph_analysis
    assert bool(graph['operand_fences']) is expected
    assert ('ws_operand_fence_binding_unresolved' in {r['code'] for r in graph['requirements']}) is not expected
    assert all(r['source_event']=='start' for r in graph['relations'] if 'operand_fence_order' in r['reasons'])
    assert all(not r['async_completion'] for r in graph['operand_fences'])
    assert_acyclic(graph)


def test_named_handoff_orders_read_and_next_round_buffer_reuse():
    from collections import defaultdict
    tvm,t=api();tx=t.Var('tx','int32');k=t.Var('k','int32');j=t.Var('j','int32')
    iv=t.IterVar(tvm.ir.Range(0,256),tx,t.IterVar.ThreadIndex,'threadIdx.x')
    buf=t.decl_buffer((1,),'int32',name='buf',scope='shared')
    out=t.decl_buffer((256,),'int32',name='out')
    sync=lambda n:t.Evaluate(intrin(t,'int32','tirx.tvm_storage_sync','shared',n,256))
    arrive=lambda n:t.Evaluate(intrin(t,'handle','tl.named_barrier_arrive',n,256))
    a=t.For(k,0,8,t.ForKind.SERIAL,t.SeqStmt([t.BufferStore(buf,k,[0]),arrive(1),sync(2)]))
    b=t.For(j,0,8,t.ForKind.SERIAL,t.SeqStmt([sync(1),t.BufferStore(out,buf[0],[tx]),arrive(2)]))
    body=t.AttrStmt(tvm.runtime.convert([128,128]),'kWarpSpecializationScope',0,t.IfThenElse(tx<128,a,b))
    m=analyze_dependencies(bind(t.AttrStmt(iv,'thread_extent',256,body),(out,)))
    p=next(iter(m.dependency_plan.preparations.values()));g=p.graph_analysis
    assert not g['requirements'] and not p.memory_analysis['requirements']
    assert_acyclic(g)
    memory=p.memory_analysis;storage=next(r for r,s in m.storages.items() if s['name']=='buf')
    pairs=[r for r in memory['handoff_relations'] if r['reason']=='RAW'
        and memory['accesses'][r['source_access_ref']].storage_ref==storage
        and memory['accesses'][r['target_access_ref']].storage_ref==storage]
    assert sum(r['source_coordinates']['count'] for r in pairs)==8
    edges=defaultdict(set)
    for ref,v in g['domains'].items():
        d=v['coordinates']
        for i in range(d['count']):
            x=d['first']+i*d['step'];edges[ref,x,'start'].add((ref,x,'done'))
    for r in g['relations']:
        a,b=r['source_coordinates'],r['target_coordinates']
        for i in range(a['count']):
            edges[r['source_domain_ref'],a['first']+i*a['step'],r['source_event']].add(
                (r['target_domain_ref'],b['first']+i*b['step'],'start'))
    def reaches(source,target):
        pending=[source];seen=set()
        while pending:
            v=pending.pop()
            if v==target:return True
            if v not in seen:seen.add(v);pending.extend(edges[v])
        return False
    pair=pairs[0];writer=pair['source_domain_ref'];reader=pair['target_domain_ref']
    for i in range(8):assert reaches((writer,i,'done'),(reader,i,'start'))
    # The reverse reuse edge crosses the loop tail/head. It is established
    # through sync release plus actor issue order, not a guessed alias edge.
    for i in range(7):assert reaches((reader,i,'done'),(writer,i+1,'start'))
    for r in g['relations']:
        if 'named_barrier_release' not in r['reasons']:continue
        if set(g['domains'][r['source_domain_ref']]['actor_cells']) & set(g['domains'][r['target_domain_ref']]['actor_cells']):continue
        a,b=r['source_coordinates'],r['target_coordinates']
        for i in range(a['count']):
            edges[r['source_domain_ref'],a['first']+i*a['step'],r['source_event']].discard(
                (r['target_domain_ref'],b['first']+i*b['step'],'start'))
    assert not reaches((reader,0,'done'),(writer,1,'start'))


@pytest.mark.parametrize('ordered', [False, True])
def test_named_finite_seed_requires_opposite_channel_order(ordered):
    tvm,t=api();tx=t.Var('tx','int32');k=t.Var('k','int32');j=t.Var('j','int32')
    iv=t.IterVar(tvm.ir.Range(0,256),tx,t.IterVar.ThreadIndex,'threadIdx.x')
    sync=lambda n:t.Evaluate(intrin(t,'int32','tirx.tvm_storage_sync','shared',n,256))
    arrive=lambda n:t.Evaluate(intrin(t,'handle','tl.named_barrier_arrive',n,256))
    out=t.decl_buffer((256,),'int32',name='out')
    a=t.SeqStmt([t.BufferStore(out,0,[tx]),arrive(1),t.For(k,0,8,t.ForKind.SERIAL,
        t.SeqStmt([sync(1),arrive(2)]) if ordered else sync(1))])
    b=t.For(j,0,8,t.ForKind.SERIAL,
        t.SeqStmt([sync(2),arrive(1)]) if ordered else arrive(1))
    body=t.AttrStmt(tvm.runtime.convert([128,128]),'kWarpSpecializationScope',0,t.IfThenElse(tx<128,a,b))
    result=analyze_dependencies(bind(t.AttrStmt(iv,'thread_extent',256,body),(out,)))
    p=next(p for p in result.dependency_plan.preparations.values() if p.protocol_inputs)
    channel=next((c for c in p.named_analysis['channels'] if c['identity']==1), None)
    assert channel is not None, (p.task_analysis, p.protocol_inputs, result.findings)
    if ordered:
        assert not p.named_analysis['requirements'],p.named_analysis['requirements']
        assert channel['initial_credit']['ordering_channels']==(2,)
        assert channel['closed_generation_count']==8
        assert channel['exit_arrivals'][0]['generations']['first']==8
        assert_acyclic(p.graph_analysis)
    else:
        assert 'initial_credit' not in channel
        assert any(r['code']=='ws_named_wait_generation_incomplete' for r in p.named_analysis['requirements'])
