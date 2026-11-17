import random
import pytest
from conftest import needs_tilelang
from tilesight_for_tilelang.frontend.dependency.ws.cp_async import following


def test_following_frontiers_match_finite_reference():
    rng=random.Random(749)
    values=lambda d:[d['first']+i*d['step'] for i in range(d['count'])]
    for _ in range(400):
        a,b=[dict(first=rng.randrange(-4,12),step=rng.randrange(1,8),count=rng.randrange(1,20)) for _ in range(2)]
        for strict in (False,True):
            expected={(x,next(y for y in values(b) if y>=x+strict))
                      for x in values(a) if any(y>=x+strict for y in values(b))}
            got={(x,y) for aa,bb in following(a,b,strict) for x,y in zip(values(aa),values(bb))}
            assert got==expected


@needs_tilelang
@pytest.mark.parametrize('count',[8,8192])
def test_noinc_contributes_per_thread_and_waits_for_copy_without_blocking_issue(count):
    from test_frontend_s6_ws_protocol import ring
    p,r=ring(count=count,cp_async=True)
    assert not r['requirements'],r['requirements']
    assert all(c['status']=='closed' for c in r['channels'])
    assert {c['threshold'] for c in r['channels']}=={128}
    graph=p.graph_analysis
    assert not graph['requirements'],graph['requirements']
    releases={ref for ref,v in graph['domains'].items() if v.get('internal_kind')=='cp_async_arrival_completion'}
    assert releases
    copies=[r for r in graph['relations'] if 'cp_async_prior_copy_complete' in r['reasons']]
    assert copies and all(r['target_domain_ref'] in releases for r in copies)
    assert sum(r['source_coordinates']['count'] for r in copies)==count
    assert all(r['source_coordinates']['first']==r['target_coordinates']['first'] for r in copies)
    arrivals=[r for r in graph['relations'] if 'barrier_arrival' in r['reasons']
              and r['source_domain_ref'] in releases]
    assert arrivals
    assert not any(r['source_domain_ref'] in releases and 'issue_order' in r['reasons'] for r in graph['relations'])
    frontiers=[r for r in graph['relations'] if 'cp_async_completion_frontier' in r['reasons']]
    assert sum(r['source_coordinates']['count'] for r in frontiers)==count-1
    assert len(graph['domains'])<100 and not graph['main_loop_expansion']


@needs_tilelang
def test_finite_noinc_is_not_a_commit_and_excludes_later_copy():
    from test_frontend_s3 import api
    from test_frontend_s5 import bind
    from test_frontend_call_effects import intrin
    from tilesight_for_tilelang.frontend.dependency import analyze_dependencies
    tvm,t=api();tx=t.Var('tx','int32')
    iv=t.IterVar(tvm.ir.Range(0,128),tx,t.IterVar.ThreadIndex,'threadIdx.x')
    src=t.decl_buffer((128,),'float32',name='src')
    dst=t.decl_buffer((256,),'float32',name='dst',scope='shared')
    bar=t.decl_buffer((1,),'uint64',name='bar',scope='shared.barrier')
    ptr=lambda b,index,mask:intrin(t,'handle','tl.access_ptr',b[index],1,mask)
    copy=lambda index:t.Evaluate(intrin(t,'void','tl.ptx_cp_async',ptr(dst,index,2),ptr(src,tx,1),4))
    arrive=t.Evaluate(intrin(t,'handle','tl.ptx_cp_async_barrier_noinc',bar[0]))
    commit=t.Evaluate(intrin(t,'int32','tirx.ptx_commit_group'))
    scope=t.AttrStmt(tvm.runtime.convert([128]),'kWarpSpecializationScope',0,
        t.SeqStmt([copy(tx),arrive,copy(tx+128),commit]))
    m=bind(t.AttrStmt(iv,'thread_extent',128,scope),(src,))
    storage=next(v for v in m.storages.values() if v['name']=='bar')
    m.nodes[m.root_ref].attributes['barrier_initialization']=((storage['symbol_ref'],(128,)),)
    p=next(iter(analyze_dependencies(m).dependency_plan.preparations.values()))
    assert not p.protocol_analysis['requirements']
    assert not p.queue_analysis['requirements']
    g=p.graph_analysis;links=[r for r in g['deferred_arrivals'] if r['reason']=='cp_async_prior_copy_complete']
    assert len(links)==1
    source=g['domains'][links[0]['source_domain_ref']]['source_event_ref']
    submissions=[r['event_ref'] for r in p.protocol_inputs if r['mechanism']=='cp_async_group' and r['action']=='submit']
    assert source==submissions[0]
    strand=p.queue_analysis['strands'][0]
    assert strand['exit_state']['committed_group_count']==1
    assert set(strand['exit_state']['pending_groups'][0]['submission_refs'])==set(submissions)
