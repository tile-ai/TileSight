"""Queue rank proofs checked against an independent finite execution ledger."""
import random
import pytest
from conftest import needs_tilelang
from tilesight_for_tilelang.frontend.dependency.ws.queues import solve_strand


def template(kinds, count=1, loop=None, lower=0, prefix='a'):
    actions=[]
    for i,(kind,depth) in enumerate(kinds):
        actions.append(dict(event_ref=f'{prefix}{i}',kind=kind,
            implicit_commit=kind=='submit',implicit_wait=False,retained=depth))
    return dict(loop_ref=loop,lower=lower,count=count,actions=actions)


def expected(parts):
    groups=[];retired=0;edges=set()
    for s in parts:
        for i in range(s['count']):
            point=s['lower']+i if s['loop_ref'] else 0
            for a in s['actions']:
                if a['kind']=='submit':groups.append((a['event_ref'],point))
                if a['kind']=='wait':
                    end=max(retired,len(groups)-a['retained'])
                    edges.update((source,coord,a['event_ref'],point) for source,coord in groups[retired:end])
                    retired=end
    return edges,len(groups),retired-1


def expanded(result):
    edges=set()
    for r in result['relations']:
        if r['reason']!='async_wait_complete':continue
        a,b=r['source_coordinates'],r['target_coordinates']
        for i in range(a['count']):
            edges.add((r['source'],a['first']+i*a['step'],r['target'],b['first']+i*b['step']))
    return edges


def test_compact_frontiers_match_random_finite_reference():
    rng=random.Random(1049)
    for trial in range(120):
        parts=[]
        for j in range(rng.randrange(1,5)):
            actions=[(rng.choice(['submit','wait']),rng.randrange(8)) for _ in range(rng.randrange(1,7))]
            parts.append(template(actions,rng.randrange(1,14),f'loop{j}',j+1,f'{j}:'))
        want,total,retired=expected(parts);result=solve_strand(parts)
        assert expanded(result)==want,(trial,parts,result)
        assert result['exit_state']['committed_group_count']==total
        assert result['exit_state']['retired_through']==retired


@pytest.mark.parametrize('count',[8,8192])
def test_prefix_two_commits_wait_one_then_zero_and_drain(count):
    parts=[template([('submit',None),('wait',0)],prefix='prefix'),
           template([('submit',None),('submit',None),('wait',1),('wait',0)],count,'k',1,'body'),
           template([('submit',None),('wait',0)],prefix='tail')]
    result=solve_strand(parts)
    assert expanded(result)==expected(parts)[0]
    assert len(result['groups'])==4 and len(result['relations'])<=16
    assert not result['exit_state']['pending_groups']


def test_wait_after_loop_retires_a_range_without_expanding():
    parts=[template([('submit',None)],8192,'k',prefix='body'),template([('wait',1)],prefix='tail')]
    result=solve_strand(parts)
    edges=[r for r in result['relations'] if r['reason']=='async_wait_complete']
    assert len(edges)==1 and edges[0]['source_coordinates']['count']==8191
    assert edges[0]['target_coordinates']==dict(kind='once',first=0,step=0,count=8191)
    assert result['exit_state']['pending_groups'][0]['groups']==dict(first=8191,step=1,count=1)


@pytest.mark.parametrize('count',[2,128,8192])
def test_same_loop_activation_intervals_keep_first_round_distance_and_drain(count):
    head=template([('submit',None)],1,'k',0,'body')
    core=template([('submit',None),('wait',1)],count-1,'k',1,'body')
    tail=template([('wait',0)],prefix='drain')
    result=solve_strand([head,core,tail])
    assert expanded(result)==expected([head,core,tail])[0]
    periodic=[r for r in result['relations'] if r['reason']=='async_wait_complete' and r['target']=='body1']
    assert periodic and all(r['distance']==1 for r in periodic)
    assert any(r['source_coordinates']['first']==0 and r['target_coordinates']['first']==1 for r in periodic)
    drain=[r for r in result['relations'] if r['reason']=='async_wait_complete' and r['target']=='drain0']
    assert len(drain)==1 and drain[0]['source_coordinates']['first']==count-1
    assert not result['exit_state']['pending_groups']
    assert len(result['relations'])<10


@needs_tilelang
@pytest.mark.parametrize('count',[2,128,8192])
def test_conditional_wait_keeps_source_loop_and_continuous_queue(count):
    from test_frontend_s6_completion import setup
    from test_frontend_s3 import api
    from test_frontend_s5 import bind
    from tilesight_for_tilelang.frontend.dependency import analyze_dependencies
    tvm,_=api();t,mma,wait,wrap=setup();k=t.Var('k','int32')
    body=t.SeqStmt([t.For(k,0,count,t.ForKind.SERIAL,
        t.SeqStmt([mma(),t.IfThenElse(k>0,wait(1),None)])),wait(0)])
    scope=t.AttrStmt(tvm.runtime.convert([128]),'kWarpSpecializationScope',0,body)
    m=analyze_dependencies(bind(wrap(scope)))
    p=next(iter(m.dependency_plan.preparations.values()));q=p.queue_analysis
    assert not q['requirements']
    s=q['strands'][0]
    assert s['exit_state']['committed_group_count']==count and not s['exit_state']['pending_groups']
    within=[r for r in s['relations'] if r['reason']=='async_wait_complete' and r['target_loop_ref'] is not None]
    assert within and all(r['distance']==1 for r in within)
    assert sum(r['source_coordinates']['count'] for r in within)==count-1
    assert any(r['source_coordinates']['first']==0 and r['target_coordinates']['first']==1 for r in within)
    assert len(p.loops)==1 and len(s['relations'])<10
    wait_refs={r['target'] for r in within}
    domains=[v for v in p.graph_analysis['domains'].values() if v['source_event_ref'] in wait_refs]
    assert domains and all(v['coordinates']['first']>=1 for v in domains)
    assert sum(v['coordinates']['count'] for v in domains)==count-1
    assert all('data_activation_possible' not in v['assumptions'] for v in domains)


def test_wait_depth_increase_does_not_unretire_previous_groups():
    parts=[template([('submit',None),('wait',0),('wait',7)],16,'k')]
    result=solve_strand(parts)
    assert expanded(result)==expected(parts)[0]
    assert not result['exit_state']['pending_groups']


def test_explicit_commit_includes_multiple_submissions_and_empty_group():
    s=template([('submit',None),('submit',None),('commit',None),('commit',None),('wait',1)],4,'k')
    for a in s['actions']:a['implicit_commit']=False
    r=solve_strand([s])
    done=[e for e in r['relations'] if e['reason']=='async_wait_complete']
    assert {e['source'] for e in done}=={'a0','a1'}
    assert r['exit_state']['committed_group_count']==8
    assert r['exit_state']['pending_groups'][0]['submission_refs']==()


def test_implicit_wait_never_creates_same_occurrence_self_edge():
    s=template([('submit',0)],8,'k');s['actions'][0]['implicit_wait']=True
    r=solve_strand([s])
    assert not r['relations'] and not r['exit_state']['pending_groups']


def explicit(kinds, count=1, loop=None, lower=0, prefix='a'):
    s=template(kinds,count,loop,lower,prefix)
    for a in s['actions']:a['implicit_commit']=False
    return s


def explicit_reference(parts):
    opened=[];groups=[];retired=0;commits=set();done=set()
    for s in parts:
        for i in range(s['count']):
            point=s['lower']+i*s.get('coordinate_step',1) if s['loop_ref'] else 0
            for a in s['actions']:
                at=point+a.get('coordinate_offset',0)
                if a['kind']=='submit':opened.append((a['event_ref'],at))
                if a['kind']=='commit' or a['implicit_commit']:
                    commits.update((src,x,a['event_ref'],at) for src,x in opened if src!=a['event_ref'])
                    groups.append(tuple(opened));opened=[]
                if a['kind']=='wait' or a['implicit_wait']:
                    end=max(retired,len(groups)-a['retained'])
                    done.update((src,x,a['event_ref'],at) for g in groups[retired:end] for src,x in g)
                    retired=end
    return commits,done,len(groups),retired-1,opened


def relation_edges(result, reason):
    return {(r['source'],r['source_coordinates']['first']+i*r['source_coordinates']['step'],
             r['target'],r['target_coordinates']['first']+i*r['target_coordinates']['step'])
            for r in result['relations'] if r['reason']==reason for i in range(r['source_coordinates']['count'])}


@pytest.mark.parametrize('count',[1,8,8192])
@pytest.mark.parametrize('commit_loop',[False,True])
def test_submit_loop_binds_every_occurrence_to_later_commit(count,commit_loop):
    parts=[explicit([('submit',None),('submit',None)],count,'ki',3,'load'),
           explicit([('commit',None),('wait',0)],3 if commit_loop else 1,'k' if commit_loop else None,5,'tail')]
    result=solve_strand(parts);commit,done,total,retired,opened=explicit_reference(parts)
    assert relation_edges(result,'async_commit')==commit
    assert expanded(result)==done
    assert result['exit_state']['committed_group_count']==total
    assert result['exit_state']['retired_through']==retired
    assert not result['exit_state']['uncommitted'] and not opened
    assert len(result['relations'])<=6


def test_two_open_loops_and_prefix_share_one_later_group():
    parts=[explicit([('submit',None)],prefix='prefix'),
           explicit([('submit',None)],4,'i',2,'left'),
           explicit([('submit',None)],3,'j',7,'right'),
           explicit([('commit',None),('wait',0)],prefix='tail')]
    result=solve_strand(parts);commit,done,total,_,_=explicit_reference(parts)
    assert relation_edges(result,'async_commit')==commit and expanded(result)==done
    assert total==result['exit_state']['committed_group_count']==1


def test_uncommitted_loop_keeps_domain_and_wait_does_not_complete_it():
    parts=[explicit([('submit',None)],8192,'ki',5,'body'),explicit([('wait',0)],prefix='tail')]
    result=solve_strand(parts)
    assert not expanded(result) and not result['groups']
    assert result['exit_state']['uncommitted_domains']==(
        dict(event_ref='body0',loop_ref='ki',coordinates=dict(kind='iteration',first=5,step=1,count=8192)),)


def test_open_batch_reference_across_multiple_commit_sections():
    rng=random.Random(148)
    for _ in range(60):
        parts=[]
        for j in range(4):
            if rng.randrange(2):
                kinds=[('submit',None)]*rng.randrange(1,4)
            else:
                kinds=[('submit',None),('commit',None),('wait',rng.randrange(3))]
            parts.append(explicit(kinds,rng.randrange(1,8),f'k{j}',j,f'{j}:'))
        parts.append(explicit([('commit',None),('wait',0)],prefix='tail'))
        result=solve_strand(parts);commit,done,total,retired,_=explicit_reference(parts)
        assert relation_edges(result,'async_commit')==commit
        assert expanded(result)==done
        assert result['exit_state']['committed_group_count']==total
        assert result['exit_state']['retired_through']==retired


@needs_tilelang
@pytest.mark.parametrize('count',[8,8192])
def test_ws_wgmma_consumes_s5_without_rebinding_and_retains_tail(count):
    from test_frontend_s6_completion import setup
    from test_frontend_s3 import api
    from test_frontend_s5 import bind
    from tilesight_for_tilelang.frontend.contracts import payload
    from tilesight_for_tilelang.frontend.dependency import analyze_dependencies
    from tilesight_for_tilelang.frontend.pipeline import validate
    tvm,_=api();t,mma,wait,wrap=setup();k=t.Var('k','int32')
    scope=t.AttrStmt(tvm.runtime.convert([128]),'kWarpSpecializationScope',0,
        t.For(k,0,count,t.ForKind.SERIAL,t.SeqStmt([mma(),wait(1)])))
    m=bind(wrap(scope));before=payload(m);out=analyze_dependencies(m)
    assert payload(m)==before and not validate(out)
    p=next(iter(out.dependency_plan.preparations.values()));q=p.queue_analysis
    assert not q['requirements'] and len(q['strands'])==1
    strand=q['strands'][0]
    edges=[r for r in strand['relations'] if r['reason']=='async_wait_complete']
    assert len(edges)==1 and edges[0]['distance']==1
    assert edges[0]['source_coordinates']['count']==count-1
    assert strand['exit_state']['pending_groups'][0]['groups']['count']==1


@needs_tilelang
def test_cp_async_wait_does_not_consume_wgmma_groups_in_ws():
    from test_frontend_s6_completion import setup
    from test_frontend_s3 import api
    from test_frontend_s5 import bind
    from test_frontend_call_effects import intrin
    from tilesight_for_tilelang.frontend.dependency import analyze_dependencies
    tvm,_=api();t,mma,_,wrap=setup()
    body=t.SeqStmt([mma(),t.Evaluate(intrin(t,'int32','tirx.ptx_wait_group',0))])
    m=bind(wrap(t.AttrStmt(tvm.runtime.convert([128]),'kWarpSpecializationScope',0,body)))
    p=next(iter(analyze_dependencies(m).dependency_plan.preparations.values()))
    assert not p.queue_analysis['requirements']
    assert all(not s['relations'] for s in p.queue_analysis['strands'])
    cp=next(s for s in p.queue_analysis['strands'] if s['mechanism']=='cp_async_group')
    wg=next(s for s in p.queue_analysis['strands'] if s['mechanism']=='wgmma_group')
    assert cp['entry_waits'] and wg['exit_state']['pending_groups']


@needs_tilelang
def test_disjoint_warpgroups_keep_independent_commit_histories():
    from test_frontend_s6_completion import setup
    from test_frontend_s3 import api
    from test_frontend_s5 import bind
    from tilesight_for_tilelang.frontend.dependency import analyze_dependencies
    tvm,_=api();t,mma,wait,_=setup();tx=t.Var('tx','int32')
    iv=t.IterVar(tvm.ir.Range(0,256),tx,t.IterVar.ThreadIndex,'threadIdx.x')
    scope=t.AttrStmt(tvm.runtime.convert([128,128]),'kWarpSpecializationScope',0,
        t.IfThenElse(tx<128,t.SeqStmt([mma(),wait(0)]),t.SeqStmt([mma(),wait(1)])))
    m=bind(t.AttrStmt(iv,'thread_extent',256,scope))
    p=next(iter(analyze_dependencies(m).dependency_plan.preparations.values()))
    q=p.queue_analysis
    assert not q['requirements'] and len(q['strands'])==2
    assert sorted(s['exit_state']['retired_through'] for s in q['strands'])==[-1,0]
    for strand in q['strands']:
        assert all(r['source'] in strand['event_refs'] and r['target'] in strand['event_refs'] for r in strand['relations'])


@needs_tilelang
def test_partial_warpgroup_does_not_claim_completion():
    from test_frontend_s6_completion import setup
    from test_frontend_s3 import api
    from test_frontend_s5 import bind
    from tilesight_for_tilelang.frontend.dependency import analyze_dependencies
    tvm,_=api();t,mma,wait,wrap=setup(64)
    scope=t.AttrStmt(tvm.runtime.convert([64]),'kWarpSpecializationScope',0,t.SeqStmt([mma(),wait(0)]))
    m=bind(wrap(scope));p=next(iter(analyze_dependencies(m).dependency_plan.preparations.values()))
    assert any(r['code']=='ws_wgmma_group_participants_unresolved' for r in p.queue_analysis['requirements'])
    assert not p.queue_analysis['strands']


@needs_tilelang
@pytest.mark.parametrize('looped',[False,True])
def test_ws_explicit_cp_async_group_preserves_submit_commit_wait(looped):
    from test_frontend_s3 import api
    from test_frontend_s5 import bind
    from test_frontend_call_effects import intrin
    from tilesight_for_tilelang.frontend.dependency import analyze_dependencies
    from tilesight_for_tilelang.frontend.pipeline import validate
    tvm,t=api();tx=t.Var('tx','int32')
    iv=t.IterVar(tvm.ir.Range(0,128),tx,t.IterVar.ThreadIndex,'threadIdx.x')
    src=t.decl_buffer((128,),'float32',name='src');dst=t.decl_buffer((128,),'float32',name='dst',scope='shared')
    ptr=lambda b,mask:intrin(t,'handle','tl.access_ptr',b[tx],1,mask)
    copy=t.Evaluate(intrin(t,'void','tl.ptx_cp_async',ptr(dst,2),ptr(src,1),4))
    if looped:
        copy=t.For(t.Var('ki','int32'),0,8,t.ForKind.SERIAL,copy)
    commit=t.Evaluate(intrin(t,'int32','tirx.ptx_commit_group'))
    wait=t.Evaluate(intrin(t,'int32','tirx.ptx_wait_group',0))
    scope=t.AttrStmt(tvm.runtime.convert([128]),'kWarpSpecializationScope',0,t.SeqStmt([copy,commit,wait]))
    m=bind(t.AttrStmt(iv,'thread_extent',128,scope),(src,))
    out=analyze_dependencies(m);assert not validate(out)
    p=next(iter(out.dependency_plan.preparations.values()));q=p.queue_analysis
    assert not q['requirements'] and len(q['strands'])==1
    s=q['strands'][0]
    assert s['mechanism']=='cp_async_group'
    assert {r['reason'] for r in s['relations']}=={'async_commit','async_wait_commit','async_wait_complete'}
    assert not s['exit_state']['pending_groups'] and not s['exit_state']['uncommitted']
    if looped:
        completed=[r for r in s['relations'] if r['reason']=='async_wait_complete']
        assert len(completed)==1 and completed[0]['source_coordinates']['count']==8
        assert completed[0]['target_coordinates']==dict(kind='once',first=0,step=0,count=8)
