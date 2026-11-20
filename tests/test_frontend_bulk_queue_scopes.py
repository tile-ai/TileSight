"""Bulk read completion does not publish the global write or merge issuer queues."""
from types import SimpleNamespace
import random
import pytest
from conftest import needs_tilelang
from tilesight_for_tilelang.frontend.dependency.ws.queues import solve_bulk_strand, attach_bulk_waits


def part(kinds, count=1, loop=None, prefix='a'):
    return dict(loop_ref=loop,lower=0,count=count,actions=[dict(
        event_ref=prefix+str(i),kind=k,implicit_commit=False,implicit_wait=False,
        retained=n,completion_scope=scope) for i,(k,n,scope) in enumerate(kinds)])


SUBMIT=('submit',None,'full_transfer')
COMMIT=('commit',None,'full_transfer')
READ=('wait',0,'source_read')
FULL=('wait',0,'full_transfer')


def edges(rows):
    result=set()
    for r in rows:
        a,b=r['source_coordinates'],r['target_coordinates']
        result.update((r['source'],a['first']+i*a['step'],r['target'],b['first']+i*b['step'])
                      for i in range(a['count']))
    return result


def test_read_wait_releases_reads_but_keeps_global_writes_pending():
    result=solve_bulk_strand([part([SUBMIT,COMMIT,READ])])
    assert result['exit_state']['retired_through']==-1
    assert result['exit_state']['pending_groups']
    assert result['read_exit_state']['retired_through']==0
    assert not result['read_exit_state']['pending_groups']
    assert all(r['reason']!='async_wait_complete' for r in result['relations'])
    assert {r['source_event'] for r in result['read_completions']}=={'source_read_done'}
    assert edges(result['read_completions'])=={('a0',0,'a2',0)}
    assert any(r['source']=='a1' and r['target']=='a2' and r['source_event']=='start'
               for r in result['relations'])


def test_bulk_submit_loop_later_commit_preserves_separate_read_and_write_frontiers():
    result=solve_bulk_strand([part([SUBMIT],8,'p','copy'),part([COMMIT,READ],prefix='tail')])
    assert edges(result['read_completions'])=={('copy0',i,'tail1',0) for i in range(8)}
    assert result['exit_state']['committed_group_count']==1
    assert result['exit_state']['pending_groups'] and result['exit_state']['retired_through']==-1
    assert not result['read_exit_state']['pending_groups']


@pytest.mark.parametrize('count',[2,8192])
def test_later_full_wait_still_closes_writes_after_read_waits(count):
    result=solve_bulk_strand([part([SUBMIT,COMMIT,READ],count,'k'),part([FULL],prefix='tail')])
    full=[r for r in result['relations'] if r['reason']=='async_wait_complete']
    assert edges(full)=={('a0',k,'tail0',0) for k in range(count)}
    assert not result['exit_state']['pending_groups']
    assert len(full)==1 and len(result['read_completions'])<=2
    assert edges(result['read_completions'])=={('a0',k,'a2',k) for k in range(count)}


def test_full_wait_covers_read_scope_without_a_later_read_edge():
    result=solve_bulk_strand([part([SUBMIT,COMMIT,FULL,READ])])
    assert edges(result['read_completions'])=={('a0',0,'a2',0)}
    assert not result['read_exit_state']['pending_groups']


def test_random_compact_two_frontiers_match_independent_finite_ledger():
    rng=random.Random(771)
    for _ in range(100):
        parts=[]
        for j in range(rng.randrange(1,4)):
            kinds=[]
            for i in range(rng.randrange(1,6)):
                kinds += [SUBMIT,COMMIT] if rng.randrange(2) else [
                    ('wait',rng.randrange(3),rng.choice(['source_read','full_transfer']))]
            parts.append(part(kinds,rng.randrange(1,10),'k'+str(j),prefix=str(j)+':'))
        groups=[];retired={'source_read':0,'full_transfer':0};want={s:set() for s in retired}
        for p in parts:
            for k in range(p['count']):
                opened=[]
                for a in p['actions']:
                    if a['kind']=='submit':opened.append((a['event_ref'],k))
                    elif a['kind']=='commit':groups.append(opened);opened=[]
                    else:
                        scopes=['source_read']+(['full_transfer'] if a['completion_scope']=='full_transfer' else [])
                        for scope in scopes:
                            end=max(retired[scope],len(groups)-a['retained'])
                            for group in groups[retired[scope]:end]:
                                want[scope].update((src,coord,a['event_ref'],k) for src,coord in group)
                            retired[scope]=end
        result=solve_bulk_strand(parts)
        assert edges(result['read_completions'])==want['source_read']
        assert edges([r for r in result['relations'] if r['reason']=='async_wait_complete'])==want['full_transfer']
        assert result['exit_state']['retired_through']==retired['full_transfer']-1
        assert result['read_exit_state']['retired_through']==retired['source_read']-1


class Actors:
    def actor_covers(self,a,b):return a.points>=b.points
    def actor_overlap(self,a,b):return bool(a.points&b.points)


def actor(name,points):return SimpleNamespace(event_id=name,points=set(points))


def test_wide_wait_joins_separate_issuer_histories():
    issuers={('tma_store_group',i):actor('issuer'+str(i),[i]) for i in (0,32)}
    wait=actor('wait',range(128));action={'event_ref':'wait'}
    attached,requirements,empty=attach_bulk_waits(Actors(),issuers,[(wait,action)])
    assert set(attached)==set(issuers) and not requirements and not empty
    assert all(a==[action] for a in attached.values())


def test_partial_wait_does_not_retire_nonparticipating_issuers():
    key=('tma_store_group','cohort')
    attached,requirements,_=attach_bulk_waits(Actors(),{key:actor('issuer',range(32))},
        [(actor('wait',[0]),{})])
    assert not attached and requirements[0]['code']=='ws_queue_wait_actor_scope_unresolved'


def test_disjoint_wait_does_not_consume_another_queue():
    attached,requirements,empty=attach_bulk_waits(Actors(),{('tma_store_group',0):actor('issuer',[0])},
        [(actor('wait',[32]),{})])
    assert not attached and not requirements and empty==('wait',)


def test_symbolic_actor_membership_does_not_discharge_unknown_activation():
    from tilesight_for_tilelang.frontend.contracts import Fact
    from tilesight_for_tilelang.frontend.dependency.participation import membership_known
    from tilesight_for_tilelang.frontend.dependency.ws.domains import occurrences
    from tilesight_for_tilelang.frontend.dependency.ws.normalize import Pending
    domain=dict(frame=('tx',),exact_membership_when_active=False,joint_guards=(),
        activation_guards=(('g',True),),selection=dict(identity_rule='deterministic_membermask',
        membermask=0xffffffff,cohorts=(dict(warp=0,selected_count=1,
        candidate_points=tuple((i,) for i in range(32))),)))
    assert membership_known(domain)
    event=SimpleNamespace(event_id='op',context_ref='ctx',participants=Fact.known(domain))
    facts=SimpleNamespace(m=SimpleNamespace(contexts={'ctx':None},expression_contexts={}),t=None,
        q=SimpleNamespace(resolve=lambda *args:Fact.unresolved('runtime_activation')))
    with pytest.raises(Pending):occurrences(facts,SimpleNamespace(),event)
    assert not membership_known(dict(domain,joint_guards=(('joint',True),)))
    assert not membership_known(dict(frame=('tx',),count=Fact.known(1),
        candidate_domain=dict(exact_points=tuple((i,) for i in range(32)))))


@needs_tilelang
@pytest.mark.parametrize('read',[True,False])
def test_real_tma_operands_preserve_wait_scope_through_s6(read):
    from test_frontend_low_level_memory import store_fixture
    from test_frontend_s3 import api
    from test_frontend_s5 import bind
    from tilesight_for_tilelang.frontend.dependency import analyze_dependencies
    from tilesight_for_tilelang.frontend.pipeline import validate
    tvm,t=api();body,buffers=store_fixture(read)
    scope=t.AttrStmt(tvm.runtime.convert([32]),'kWarpSpecializationScope',0,body.body)
    body=t.AttrStmt(body.node,body.attr_key,body.value,scope)
    module=analyze_dependencies(bind(body,buffers))
    assert not validate(module)
    prepared=next(iter(module.dependency_plan.preparations.values()))
    queue=prepared.queue_analysis
    strand=next(s for s in queue['strands'] if s['mechanism']=='tma_store_group')
    assert bool(strand['exit_state']['pending_groups'])==read
    assert not strand['read_exit_state']['pending_groups']
    if read:
        assert not queue['requirements']
        assert not any(r['reason']=='async_wait_complete' for r in strand['relations'])
        assert not any(r['source_event']=='source_read_done' for r in prepared.graph_analysis['relations'])
        projected=[r for r in prepared.graph_analysis['relations']
                   if 'async_source_read_complete' in r['reasons']]
        assert projected and all(r['source_event']=='done' for r in projected)
        assert all('source_read_uses_whole_transfer_done' in r['assumptions'] for r in projected)
        assert all(any(p.get('completion_scope')=='source_read' for p in r['proofs']) for r in projected)
    else:
        assert not queue['requirements']
        assert any(r['reason']=='async_wait_complete' for r in strand['relations'])


@needs_tilelang
def test_full_wait_in_wider_domain_does_not_become_a_group_rendezvous():
    from test_frontend_low_level_memory import store_fixture
    from test_frontend_s3 import api
    from test_frontend_s5 import bind
    from tilesight_for_tilelang.frontend.dependency import analyze_dependencies
    tvm,t=api();body,buffers=store_fixture(False)
    branch=body.body;stmts=list(branch.then_case.seq)
    seq=t.SeqStmt([t.IfThenElse(branch.condition,t.SeqStmt(stmts[:3]),None),
                   stmts[3],t.IfThenElse(branch.condition,stmts[4],None)])
    scope=t.AttrStmt(tvm.runtime.convert([32]),'kWarpSpecializationScope',0,seq)
    module=analyze_dependencies(bind(t.AttrStmt(body.node,body.attr_key,body.value,scope),buffers))
    p=next(iter(module.dependency_plan.preparations.values()))
    assert not p.queue_analysis['requirements']
    strand=next(s for s in p.queue_analysis['strands'] if s['mechanism']=='tma_store_group')
    release=next(r for r in strand['relations'] if r['reason']=='async_wait_complete')
    domains=p.graph_analysis['domains']
    wait_views={r:v for r,v in domains.items() if v['source_event_ref']==release['target']}
    assert len(wait_views)==2
    done=[r for r in p.graph_analysis['relations'] if 'async_wait_complete' in r['reasons']]
    assert len(done)==1
    target=domains[done[0]['target_domain_ref']]
    source=domains[done[0]['source_domain_ref']]
    assert target['actor_cells']==source['actor_cells']
    assert len(target['actor_cells'])==1


@needs_tilelang
@pytest.mark.parametrize('read',[True,False])
def test_elected_submit_and_separate_commit_use_existing_symbolic_actor(read):
    from test_frontend_low_level_memory import store_fixture
    from test_frontend_s3 import api
    from test_frontend_s5 import bind
    from test_frontend_call_effects import intrin
    from tilesight_for_tilelang.frontend.dependency import analyze_dependencies
    from tilesight_for_tilelang.frontend.dependency.facts import Facts
    tvm,t=api();body,buffers=store_fixture(read)
    stmts=list(body.body.then_case.seq)
    def elected(stmt):return t.IfThenElse(intrin(t,'bool','tl.tl_shuffle_elect',32),stmt,None)
    seq=t.SeqStmt([elected(stmts[1]),elected(stmts[2]),stmts[3]])
    scope=t.AttrStmt(tvm.runtime.convert([32]),'kWarpSpecializationScope',0,seq)
    module=analyze_dependencies(bind(t.AttrStmt(body.node,body.attr_key,body.value,scope),buffers))
    p=next(iter(module.dependency_plan.preparations.values()))
    queue=p.queue_analysis
    assert len(queue['strands'])==1
    strand=queue['strands'][0]
    assert strand['mechanism']=='tma_store_group'
    submit=next(p.events[r] for r in strand['event_refs']
                if module.operations[p.events[r].operation_ref].semantics['opcode']=='tl.tma_store')
    assert submit.participants.value['exact_points'] is None
    assert Facts(module).actor_key(submit)[1]=='warp_election'
    assert bool(strand['exit_state']['pending_groups'])==read
    assert not queue['requirements']
