"""Possible issuers affect ordering, never arrivals or must-write coverage."""
import pytest
from conftest import needs_tilelang
from test_frontend_s6 import analyze, api
from test_frontend_s6_regions import fixture
from test_frontend_call_effects import intrin
from tilesight_for_tilelang.frontend.contracts import Fact
from tilesight_for_tilelang.frontend.dependency.participation import rendezvous_order

pytestmark = needs_tilelang


def symbolic_subset(event, points):
    frame = ('thread',)
    event.participants = Fact.known(dict(event.participants.value, frame=frame,
        exact_points=None, full_cta_when_active=False, joint_guards=(('symbolic',True),),
        candidate_domain=dict(frame=frame, exact_points=tuple((i,) for i in points))))


@pytest.mark.parametrize('scope,assumption', [('local','conditional_same_thread_local_order'),
    ('shared','conditional_issuer_domain_order'),('global','conditional_issuer_domain_order')])
def test_conditional_order_keeps_possible_input_version(scope,assumption):
    f,r,edges,m,make,_=fixture(scope=scope)
    w=make('write','write',actor=0);read=make('read','read',actor=0)
    symbolic_subset(r.events['write'],range(32));symbolic_subset(r.events['read'],range(32))
    m.consumes(w);m.consumes(read)
    assert any('RAW' in e.reasons for e in edges.snapshot())
    assert not r.requirements
    # A possible write must not consume the externally supplied input version.
    assert m.incoming
    assert assumption in edges.snapshot()[0].assumptions


@pytest.mark.parametrize('scope', ['shared','global'])
def test_conditional_order_is_not_coverage_even_with_definite_writer(scope):
    f,r,edges,m,make,k=fixture(scope=scope)
    w=make('write','write',actor=0);read=make('read','read',actor=0)
    definite=r.events['write']
    definite.participants=Fact.known(dict(definite.participants.value, frame=('thread',),
        exact_points=tuple((i,) for i in range(64))))
    symbolic_subset(r.events['read'],range(32))
    before=r.events['read'].participants
    assert f.executes_when_participating(definite)
    assert f.actor_covers(definite,r.events['read'])
    m.consumes(w);m.consumes(read)
    assert m.incoming and not m.can_cover(w,read,w,read)
    assert r.events['read'].participants is before
    assert not m.published and not r.order_evidence


@pytest.mark.parametrize('points,frame', [(range(32,64),('thread',)),
    (range(16,48),('thread',)),(range(32),('other-thread',))])
def test_conditional_order_cannot_connect_independent_actor_groups(points,frame):
    f,r,edges,m,make,_=fixture(scope='shared')
    w=make('write','write',actor=0);read=make('read','read',actor=0)
    symbolic_subset(r.events['write'],range(32));symbolic_subset(r.events['read'],points)
    r.events['read'].participants.value['frame']=frame
    m.consumes(w);m.consumes(read)
    assert not edges.snapshot()
    assert r.requirements[0]['code']=='cross_actor_order_unresolved'


def test_conditional_atomic_effects_have_only_cross_round_self_constraints():
    from dataclasses import replace
    from tilesight_for_tilelang.frontend.dependency.memory_closure import close_memory
    f,r,edges,m,make,_=fixture(scope='shared')
    write=make('atomic','write',actor=0)
    read=replace(write,access_id='atomic/read',mode='read')
    symbolic_subset(r.events['atomic'],range(32))
    r.events['atomic'].accesses=(read,write)
    m.consume_event((read,write))
    assert not edges.snapshot() and not r.requirements
    close_memory(f,r,m,edges,256)
    assert not r.requirements
    assert edges.snapshot() and all(e.distance==1 for e in edges.snapshot())
    assert all('conditional_issuer_domain_order' in e.assumptions for e in edges.snapshot())
    assert m.incoming and m.writes and m.reads


@pytest.mark.parametrize('points,expected', [(range(32),'emit'),(range(64),'unresolved'),(range(32,64),'absent')])
def test_rendezvous_requires_containment_of_possible_issuers(points,expected):
    f,r,_,_,make,_=fixture()
    make('sync','read',actor=0);make('conditional','read',actor=0)
    sync=r.events['sync'];sync.participants=Fact.known(dict(sync.participants.value,
        frame=('thread',),exact_points=tuple((i,) for i in range(32))))
    symbolic_subset(r.events['conditional'],points)
    before=r.events['conditional'].participants
    result=rendezvous_order(f,r.events['conditional'],sync)
    assert result.disposition==expected
    assert bool(result.assumptions)==(expected=='emit')
    assert r.events['conditional'].participants is before


def test_real_symbolic_thread_condition_keeps_local_dependencies():
    tvm,t=api();tx=t.Var('tx','int32');k=t.Var('k','int32')
    iv=t.IterVar(tvm.ir.Range(0,64),tx,t.IterVar.ThreadIndex,'threadIdx.x')
    a=t.decl_buffer((1,),'int32',name='a',scope='local')
    body=t.SeqStmt([t.BufferStore(a,1,[0]),t.IfThenElse(tx<k,t.BufferStore(a,a[0]+1,[0]),None)])
    plan=analyze(t.AttrStmt(iv,'thread_extent',64,t.For(k,1,5,t.ForKind.SERIAL,body)))
    assert not any(r.requirements for r in plan.regions.values())
    assert any('RAW' in e.reasons
               for r in plan.regions.values() for e in r.constraints)
    assert not any('conditional_same_thread_local_order' in e.assumptions
                   for r in plan.regions.values() for e in r.constraints)


@pytest.mark.parametrize('wait', [False,True])
def test_real_symbolic_thread_condition_receives_sync_release(wait):
    tvm,t=api();tx=t.Var('tx','int32');k=t.Var('k','int32')
    iv=t.IterVar(tvm.ir.Range(0,64),tx,t.IterVar.ThreadIndex,'threadIdx.x')
    a=t.decl_buffer((1,),'int32',name='a',scope='local')
    sync=intrin(t,'int32','tirx.ptx_wait_group',0) if wait else intrin(t,'int32','tirx.tvm_storage_sync','shared')
    body=t.SeqStmt([t.IfThenElse(tx<k,t.BufferStore(a,1,[0]),None),
        t.Evaluate(sync),t.IfThenElse(tx<k,t.BufferStore(a,2,[0]),None)])
    plan=analyze(t.AttrStmt(iv,'thread_extent',64,t.For(k,1,5,t.ForKind.SERIAL,body)))
    rows=[q for r in plan.regions.values() for q in r.requirements]
    assert not any('participation_unresolved' in q['code'] for q in rows)
    reason='async_wait_release' if wait else 'barrier_release'
    assert any(reason in e.reasons and not e.assumptions
               for r in plan.regions.values() for e in r.constraints)


@pytest.mark.parametrize('joint', [False,True])
def test_unknown_named_barrier_count_is_not_repaired_by_candidate_domain(joint):
    from test_frontend_s5 import bind
    from tilesight_for_tilelang.frontend.dependency.facts import Facts
    from tilesight_for_tilelang.frontend.dependency.synchronization import storage_rendezvous
    tvm,t=api();tx=t.Var('tx','int32')
    iv=t.IterVar(tvm.ir.Range(0,64),tx,t.IterVar.ThreadIndex,'threadIdx.x')
    sync=t.Evaluate(intrin(t,'int32','tirx.tvm_storage_sync','shared',3,32))
    module=bind(t.AttrStmt(iv,'thread_extent',64,sync));facts=Facts(module)
    op=next(o for o in module.operations.values() if o.semantics['kind']=='synchronization')
    event=facts.event(op.instance_id,{},'')
    symbolic_subset(event,range(32))
    event.participants=Fact.known(dict(event.participants.value,count=Fact.unresolved('symbolic_count'),
        joint_guards=event.participants.value['joint_guards'] if joint else ()))
    supported,reason=storage_rendezvous(facts,event,op)
    assert not supported
    assert reason==('storage_sync_activation_unresolved' if joint else 'named_barrier_count_mismatch')
