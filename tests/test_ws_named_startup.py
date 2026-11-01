"""Named startup credits require a source-order certificate, not equal totals."""
from dataclasses import replace
import pytest
from conftest import needs_tilelang
from test_ws_protocol_solver import Fixture
from test_ws_barrier_state import scalar
from tilesight_for_tilelang.semantics.scheduling_plan.ws_dependency.analysis import analyze_ws_scope
from tilesight_for_tilelang.semantics.scheduling_plan.ws_dependency.barriers.ordered_named import (
    instances, candidate, certify, RULE)
from tilesight_for_tilelang.semantics.scheduling_plan.ws_dependency.barriers.normalize import normalize
from tilesight_for_tilelang.semantics.scheduling_plan.ws_dependency.rounds import register
from tilesight_for_tilelang.semantics.scheduling_plan.ws_dependency.events import partition_events
from tilesight_for_tilelang.semantics.scheduling_plan.ws_dependency.domains import DomainPending

pytestmark = needs_tilelang


def named(f, name, role, barrier, sync=False):
    bounds = {'a': (0,128), 'b': (128,256), 'c': (256,384)}[role]
    node = f.op(name, 'tirx.tvm_storage_sync' if sync else 'tl.named_barrier_arrive', role, bounds)
    offset = int(sync)
    f.protocols[-1] = replace(f.protocols[-1], scalars=(
        scalar(f, ('arg:'+str(offset),), barrier), scalar(f, ('arg:'+str(offset+1),),256)))
    return node


def bootstrap(reverse=False):
    f=Fixture(); k=f.t.Var('k','int32'); j=f.t.Var('j','int32')
    prime=named(f,'prime','a',1)
    a=f.loop('a','a',k,0,5,[named(f,'a-sync','a',1,True),named(f,'a-arrive','a',2)])
    b=f.loop('b','b',j,0,5,[named(f,'b-sync','b',2,True),named(f,'b-arrive','b',1)])
    return f.scope([b,prime,a] if reverse else [prime,a,b])


@pytest.mark.parametrize('reverse',[False,True])
def test_bootstrap_and_all_cross_barrier_handoffs(reverse):
    plan=analyze_ws_scope(bootstrap(reverse))
    assert not plan.diagnostics
    first=next(p for p in plan.barrier_result.generations if p.key[1]==(1,))
    second=next(p for p in plan.barrier_result.generations if p.key[1]==(2,))
    assert first.rule==second.rule==RULE
    assert first.closed_generations.count==second.closed_generations.count==5
    def points(e):
        return [(e.occurrence.coordinates.first+i*e.occurrence.coordinates.step,
                 e.rank.first+i*e.rank.step) for i in range(e.rank.count)]
    mapping={}
    for e in first.arrivals:
        mapping.setdefault(e.occurrence.event.event_id,[]).extend(points(e))
    assert mapping['prime']==[(0,0)]
    assert mapping['a-sync']==[(k,k) for k in range(5)]
    assert mapping['b-arrive']==[(k,k+1) for k in range(5)]
    tail,=first.pending_effects
    assert tail.occurrence.event.event_id=='b-arrive' and points(tail)==[(4,5)]
    assert all(r.source_event=='start' for r in plan.protocol_relations
               if r.source=='a-sync' and r.reason=='arrival_contribution')


def trace_inputs(scope):
    rounds,endpoints,_=register(scope)
    events,_=partition_events(endpoints)
    rounds={r.loop_ref:r for r in rounds}
    effects=normalize(scope,events,rounds).effects
    actions,queues=instances(effects,events,rounds)
    return effects,actions,queues


@pytest.mark.parametrize('reverse',[False,True])
def test_other_barrier_can_release_a_competing_arrival(reverse):
    f=Fixture()
    a=[named(f,'a-g','a',1),named(f,'a-h','a',2,True)]
    b=[named(f,'b-g','b',1,True)]
    c=[named(f,'c-h','c',2,True),named(f,'c-g','c',1)]
    effects,actions,queues=trace_inputs(f.scope(c+b+a if reverse else a+b+c))
    assigned,closed=candidate(effects,actions,queues)
    with pytest.raises(DomainPending,match='membership_ambiguous'):
        certify(effects,actions,queues,assigned,closed)


def test_nonblocking_arrivals_do_not_prove_round_membership():
    f=Fixture()
    nodes=[named(f,'a1','a',1),named(f,'a2','a',1),named(f,'b1','b',1),named(f,'b2','b',1)]
    effects,actions,queues=trace_inputs(f.scope(nodes))
    assigned,closed=candidate(effects,actions,queues)
    with pytest.raises(DomainPending,match='membership_ambiguous'):
        certify(effects,actions,queues,assigned,closed)


def test_missing_contribution_is_not_certified():
    f=Fixture(); nodes=[named(f,'wait','a',1,True)]
    effects,actions,queues=trace_inputs(f.scope(nodes))
    with pytest.raises(DomainPending,match='tail_incomplete'):
        candidate(effects,actions,queues)


def test_certificate_budget_does_not_silently_truncate(monkeypatch):
    import tilesight_for_tilelang.semantics.scheduling_plan.ws_dependency.barriers.ordered_named as module
    effects,actions,queues=trace_inputs(bootstrap())
    assigned,closed=candidate(effects,actions,queues)
    monkeypatch.setattr(module,'MAX_CERTIFICATE_BITS',1)
    with pytest.raises(DomainPending,match='certificate_budget'):
        certify(effects,actions,queues,assigned,closed)


def test_certificate_independently_checks_closed_and_tail_credit():
    f=Fixture()
    effects,actions,queues=trace_inputs(f.scope([named(f,'a','a',1),named(f,'b','b',1)]))
    key=effects[0].key
    with pytest.raises(DomainPending,match='inventory_mismatch'):
        certify(effects,actions,queues,(0,0),{})
    with pytest.raises(DomainPending,match='tail_credit_mismatch'):
        certify(effects,actions,queues,(0,0),{key:0})
    with pytest.raises(DomainPending,match='credit_mismatch'):
        certify(effects,actions,queues,(0,1),{key:1})
    with pytest.raises(DomainPending,match='inventory_mismatch'):
        certify(effects,actions,queues,(0,2),{key:1})
