"""CTA rendezvous and read-mask approximation have distinct ownership."""
from dataclasses import replace
from types import SimpleNamespace as NS
import pytest
from conftest import needs_tilelang
from test_ws_protocol_solver import Fixture
from tilesight_for_tilelang.semantics.scheduling_plan.ws_dependency.analysis import analyze_ws_scope

pytestmark=needs_tilelang


def test_full_cta_shards_share_one_rendezvous_and_complete_together():
    f=Fixture()
    a=f.op('left','test.scalar','a',(0,128));b=f.op('right','test.scalar','b',(128,256))
    sync=f.op('sync','tirx.tvm_storage_sync',None,(0,256))
    f.operations[-1]=replace(f.operations[-1],participants=replace(f.operations[-1].participants,full_cta=True),
                            sync_arguments=('shared',))
    plan=analyze_ws_scope(f.scope([a,b,sync]))
    assert not plan.diagnostics
    flip,=plan.flips
    assert flip.threshold==256 and flip.protocol=='cta'
    actions=[a for a in plan.protocol_actions if a.kind=='arrive_wait']
    assert len(actions)==4  # arrival and wait projections of two physical cells
    arrivals=[r for r in plan.protocol_relations if r.reason=='arrival_contribution']
    waits=[r for r in plan.protocol_relations if r.reason=='barrier_wait_completion']
    assert len(arrivals)==len(waits)==2
    assert all(r.source_event=='start' and r.target==flip.event_id for r in arrivals)
    assert all(r.source==flip.event_id for r in waits)


@pytest.mark.parametrize('storage,full',[('shared',False),('global',True)])
def test_partial_or_nonshared_sync_does_not_invent_a_cta(storage,full):
    f=Fixture();n=f.op('sync','tirx.tvm_storage_sync','a',(0,128))
    f.operations[-1]=replace(f.operations[-1],participants=replace(f.operations[-1].participants,full_cta=full),
                            sync_arguments=(storage,))
    plan=analyze_ws_scope(f.scope([n]))
    assert plan.diagnostics and not plan.flips


def masked_event(kind='load',mode='read',structural=False):
    from tilesight_for_tilelang.semantics.scheduling_plan.ws.contracts import PreparedGuard
    from tilesight_for_tilelang.semantics.scheduling_plan.ws_dependency.rounds import register
    from tilesight_for_tilelang.semantics.scheduling_plan.ws_dependency.events import partition_events
    f=Fixture();k=f.t.Var('k','int32');j=f.t.Var('j','int32')
    n=f.op('masked','test.value','a',(0,128))
    guard=PreparedGuard('lazy_branch','value',('arg:0',),True,j<4,j<4,'prepared')
    op=f.operations[0]
    f.operations[0]=replace(op,site=NS(**(vars(op.site)|dict(kind=kind,accesses=(NS(mode=mode,effects=()),)))),
        operand_guards=(guard,),predicates=((None,True,(),'coordinate'),) if structural else ((f.t.EQ(k%2,0),True,(),'coordinate'),))
    scope=f.scope([f.loop('loop','a',k,0,8,[n])]);rounds,endpoints,_=register(scope)
    events,_=partition_events(endpoints)
    return events[0],{r.loop_ref:r for r in rounds},f


def test_symbolic_mask_unions_reads_and_preserves_loop_selection():
    from tilesight_for_tilelang.semantics.scheduling_plan.ws_dependency.data_domains import data_occurrences
    from tilesight_for_tilelang.semantics.scheduling_plan.ws_dependency.domains import occurrences,DomainPending
    e,rounds,_=masked_event();assumptions=[]
    result=data_occurrences(e,rounds,assumptions)
    assert sum(o.coordinates.count for o in result)==4
    assert all(o.coordinates.first%2==0 and o.coordinates.step%2==0 for o in result)
    assert assumptions and all(o.event is e for o in result)
    with pytest.raises(DomainPending):occurrences(e,rounds)


def test_effectful_calls_do_not_use_data_condition_union():
    from tilesight_for_tilelang.semantics.scheduling_plan.ws_dependency.data_domains import data_occurrences
    from tilesight_for_tilelang.semantics.scheduling_plan.ws_dependency.domains import DomainPending
    e,rounds,_=masked_event('call','read_write',False)
    with pytest.raises(DomainPending):data_occurrences(e,rounds,[])


@pytest.mark.parametrize('kind,mode',[('store','write'),('load','read')])
def test_ordinary_data_conditions_use_conservative_occurrence_union(kind,mode):
    from tilesight_for_tilelang.semantics.scheduling_plan.ws_dependency.data_domains import data_occurrences
    e,rounds,_=masked_event(kind,mode,True);assumptions=[]
    result=data_occurrences(e,rounds,assumptions)
    assert sum(o.coordinates.count for o in result)==8
    assert assumptions and assumptions[0][1]=='possible_data_condition_union'


def test_mask_policy_does_not_fabricate_a_numeric_address():
    from tilesight_for_tilelang.semantics.scheduling_plan.ws_dependency.data_domains import data_occurrences
    from tilesight_for_tilelang.semantics.scheduling_plan.ws_dependency.domains import DomainPending
    e,rounds,f=masked_event()
    with pytest.raises(DomainPending):data_occurrences(e,rounds,[],(f.t.Var('address','int32'),))

