"""Protocol state acceptance: counters survive partial generation analysis."""
from dataclasses import replace
import pytest
from conftest import needs_tilelang
from test_ws_protocol_solver import Fixture
from tilesight_for_tilelang.semantics.scheduling_plan.ws_dependency.analysis import analyze_ws_scope
from tilesight_for_tilelang.semantics.scheduling_plan.ws_dependency.reporting import ws_dependency_report

pytestmark=needs_tilelang


def scalar(f,path,value):
    from tilesight_for_tilelang.semantics.scheduling_plan.ws.contracts import ProtocolScalar
    value=f.t.IntImm('int32',value)
    return ProtocolScalar(path,value,value,'constant')


def test_two_source_operations_from_one_thread_form_one_generation():
    f=Fixture();k=f.t.Var('k','int32');j=f.t.Var('j','int32')
    body=[f.op('first','tl.mbarrier_arrive','p',(0,1),slot=0),
          f.op('second','tl.mbarrier_arrive','p',(0,1),slot=0)]
    p=f.loop('p','p',k,0,8,body)
    c=f.loop('c','c',j,0,8,[f.op('wait','tl.mbarrier_wait_parity','c',(1,2),slot=0,phase=j%2)])
    plan=analyze_ws_scope(f.scope([p,c],[('bar',(2,))]))
    assert not plan.diagnostics
    generation,=plan.barrier_result.generations
    assert generation.rule=='single_thread_credit_batches' and generation.batch==2
    assert {a.occurrence.event.event_id for a in generation.arrivals}=={'first','second'}
    assert all(a.rank.first==0 and a.rank.step==1 and a.rank.count==8 for a in generation.arrivals)
    stream=next(s for s in plan.barrier_result.streams if s.channel=='arrival')
    assert {(a.rank.first,a.rank.step,a.rank.count) for a in stream.effects}=={(0,2,8),(1,2,8)}


def test_one_contribution_per_round_batches_without_unrolling():
    f=Fixture();k=f.t.Var('k','int32');j=f.t.Var('j','int32')
    p=f.loop('p','p',k,0,1000000,[f.op('arrive','tl.mbarrier_arrive','p',(0,1),slot=0)])
    c=f.loop('c','c',j,0,500000,[f.op('wait','tl.mbarrier_wait_parity','c',(1,2),slot=0,phase=j%2)])
    plan=analyze_ws_scope(f.scope([p,c],[('bar',(2,))]))
    assert not plan.diagnostics
    arrivals=plan.barrier_result.generations[0].arrivals
    assert len(arrivals)==2
    assert {a.occurrence.coordinates.first for a in arrivals}=={0,1}
    assert all(a.occurrence.coordinates.step==2 and a.rank.count==500000 for a in arrivals)


def test_entry_credit_offsets_loop_contribution_counter():
    f=Fixture();k=f.t.Var('k','int32');j=f.t.Var('j','int32')
    prime=f.op('prime','tl.mbarrier_arrive','p',(0,1),slot=0)
    p=f.loop('p','p',k,0,3,[f.op('arrive','tl.mbarrier_arrive','p',(0,1),slot=0)])
    c=f.loop('c','c',j,0,2,[f.op('wait','tl.mbarrier_wait_parity','c',(1,2),slot=0,phase=j%2)])
    plan=analyze_ws_scope(f.scope([prime,p,c],[('bar',(2,))]))
    assert not plan.diagnostics
    stream=next(s for s in plan.barrier_result.streams if s.channel=='arrival')
    assert next(a.rank.first for a in stream.effects if a.occurrence.event.event_id=='arrive')==1
    assert any(r.source=='prime' and r.source_loop is None and r.target_coordinates.first==0
               for r in plan.protocol_relations if r.reason=='arrival_contribution')


def test_nonzero_initial_phase_is_part_of_generation_interpretation():
    f=Fixture();k=f.t.Var('k','int32');j=f.t.Var('j','int32')
    p=f.loop('p','p',k,0,4,[f.op('arrive','tl.mbarrier_arrive','p',(0,1),slot=0)])
    c=f.loop('c','c',j,0,4,[f.op('wait','tl.mbarrier_wait_parity','c',(1,2),slot=0,phase=(j+1)%2)])
    scope=f.scope([p,c],[('bar',(1,))])
    scope=replace(scope,barrier_declarations=tuple(replace(d,initial_phase=1) for d in scope.barrier_declarations))
    plan=analyze_ws_scope(scope)
    assert not plan.diagnostics and len(plan.flips)==1


def test_incomplete_batch_keeps_inventory_and_counters_without_closed_flip():
    f=Fixture();k=f.t.Var('k','int32');j=f.t.Var('j','int32')
    p=f.loop('p','p',k,0,3,[f.op('arrive','tl.mbarrier_arrive','p',(0,1),slot=0)])
    c=f.loop('c','c',j,0,2,[f.op('wait','tl.mbarrier_wait_parity','c',(1,2),slot=0,phase=j%2)])
    plan=analyze_ws_scope(f.scope([p,c],[('bar',(2,))]))
    assert any(c=='barrier_generation_missing_contribution' for _,c in plan.diagnostics)
    assert not plan.flips and plan.barrier_result.streams
    report=ws_dependency_report(plan)['barrier_state']
    assert report['normalization']['status']=='complete'
    assert report['streams']['status']=='complete'
    assert report['generations']['status']=='partial'
    assert report['normalization']['effects'] and report['streams']['items']


def test_unawaited_partial_generation_is_pending_credit_not_a_closed_flip():
    f=Fixture();k=f.t.Var('k','int32');j=f.t.Var('j','int32')
    a=f.loop('a','a',k,0,2,[f.op('a','tl.mbarrier_arrive','a',(0,1),slot=0)])
    b=f.loop('b','b',j,0,1,[f.op('b','tl.mbarrier_arrive','b',(1,2),slot=0)])
    plan=analyze_ws_scope(f.scope([a,b],[('bar',(2,))]))
    assert not plan.diagnostics and len(plan.flips)==1
    generation=plan.barrier_result.generations[0]
    assert generation.closed_generations.count==1
    tail,=generation.pending_effects
    assert tail.occurrence.event.event_id=='a' and tail.rank.first==1
    assert tail.occurrence.coordinates.first==1
    incoming=[r for r in plan.protocol_relations if r.reason=='arrival_contribution']
    assert all(r.target_coordinates.first==0 and r.target_coordinates.count==1 for r in incoming)
    assert all(r.source_coordinates.first==0 and r.source_coordinates.count==1 for r in incoming)


def test_pending_single_thread_credit_keeps_initially_satisfied_wait():
    f=Fixture()
    a=f.op('a','tl.mbarrier_arrive','p',(0,1),slot=0)
    w=f.op('initial','tl.mbarrier_wait_parity','c',(1,2),slot=0,phase=1)
    plan=analyze_ws_scope(f.scope([a,w],[('bar',(2,))]))
    assert not plan.diagnostics and not plan.flips
    assert len(plan.initial_satisfactions)==1
    generation,=plan.barrier_result.generations
    assert generation.closed_generations.count==0 and len(generation.pending_effects)==1
    assert not plan.protocol_relations


@pytest.mark.parametrize('ranges',[
    ((0,2,2),), ((0,1,2),(1,1,2)), ((-1,1,2),), ((0,1,0),),
])
def test_stream_holes_duplicates_and_invalid_domains_do_not_get_filled(ranges):
    from types import SimpleNamespace
    from tilesight_for_tilelang.semantics.scheduling_plan.ws_dependency.series import Series
    from tilesight_for_tilelang.semantics.scheduling_plan.ws_dependency.domains import DomainPending
    from tilesight_for_tilelang.semantics.scheduling_plan.ws_dependency.barriers.generations import grouping
    stream=SimpleNamespace(cell=(('threadIdx.x',),((0,1),)),
        effects=tuple(SimpleNamespace(rank=Series(*r),weight=1) for r in ranges))
    with pytest.raises(DomainPending,match='ordinals_not_contiguous'):
        grouping((stream,),2,'mbarrier')


def tma_emit(f,prepared,known):
    protocol=f.protocols[-1]
    f.protocols[-1]=replace(protocol,scalars=protocol.scalars+(scalar(f,('annotation/emit_arrive',),1),),
        election=(128,(0,)),arrival_rule='descriptor_bulk_noncontiguous_global' if known else 'bulk_variant_unresolved')
    return prepared


def test_elected_weight_one_is_not_a_single_thread_stream():
    f=Fixture()
    copy=tma_emit(f,f.op('copy','tl.tileop.tma_copy','p',(0,128),slot=0),True)
    wait=f.op('wait','tl.mbarrier_wait_parity','c',(128,256),slot=0,phase=0)
    plan=analyze_ws_scope(f.scope([copy,wait],[('bar',(2,))]))
    assert any(c=='barrier_generation_partition_pending' for _,c in plan.diagnostics)
    assert not plan.flips
    assert any(a.weight==1 and a.kind=='arrival' for a in plan.barrier_result.inventory.effects)


def test_unknown_emit_flag_does_not_become_a_software_arrival():
    f=Fixture()
    copy=tma_emit(f,f.op('copy','tl.tileop.tma_copy','p',(0,128),slot=0),True)
    p=f.protocols[-1]
    f.protocols[-1]=replace(p,scalars=tuple(replace(s,value=None,status='unresolved')
        if s.path==('annotation/emit_arrive',) else s for s in p.scalars))
    wait=f.op('wait','tl.mbarrier_wait_parity','c',(128,256),slot=0,phase=0)
    plan=analyze_ws_scope(f.scope([copy,wait],[('bar',(1,))]))
    assert any(c=='TMA_emit_arrive_unresolved' for _,c in plan.diagnostics)
    assert not plan.flips
    assert not any(e.kind=='arrival' for e in plan.barrier_result.inventory.effects)


def test_unknown_tma_effect_blocks_only_its_own_count_satisfied_barrier():
    f=Fixture()
    a=f.op('known','tl.mbarrier_arrive','p',(0,1),slot=0)
    copy=tma_emit(f,f.op('copy','tl.tileop.tma_copy','p',(0,128),slot=0),False)
    w=f.op('wait','tl.mbarrier_wait_parity','c',(128,256),slot=0,phase=0)
    good=f.op('good','tl.mbarrier_arrive','p',(0,1),slot=0,barrier='other')
    done=f.op('done','tl.mbarrier_wait_parity','c',(128,256),slot=0,phase=0,barrier='other')
    plan=analyze_ws_scope(f.scope([a,copy,w,good,done],[('bar',(1,)),('other',(1,))]))
    assert {flip.storage_ref for flip in plan.flips}=={'other'}
    effect,=[a for a in plan.barrier_result.inventory.effects if a.kind=='transaction_intent']
    assert effect.key==('bar',(0,),'mbarrier') and effect.requirements
    assert next(g for g in plan.barrier_result.generations if g.key[0]=='bar').requirements
    assert not any(r.reason=='transaction_completion' and r.source=='copy' for r in plan.protocol_relations)


def test_unresolved_event_partition_cannot_hide_an_additional_tma_effect():
    f=Fixture()
    known=f.op('known','tl.mbarrier_arrive','p',(0,1),slot=0)
    copy=tma_emit(f,f.op('copy','tl.tileop.tma_copy','p',(0,128),slot=0),False)
    f.protocols[-1]=replace(f.protocols[-1],election=())
    wait=f.op('wait','tl.mbarrier_wait_parity','c',(128,256),slot=0,phase=0)
    plan=analyze_ws_scope(f.scope([known,copy,wait],[('bar',(1,))]))
    assert any(e.endpoint_ref=='copy' and e.disposition=='unresolved' for e in plan.events)
    assert not plan.flips
    assert any(r.storage=='bar' and r.slot==(0,) and r.reason=='protocol_event_unresolved:tma_copy'
               for r in plan.barrier_result.inventory.requirements)


def test_multiple_unresolved_targets_retain_requirements_for_each_storage():
    f=Fixture()
    a=f.op('a','tl.mbarrier_arrive','p',(0,1),slot=0)
    b=f.op('b','tl.mbarrier_arrive','p',(0,1),slot=0,barrier='other')
    unknown=f.op('unknown','tl.tileop.tma_copy','p',(0,1),slot=0)
    p=f.protocols[-1];path,address=p.addresses[0]
    f.protocols[-1]=replace(p,addresses=(p.addresses[0],(('second',),replace(address,storage_ref='other'))))
    plan=analyze_ws_scope(f.scope([a,b,unknown],[('bar',(1,)),('other',(1,))]))
    assert not plan.flips
    assert {r.storage for r in plan.barrier_result.inventory.requirements}=={'bar','other'}


def test_named_reuse_preserves_one_identity_and_reports_partition_ambiguity():
    f=Fixture();k=f.t.Var('k','int32')
    def sync(name,role,bounds):
        op=f.op(name,'tirx.tvm_storage_sync',role,bounds)
        f.protocols[-1]=replace(f.protocols[-1],scalars=(scalar(f,('arg:1',),3),scalar(f,('arg:2',),128)))
        return op
    prime=sync('prime','all',(0,256))
    consumer=f.loop('c','c',k,0,8,[sync('sync','c',(128,256))])
    plan=analyze_ws_scope(f.scope([prime,consumer]))
    assert any(c=='barrier_generation_partition_pending' for _,c in plan.diagnostics)
    assert not plan.flips
    keys={e.key for e in plan.barrier_result.inventory.effects}
    assert len(keys)==1 and next(iter(keys))[1:]==((3,),'named')
    assert plan.barrier_result.streams
