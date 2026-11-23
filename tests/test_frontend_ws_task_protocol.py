"""Source task proofs may only be rebased at serialized finite boundaries."""
from copy import deepcopy
from types import SimpleNamespace as NS
import pytest

from tilesight_for_tilelang.frontend.contracts import Fact
from tilesight_for_tilelang.frontend.dependency.ws.task_protocol import project_channel


def fixture(source_point=0, target_point=None, distance=-1, tasks=7):
    events = {e: NS(actor=a) for e, a in [('publish','p'),('wait','c'),('core','c')]}
    p = NS(events=events, event_placements={
        'publish': dict(loop_refs=('producer_k',),source_ordinal=1),
        'wait': dict(loop_refs=() if target_point is None else ('consumer_k',),source_ordinal=5),
        'core': dict(loop_refs=('consumer_k',),source_ordinal=3)},
        loops={r:dict(axis=dict(lower=Fact.known(lo),extent=Fact.known(n)),event_refs=es)
            for r,lo,n,es in [('producer_k',0,4,['publish']),('consumer_k',1,3,['core'])]},
        loop_selection=dict(candidate_loop_refs=('producer_k','consumer_k')))
    f=NS(actor_overlap=lambda a,b:a.actor==b.actor)
    spec=dict(task_loop_refs=('producer_task','consumer_task'),
        axes={r:dict(lower=Fact.known(0)) for r in ('producer_task','consumer_task')})
    source_task=max(0,-distance); target_task=max(0,distance)
    coords=lambda i:dict(kind='iteration',first=i,step=1,count=tasks-abs(distance))
    row=dict(source='publish',target='wait',source_loop_ref='producer_task',
        target_loop_ref='consumer_task',source_coordinates=coords(source_task),
        target_coordinates=coords(target_task),source_inner_bindings=(('producer_k',source_point),),
        target_inner_bindings=() if target_point is None else (('consumer_k',target_point),),
        generations=dict(first=4*source_task,step=4,count=tasks-abs(distance)),
        storage_ref='ready',slot=0,reason='barrier_arrival',source_event='done',target_event='start')
    streams=[dict(event_ref='publish',loop_ref='producer_k',inner_bindings=(),
        first=source_point,step=1,count=1,storage_ref='ready',slot=0,action='arrive'),
        dict(event_ref='wait',loop_ref=None if target_point is None else 'consumer_k',
        inner_bindings=(),first=target_point or 0,step=1,count=1,
        storage_ref='ready',slot=0,action='wait')]
    return f,p,spec,dict(streams=streams),dict(relations=[row]),dict(storage_ref='ready',slot=0)


@pytest.mark.parametrize('tasks',[2,7,8192])
def test_future_task_prefetch_keeps_source_coordinates_and_one_model_event(tasks):
    args=fixture(tasks=tasks)
    before=deepcopy(args[3:])
    result=project_channel(*args)
    assert result is not None
    edge,=result['relations']
    assert edge['source_coordinates']==dict(kind='iteration',first=0,step=1,count=1)
    assert edge['target_coordinates']==dict(kind='once',first=0,step=1,count=1)
    assert edge['assumptions']==('persistent_finite_task_boundary_serialized',)
    proof,=result['projection']
    assert proof['task_distance']==-1
    assert proof['source_task_coordinates']['first']==1
    assert proof['target_task_coordinates']['first']==0
    assert proof['source_generations']['count']==tasks-1
    assert args[3:]==before


@pytest.mark.parametrize('changes',[
    dict(source_point=1),dict(target_point=2),dict(distance=-2)])
def test_future_task_core_or_nonadjacent_edge_is_not_silently_folded(changes):
    assert project_channel(*fixture(**changes)) is None


def test_forward_task_relation_is_recorded_as_serial_entry_not_intra_task_edge():
    result=project_channel(*fixture(distance=1))
    assert result['relations']==()
    carry,=result['carried']
    assert carry['task_distance']==1
    assert carry['resolution']=='serial_task_exit_before_next_entry'


def test_missing_modeled_wait_occurrence_prevents_channel_projection():
    args=fixture()
    args[3]['streams'].append(dict(args[3]['streams'][-1],event_ref='uncovered_wait'))
    assert project_channel(*args) is None


def test_missing_source_variant_is_not_replaced_by_another_slot():
    args=fixture()
    args[3]['streams'][0]['slot']=1
    assert project_channel(*args) is None


def test_task_distance_is_relative_to_each_source_axis_lower_bound():
    args=fixture()
    args[2]['axes']['producer_task']['lower']=Fact.known(10)
    args[2]['axes']['consumer_task']['lower']=Fact.known(20)
    args[4]['relations'][0]['source_coordinates']['first']+=10
    args[4]['relations'][0]['target_coordinates']['first']+=20
    result=project_channel(*args)
    assert result['projection'][0]['task_distance']==-1


def test_repeated_average_task_rebases_only_future_finite_source_slot():
    args=fixture()
    # Odd task lengths put the next task's first publish in the opposite slot.
    # The model still owns one prefix operation, not another task's workload.
    args[3]['streams'][0]['slot']=1
    result=project_channel(*args,repeated_model=True)
    assert result is not None
    proof,=result['projection']
    assert proof['resource_frame_rebased'] is True
    assert proof['source']['resource_frame']==('ready',1)
    assert proof['target']['resource_frame']==('ready',0)
    assert result['relations'][0]['assumptions']==('persistent_finite_task_boundary_serialized',)
    assert len(result['relations'])==1


@pytest.mark.parametrize('changes',[dict(source_point=1),dict(target_point=2),dict(distance=0)])
def test_model_slot_rebase_does_not_relax_core_or_same_task_matching(changes):
    args=fixture(**changes)
    args[3]['streams'][0]['slot']=1
    assert project_channel(*args,repeated_model=True) is None


def test_model_slot_rebase_requires_same_storage_operation_and_coordinate():
    for field,value in [('storage_ref','other'),('event_ref','other'),('first',1)]:
        args=fixture()
        args[3]['streams'][0][field]=value
        assert project_channel(*args,repeated_model=True) is None
