"""P2 consumes prepared tasks together, without resetting protocol generations."""
from dataclasses import replace
import pytest
from conftest import needs_tilelang
from test_ws_protocol_solver import Fixture
from tilesight_for_tilelang.semantics.scheduling_plan.ws.persistent.contracts import ExactTaskView
from tilesight_for_tilelang.semantics.scheduling_plan.ws_dependency.analysis import analyze_ws_scope
from tilesight_for_tilelang.semantics.scheduling_plan.ws_dependency.reporting import ws_dependency_report

pytestmark=needs_tilelang


def tasks(reset=False):
    f=Fixture();nodes=[]
    for role,bounds in [('producer',(0,1)),('consumer',(1,2))]:
        offset=0
        for task,count in enumerate((3,2)):
            k=f.t.Var(role+str(task),'int32')
            name=role+str(task)
            op=f.op(name,'tl.mbarrier_arrive' if role=='producer' else 'tl.mbarrier_wait_parity',
                role,bounds,slot=0,phase=None if role=='producer' else (k+(0 if reset else offset))%2)
            nodes.append(f.loop(name+'loop',role,k,0,count,[op]));offset+=count
    return f.scope(nodes,[('bar',(1,))])


def test_task_view_is_consumed_and_second_task_continues_generation():
    normalized=tasks();original=Fixture().scope([])
    view=ExactTaskView('prepared',normalized)
    plan=analyze_ws_scope(replace(original,persistent_normalization=view))
    assert plan.prepared is normalized and plan.persistent_normalization is view
    assert not plan.diagnostics and plan.backend_readiness=='ready_for_ws_projection'
    generation,=plan.barrier_result.generations
    assert generation.closed_generations.count==5
    second=[a for s in plan.barrier_result.streams for a in s.effects
            if a.occurrence.event.event_id in ('producer1','consumer1')]
    assert second and all(a.rank.first>=3 for a in second)
    assert ws_dependency_report(plan)['persistent_preparation']['consumed']=='exact_task_scope'
    assert not original.operations


def test_reset_phase_in_second_task_is_detected():
    normalized=tasks(reset=True);original=Fixture().scope([])
    plan=analyze_ws_scope(replace(original,persistent_normalization=ExactTaskView('prepared',normalized)))
    assert any(code=='barrier_wait_phase_disagrees_with_generation' for _,code in plan.diagnostics)


def test_partial_preparation_keeps_source_inventory_and_local_gap():
    original=tasks();view=ExactTaskView('partial',diagnostics=(('missing_task_domain',),))
    original=replace(original,persistent_normalization=view)
    plan=analyze_ws_scope(original)
    assert plan.prepared is original and len(plan.endpoints)==4
    assert ('scope','persistent_task_preparation_pending') in plan.diagnostics
    assert ws_dependency_report(plan)['persistent_preparation']['diagnostics']
