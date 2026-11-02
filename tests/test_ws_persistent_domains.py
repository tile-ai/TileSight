"""Finite task counting is separate from work, participants and barrier credit."""
from types import SimpleNamespace as NS
import pytest
from conftest import needs_tilelang
from tilesight_for_tilelang.semantics.scheduling_plan.ws.persistent.contracts import (
    TaskAxis, RoleTask, PersistentCandidate)
from tilesight_for_tilelang.semantics.scheduling_plan.ws.persistent.domains import prepare_domains

pytestmark=needs_tilelang


def prepare(axes, extent, *, guards=(), threads=(), limit=4096):
    role=RoleTask('r','source-r',tuple(axes),'inner',(9,),(),tuple(guards))
    c=PersistentCandidate('candidate','group',(role,),(0,))
    n=NS(occurrence=(9,),loop=NS(minimum=NS(value=0),extent=NS(value=extent)),
        context=NS(axes=tuple(NS(variable=x,execution='thread') for x in threads)))
    result,=prepare_domains((c,),(n,),enumeration_limit=limit)
    return result.domains[0]


def axis(var,minimum,extent,index=0):
    return TaskAxis((index,),str(index),None,var,minimum,extent)


def test_causal_pair_uses_integer_counts_and_exact_rational_mean():
    from tilelang import tvm
    t=tvm.tirx; w=t.Var('w','int32'); s=t.Var('sub','int32')
    d=prepare((axis(w,0,4),axis(s,0,2,1)),w+s*(63-2*w)+1)
    assert d.status=='complete' and d.active_task_count==8
    assert [i.inner_extent for i in d.instances]==[1,64,2,63,3,62,4,61]
    assert d.total_inner_rounds==260 and d.inner_round_count_mean==(65,2)
    assert d.inner_count_nonuniform


def test_nested_bounds_use_actual_nonzero_coordinates_and_identity():
    from tilelang import tvm
    t=tvm.tirx; outer=t.Var('i','int32'); inner=t.Var('i','int32')
    d=prepare((axis(outer,2,2),axis(inner,5,outer-1,1)),inner+outer)
    assert [i.coordinates for i in d.instances]==[(2,5),(3,5),(3,6)]
    assert [i.inner_extent for i in d.instances]==[7,8,9]
    assert d.inner_round_count_mean==(8,1)


def test_axis_population_preserves_parent_with_zero_child_iterations():
    from tilelang import tvm
    t=tvm.tirx; w=t.Var('w','int32'); j=t.Var('j','int32')
    d=prepare((axis(w,0,2),axis(j,0,w,1)),1)
    assert [i.coordinates for i in d.instances]==[(1,0)]
    assert [(r.parent_coordinates,r.minimum,r.extent) for r in d.axis_populations]==[((),0,2),((0,),0,0),((1,),0,1)]


def test_false_prefix_skips_unknown_subtask_range_and_inner_extent():
    from tilelang import tvm
    t=tvm.tirx; k=t.Var('k','int32'); j=t.Var('j','int32'); unknown=t.Var('unknown','int32')
    d=prepare((axis(k,0,1),axis(j,0,unknown,1)),unknown,guards=(((),True,'execution',k<0),))
    assert d.status=='complete' and d.active_task_count==0
    assert d.instances[0].status=='inactive_prefix'
    assert d.instances[0].coordinates==(0,)
    assert d.inner_round_count_mean is None
    assert [(r.parent_coordinates,r.status) for r in d.axis_populations]==[((),'active'),((0,),'inactive')]


def test_zero_inner_extent_keeps_task_preparation_and_drain_identity():
    from tilelang import tvm
    k=tvm.tirx.Var('k','int32')
    d=prepare((axis(k,0,2),),k)
    assert d.active_task_count==2 and d.total_inner_rounds==1
    assert d.inner_round_count_mean==(1,2)
    assert d.instances[0].status=='active' and d.instances[0].inner_extent==0


@pytest.mark.parametrize('kind',['runtime','mixed_thread'])
def test_unknown_task_selection_does_not_publish_partial_mean(kind):
    from tilelang import tvm
    t=tvm.tirx; k=t.Var('k','int32'); tx=t.Var('tx','int32'); runtime=t.Var('data','int32')
    predicate=k<tx if kind=='mixed_thread' else runtime>0
    d=prepare((axis(k,0,2),),64,guards=(((),True,'participant' if kind=='mixed_thread' else 'execution',predicate),),threads=(tx,))
    assert d.status=='partial' and d.inner_round_count_mean is None
    assert d.total_inner_rounds is None and d.active_task_count is None


def test_pure_thread_guard_does_not_change_task_counts():
    from tilelang import tvm
    t=tvm.tirx; k=t.Var('k','int32'); tx=t.Var('tx','int32')
    d=prepare((axis(k,0,8),),64,guards=(((),True,'participant',tx<128),),threads=(tx,))
    assert d.total_inner_rounds==512 and d.inner_round_count_mean==(64,1)


def test_budget_does_not_report_average_of_a_prefix():
    from tilelang import tvm
    k=tvm.tirx.Var('k','int32')
    d=prepare((axis(k,0,8),),k+1,limit=3)
    assert len([i for i in d.instances if i.status=='active'])==3
    assert d.status=='partial' and d.inner_round_count_mean is None
    assert d.instances[-1].reasons==('task_enumeration_budget',)


@pytest.mark.parametrize('source',['load','unknown_call'])
def test_thread_indexed_runtime_value_is_not_a_pure_participant_guard(source):
    from tilelang import tvm
    t=tvm.tirx; k=t.Var('k','int32'); tx=t.Var('tx','int32')
    flags=t.decl_buffer((256,),'int32')
    value=flags[tx] if source=='load' else t.call_extern('int32','runtime_flag',tx)
    d=prepare((axis(k,0,2),),64,guards=(((),True,'participant',value>0),),threads=(tx,))
    assert d.status=='partial' and d.inner_round_count_mean is None
