"""Counts from the original P1 scope, with fixed CTA and no selected task."""
from dataclasses import replace
from types import SimpleNamespace as NS
import pytest
from conftest import needs_tilelang
from tilesight_for_tilelang.semantics.workload.ws_counts.analysis import build_count_table, summarize
from tilesight_for_tilelang.semantics.workload.ws_counts.contracts import TaskCount


def test_empty_zero_and_unknown_are_different():
    assert summarize(()) == ((0,1),None,False)
    assert summarize((TaskCount((0,),0,(0,1)),)) == ((0,1),(0,1),False)
    assert summarize((TaskCount((0,),0,(0,1)),TaskCount((1,),None,None))) == (None,None,None)
    assert summarize(tuple(TaskCount((k,),n,(n,1)) for k,n in enumerate((1,64,2,63,3,62,4,61)))) == ((260,1),(65,2),True)


@pytest.mark.parametrize('mean,total,unit,expected,issue',[
    ((3,2),(9,2),2.,3.,None), ((0,1),(0,1),2.,0.,None),
    (None,(0,1),2.,None,'empty_task_population'),
    ((3,2),(9,2),None,None,'fixed_unit_work_unresolved')])
def test_numeric_binding_preserves_metadata_zero_unknown_and_assumptions(mean,total,unit,expected,issue):
    from tilesight_for_tilelang.semantics.workload.ws_counts.binding import bind_fixed_work
    from tilesight_for_tilelang.semantics.model_facts import Quantity
    sample=TaskCount((0,),1,(1,1),assumptions=(('possible_declared_value_work',()),))
    counts=NS(operation_ref='op',mean_count=mean,total_count=total,issues=(),samples=(sample,))
    q=Quantity('read_bytes','bytes',unit,'declared','smem','buffer')
    result=bind_fixed_work(counts,(q,))
    assert result.quantities==(replace(q,value=expected),)
    assert result.assumptions==(((0,),sample.assumptions),)
    assert (issue in result.issues) if issue else not result.issues


def fixture(*, counts=(1,2,3), weight=(1,1), predicate=False, canceled=False, unknown=False):
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.scheduling_plan.ws.contracts import (
        WSPreparedScope, PreparedOperation, PreparedNode, RoleLoop)
    from tilesight_for_tilelang.semantics.scheduling_plan.ws.persistent.contracts import (
        TaskAxis, RoleTask, PersistentCandidate, TaskDomain, TaskInstance, TaskAxisPopulation, TaskRegion)
    t=tvm.tirx;k=t.Var('k','int32');n=t.Var('n','int32');bx=t.Var('bx','int32')
    axis=TaskAxis(('k',),'task',None,k,0,len(counts))
    role=RoleTask('actor','a',(axis,),'inner',('k','n'),(
        TaskRegion(('k','prefix'),'operation','prefix',('prefix',)),
        TaskRegion(('k','n','body'),'operation','body',('body',)),
        TaskRegion(('k','suffix'),'operation','suffix',('suffix',))),())
    domain=TaskDomain('actor',(('k',),),tuple(TaskInstance((i,),'active',0,c) for i,c in enumerate(counts)),
        'complete',len(counts),sum(counts),None,True,4096,(TaskAxisPopulation(('k',),(),0,len(counts)),))
    candidate=PersistentCandidate('c','g',(role,),(),domains=(domain,))
    pred=((n>0,True,'execution',None),) if predicate else ()
    if unknown: pred=((t.Var('runtime','int32')>0,True,'execution',None),)
    def op(name,where):
        return PreparedOperation(name,name,'node','actor','active',(),weight,None,None,
            NS(occurrence=where),NS(context=NS(axes=())),pred if name=='body' else ())
    ops=(op('prefix',('k','prefix')),op('body',('k','n','body')),op('suffix',('k','suffix')))
    loop=RoleLoop('inner','actor',('k','n'),NS(variable=n),None,None,
        effective_minimum=0,effective_extent=k-k+counts[0] if canceled else k+bx+1)
    node=lambda name,refs: PreparedNode(name,'operation',(),operations=refs)
    inner=PreparedNode('inner','role_loop',('k','n'),children=(('body',node('body',('body',))),),loop_ref='inner')
    root=PreparedNode('root','sequence',(),children=(('p',node('p',('prefix',))),('l',inner),('s',node('s',('suffix',)))))
    scope=WSPreparedScope('ws','ws','boundary',root,(),(loop,),ops,(),(),persistent_candidates=(candidate,))
    def source(o):
        return NS(source_id=o.source_operation_id,issues=(),activation='active',
            fact=NS(quantities=(NS(metric='flops',unit='flops',basis='declared',memory_scope=None,buffer_ref=None),)),formulas=(2.,))
    return scope,NS(operations=tuple(source(o) for o in ops)),{bx:0},k,n


@needs_tilelang
def test_original_p1_counts_vary_but_prefix_stays_one_and_cta_is_fixed():
    scope,work,common,k,n=fixture()
    before=tuple(scope.operations)
    table=build_count_table(scope,work,common)
    assert table.status=='complete'
    p,b,s=table.operations
    assert [x.invocations for x in b.samples]==[1,2,3]
    assert b.task_dependent is True and b.mean_count==(2,1)
    assert p.mean_count==s.mean_count==(1,1)
    assert b.total_count==(6,1) and b.nonuniform
    assert scope.operations==before and scope.loops[0].header.variable.same_as(n)
    assert len(table.operations)==len(scope.operations)


@needs_tilelang
def test_no_actual_task_coverage_requirement_and_weights_apply_once():
    scope,work,common,_,_=fixture(predicate=True,weight=(3,2))
    table=build_count_table(scope,work,common)
    assert table.status=='complete'
    body=table.operations[1]
    assert [x.invocations for x in body.samples]==[0,1,2]
    assert body.total_count==(9,2) and body.mean_count==(3,2)
    from tilesight_for_tilelang.semantics.workload.ws_counts.binding import bind_fixed_work
    from tilesight_for_tilelang.semantics.model_facts import Quantity
    result=bind_fixed_work(body,(Quantity('flops','flops',2.,'declared',None,None),))
    assert result.quantities[0].value==3 and not result.issues


@needs_tilelang
def test_simplification_cancels_outer_coordinate_before_classification():
    scope,work,common,_,_=fixture(counts=(4,4,4),canceled=True)
    body=build_count_table(scope,work,common).operations[1]
    assert body.task_dependent is False and body.nonuniform is False and body.mean_count==(4,1)


@needs_tilelang
def test_unknown_predicate_retains_every_task_without_partial_mean():
    scope,work,common,_,_=fixture(unknown=True)
    body=build_count_table(scope,work,common).operations[1]
    assert len(body.samples)==3 and body.mean_count is None
    assert 'workload_structural_condition_unresolved' in body.issues


@needs_tilelang
def test_counting_does_not_reinterpret_unit_work_formulas():
    scope,work,common,k,_=fixture()
    work.operations[1].formulas=(k+1,)
    body=build_count_table(scope,work,common).operations[1]
    assert body.mean_count==(2,1) and not body.issues


@needs_tilelang
def test_protocol_only_operations_are_not_averaged():
    scope,work,common,_,_=fixture()
    work.operations[1].fact.quantities=();work.operations[1].formulas=()
    table=build_count_table(scope,work,common)
    assert [o.operation_ref for o in table.operations]==['prefix','suffix']


def test_ws_without_outer_tasks_does_not_enter_averaging():
    table=build_count_table(NS(scope_id='ordinary-ws',persistent_candidates=()),NS())
    assert table.applicability=='not_applicable_no_outer_task'
    assert table.status=='complete' and not table.operations


@needs_tilelang
def test_lazy_value_guard_preserves_conservative_basis_without_blocking():
    from tilelang import tvm
    scope,work,common,_,_=fixture()
    guard=NS(kind='lazy_branch',effective_expression=tvm.tirx.Var('value','int32')>0,polarity=True,path=('arg',1))
    scope=replace(scope,operations=(scope.operations[0],replace(scope.operations[1],operand_guards=(guard,)),scope.operations[2]))
    body=build_count_table(scope,work,common).operations[1]
    assert not body.issues and body.mean_count==(2,1)
    assert all(s.assumptions[0][0]=='possible_declared_value_work' for s in body.samples)


@needs_tilelang
def test_unknown_ancestor_is_not_a_known_empty_descendant():
    from unittest.mock import patch
    from tilesight_for_tilelang.semantics.scheduling_plan.ws.template import describe_population
    from tilesight_for_tilelang.semantics.scheduling_plan.ws.template.contracts import OwnerDomain
    scope,work,common,_,_=fixture()
    population=describe_population(scope)
    root,parent=population.owners
    child=OwnerDomain('child',parent.owner_id,(),'actor','child-axis')
    population=replace(population,owners=(root,replace(parent,coordinates=()),child),
        components=tuple(replace(c,owner_ref='child') for c in population.components),
        issues=((parent.owner_id,'task_axis_population_incomplete'),))
    with patch('tilesight_for_tilelang.semantics.workload.ws_counts.analysis.describe_population',return_value=population):
        table=build_count_table(scope,work,common)
    assert all(r.total_count is None and r.mean_count is None for r in table.operations)
    assert all('task_count_owner_unresolved' in r.issues for r in table.operations)
