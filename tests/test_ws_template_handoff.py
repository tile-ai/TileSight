"""Owner repetition and work conservation before production route migration."""
from dataclasses import replace
from types import SimpleNamespace as NS
import pytest

from tilesight_for_tilelang.semantics.scheduling_plan.ws.template.contracts import OwnerDomain, Component, Population
from tilesight_for_tilelang.semantics.scheduling_plan.ws.template import describe_population, plan_repetition, bind_repetition
from tilesight_for_tilelang.semantics.workload.ws_ledger.averaging import allocate_average
from tilesight_for_tilelang.semantics.model_facts import Quantity, Operation
from tilesight_for_tilelang.semantics.scheduling_plan.composition.program_table.contracts import Region, Pipeline, ProgramTable


def nested():
    return Population('ws', (
        OwnerDomain('root', None, ((),)),
        OwnerDomain('outer', 'root', tuple((i,) for i in range(4))),
        OwnerDomain('leaf', 'outer', tuple((i,j) for i in range(4) for j in range(2)))), (
        Component('setup','s','a','setup','root'),
        Component('prefix','p','a','prefix','outer'),
        Component('body','b','a','body','leaf'),
        Component('suffix','e','a','suffix','outer')))


def quantity(value):
    return Quantity('read_bytes','bytes',value,'declared','shared','buffer-A')


def test_nested_repetition_counts_and_operation_means_do_not_duplicate_prefix():
    population = nested(); plan = plan_repetition(population)
    assert plan.status == 'complete'
    assert [(o.local_count, o.execution_count) for o in plan.owners] == [(1,1),(4,4),(2,8)]
    totals, counts = (10,80,1040,40), (1,1,64,1)
    allocated = [allocate_average(c,(quantity(w),),plan,r) for c,w,r in zip(population.components,totals,counts)]
    assert all(a.status == 'complete' for a in allocated)
    assert [a.invocation_quantities[0].value for a in allocated] == [10,20,2.03125,10]
    assert [a.reconstructed_totals[0].value for a in allocated] == list(totals)
    assert all(replace(a.invocation_quantities[0],value=None) == replace(quantity(0),value=None) for a in allocated)


def test_common_region_binding_consumes_the_repeat_tree_without_ws_branch():
    from tilesight_for_tilelang.semantics.program_binding.regions import bind_regions
    population = nested(); plan = plan_repetition(population)
    body = lambda name: Region(name+':region','pipeline',pipeline=name)
    root = bind_repetition(plan,'root',before={'root':(body('setup'),),'outer':(body('prefix'),),'leaf':(body('body'),)},
        after={'outer':(body('suffix'),)}, ordered_children={'root':('outer',),'outer':('leaf',)})
    pipelines = tuple(Pipeline(c.component_id,(c.component_id,),()) for c in population.components)
    operations = tuple(Operation(c.component_id,c.source_work_ref,'a','scalar','add','float32') for c in population.components)
    table = ProgramTable('test',root,pipelines,operations)
    # Exercise the existing public-region binder; dependency/timing APIs are
    # deliberately unused for this ownership test.
    sight = NS(Actor=lambda actor,ops,sequence: ('actor',tuple(o.op_id for o in ops)),
        Pipeline=lambda actors,**kw: ('pipeline',tuple(i for _,ids in actors for i in ids)),
        Sequence=lambda children,name: ('sequence',children),
        Loop=lambda name,count,child: ('loop',count,child))
    bound = bind_regions(table,sight,{o.instance_id:NS(op_id=o.instance_id,actor='a',reads=(),writes=()) for o in operations})
    counts = {}
    def visit(node, factor=1):
        if node[0]=='pipeline':
            for identity in node[1]: counts[identity]=counts.get(identity,0)+factor
        elif node[0]=='loop': visit(node[2],factor*node[1])
        else:
            for child in node[1]: visit(child,factor)
    visit(bound.body)
    assert counts == dict(setup=1,prefix=4,body=8,suffix=4)


def test_nonrectangular_population_does_not_invent_repetition_count():
    p = nested()
    leaf = replace(p.owners[-1],coordinates=((0,0),(1,0),(1,1),(2,0),(3,0)))
    plan = plan_repetition(replace(p,owners=(*p.owners[:-1],leaf)))
    assert plan.status == 'partial' and plan.owners[-1].execution_count is None
    assert 'task_repetition_mapping_pending' in plan.owners[-1].issues
    row = allocate_average(p.components[2],(quantity(100),),plan,2)
    assert row.invocation_quantities[0].value is None
    with pytest.raises(ValueError,match='incomplete'): bind_repetition(plan,'root')


@pytest.mark.parametrize('value,count,code',[(10,0,'positive_work_without_representative_invocation'),
    (None,2,'source_quantity_unresolved'),(10,None,'representative_invocations_unresolved')])
def test_missing_representative_or_work_is_not_silently_zero(value,count,code):
    p = nested(); row = allocate_average(p.components[2],(quantity(value),),plan_repetition(p),count)
    assert row.status == 'partial' and code in row.issues
    assert row.invocation_quantities[0].value is None


def test_zero_work_in_absent_representative_is_explicit_zero():
    p = nested(); row = allocate_average(p.components[2],(quantity(0),),plan_repetition(p),0)
    assert row.status == 'complete' and row.reconstructed_totals[0].value == 0


def test_no_implicit_sequence_of_sibling_actor_owners():
    p = nested(); plan = plan_repetition(p)
    with pytest.raises(ValueError,match='explicit child composition'): bind_repetition(plan,'root')
    with pytest.raises(ValueError,match='outside selected subtree'):
        bind_repetition(plan,'leaf',before={'root':()})


def test_duplicate_coordinates_and_disconnected_owner_are_invalid_contracts():
    p = nested()
    with pytest.raises(ValueError,match='duplicate owned'):
        plan_repetition(replace(p,owners=(p.owners[0],replace(p.owners[1],coordinates=((0,),(0,))))))
    with pytest.raises(ValueError,match='unreachable'):
        plan_repetition(replace(p,owners=(*p.owners,OwnerDomain('cycle','cycle',()))))


def test_no_task_tree_cloning_and_zero_work_tasks_stay_in_population():
    axis = NS(source_ref='w',occurrence=('w',))
    sub = NS(source_ref='j',occurrence=('w','j'))
    role = NS(role_ref='a',task_axes=(axis,sub),setup_refs=('setup',),finalization_refs=(),
        inner_occurrence=('w','j','k'),regions=(NS(phase='prefix',operation_refs=('prefix',)),NS(phase='body',operation_refs=('body',))))
    rows = tuple(NS(coordinates=(i,j),status='inactive' if (i,j)==(3,1) else 'active') for i in range(4) for j in range(2))
    axis_populations = (NS(axis_occurrence=axis.occurrence,parent_coordinates=(),minimum=0,extent=4,status='active'), *(
        NS(axis_occurrence=sub.occurrence,parent_coordinates=(i,),minimum=0,extent=2,status='active') for i in range(4)))
    domain = NS(role_ref='a',status='complete',instances=rows,axis_populations=axis_populations)
    def op(identity,path):
        return NS(instance_id=identity,source_operation_id=identity,role_ref='a',site=NS(occurrence=path),bindings=())
    ops = (op('setup',('setup',)),op('prefix',('w','prefix')),op('body',('w','j','k','body')))
    scope = NS(scope_id='ws',persistent_candidates=(NS(roles=(role,),domains=(domain,)),),operations=ops)
    population = describe_population(scope)
    assert scope.operations is ops and len(population.components) == 3
    plan = plan_repetition(population)
    assert [o.execution_count for o in plan.owners] == [1,4,8]
    assert population.protocol_entry == 'not_bound' and population.production_route == 'unchanged'
    owners = {o.owner_id:o for o in plan.owners}
    assert [owners[c.owner_ref].execution_count for c in population.components] == [1,4,8]


def test_parent_population_kept_when_child_domain_is_empty():
    from tilesight_for_tilelang.semantics.scheduling_plan.ws.persistent.contracts import TaskAxisPopulation
    a, b = NS(source_ref='w',occurrence=(0,)), NS(source_ref='j',occurrence=(0,1))
    role = NS(role_ref='a',task_axes=(a,b),setup_refs=(),finalization_refs=(),regions=(),inner_occurrence=(0,1,2))
    records = (TaskAxisPopulation((0,),(),0,2),TaskAxisPopulation((0,1),(0,),0,0),TaskAxisPopulation((0,1),(1,),0,1))
    domain = NS(role_ref='a',status='complete',axis_populations=records,instances=(NS(coordinates=(1,0),status='active'),))
    scope = NS(scope_id='s',persistent_candidates=(NS(roles=(role,),domains=(domain,)),),operations=())
    population = describe_population(scope)
    assert population.owners[1].coordinates == ((0,),(1,))
    plan = plan_repetition(population)
    assert plan.owners[1].execution_count == 2
    assert plan.owners[2].execution_count is None  # nonrectangular, not a false uniform count
    domain.axis_populations = ()
    assert describe_population(scope).issues  # old/missing metadata cannot silently pass


def test_explicit_inactive_child_is_empty_not_missing_metadata():
    from tilesight_for_tilelang.semantics.scheduling_plan.ws.persistent.contracts import TaskAxisPopulation
    axes=(NS(source_ref='w',occurrence=(0,)),NS(source_ref='j',occurrence=(0,1)))
    role=NS(role_ref='a',task_axes=axes)
    domain=NS(role_ref='a',status='complete',axis_populations=(TaskAxisPopulation((0,),(),0,2),
        TaskAxisPopulation((0,1),(0,),None,None,'inactive'),TaskAxisPopulation((0,1),(1,),None,None,'inactive')))
    scope=NS(scope_id='s',operations=(),persistent_candidates=(NS(roles=(role,),domains=(domain,)),))
    plan=plan_repetition(describe_population(scope))
    assert plan.status=='complete'
    assert [o.execution_count for o in plan.owners]==[1,2,0]


def test_cap16_instance_identity_retains_representative_index_and_range():
    from tilesight_for_tilelang.semantics.scheduling_plan.contracts import IterationBinding
    bindings = [IterationBinding('serial',(1,),None,3,100,i,16,None) for i in (0,1)]
    ops = tuple(NS(instance_id='op'+str(i),source_operation_id='same',role_ref='a',site=NS(occurrence=(1,)),bindings=(b,))
                for i,b in enumerate(bindings))
    p = describe_population(NS(scope_id='s',persistent_candidates=(),operations=ops))
    x,y = (c.serial_coordinates[0] for c in p.components)
    assert x != y and x.actual_value is y.actual_value is None
    assert (x.kind,x.minimum,x.extent,x.representative_index,x.representative_count)==('representative',3,100,0,16)


def test_nonpersistent_identity_uses_same_contract():
    op = NS(instance_id='op',source_operation_id='src',role_ref='actor',site=NS(occurrence=('body',)),bindings=())
    p = describe_population(NS(scope_id='normal',persistent_candidates=(),operations=(op,)))
    plan = plan_repetition(p)
    row = allocate_average(p.components[0],(quantity(256),),plan,64)
    assert row.execution_count == row.population_count == 1
    assert row.invocation_quantities[0].value == 4


def test_real_ledger_serialization_is_consumed_by_arithmetic_audit():
    from tools.validate_ws_average_contract import audit
    from tilesight_for_tilelang.semantics.workload.ws_ledger.contracts import WorkLedger,WorkRow,SourceTotal
    from tilesight_for_tilelang.semantics.workload.ws_ledger.reporting import ledger_report
    qs=(quantity(16),)
    row=WorkRow('op','src','a','body',(),(),'k',4,(4,1),(1,1),qs,(quantity(4),),False)
    source=SourceTotal('src','a','body',(),((),),('op',),4,(4,1),qs,qs,False,())
    payload=ledger_report((WorkLedger('s',(row,),(source,)),))
    result,=audit(payload,())
    assert result['status']=='complete'
    assert result['allocations'][0]['invocation_quantities'][0]['value']==4
    assert result['protocol_entry']=='not_bound'
