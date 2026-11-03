"""Output-only binding: ownership, work conservation and unchanged P2 semantics."""
from dataclasses import fields, replace
from types import SimpleNamespace as NS
import pytest
from tilesight_for_tilelang.semantics.model_facts import Quantity, Operation, Access
from tilesight_for_tilelang.semantics.scheduling_plan.ws_dependency.contracts import WSDependencyPlan, EventDomain
from tilesight_for_tilelang.semantics.scheduling_plan.ws_dependency.series import Series
from tilesight_for_tilelang.semantics.workload.ws_ledger.contracts import WorkLedger, WorkRow
from tilesight_for_tilelang.semantics.workload.ws_counts.contracts import CountTable, OperationCounts, TaskCount
from tilesight_for_tilelang.semantics.workload.ws_counts.means import prepare_average_work
from tilesight_for_tilelang.semantics.ws_projection.binding import attach_workload, replace_quantities, replace_workloads, ScheduledMeasure


def fixture(unknown=False):
    q=Quantity('read_bytes','bytes',None,'declared','smem','S')
    scope=NS(scope_id='ws',persistent_normalization=NS(status='prepared',operation_instances=(
        ('task0','original','source',(('k',0),)),
        ('task1','original','source',(('k',1),)))))
    members=tuple(WorkRow('task'+str(i),'source','actor','body',('k',),(i,),'n'+str(i),n,
        (n*3,2),(3,2),(replace(q,value=n*15.),),(replace(q,value=15.),),False)
        for i,n in enumerate((2,4)))
    ledger=WorkLedger('ws',members)
    samples=tuple(TaskCount((i,),None if unknown else n,None if unknown else (n*3,2),
        ('workload_structural_condition_unresolved',) if unknown else (),
        assumptions=(('possible_declared_value_work',()),)) for i,n in enumerate((2,4)))
    count=OperationCounts('original','source','actor','owner','body',(),('k',),'n','f(k)',True,
        samples,None if unknown else (9,1),None if unknown else (9,2),None if unknown else True,
        ('workload_structural_condition_unresolved',) if unknown else ())
    counts=CountTable('ws',(count,))
    events=tuple(NS(event_id='event'+str(i)+str(j),endpoint_ref='task'+str(i),
        source=NS(work_ownership='local',source_work_ref='source'),
        partition_kind='per_thread',participation_fraction=f) for i in range(2) for j,f in enumerate(((1,4),(3,4))))
    domains=tuple(EventDomain(e.event_id,'n'+str(i//2),(Series(0,1,(2,4)[i//2]),),'resolved') for i,e in enumerate(events))
    plan=WSDependencyPlan('ws',NS(diagnostics=()),relations=('launch',),protocol_relations=('handoff',),
        flips=(NS(event_id='flip'),),events=events,event_domains=domains)
    return scope,counts,ledger,plan


def test_existing_numeric_facts_resolve_counts_without_expression_or_dependency_parser():
    scope,counts,ledger,_=fixture(unknown=True)
    mean=prepare_average_work(scope,counts,ledger)
    assert mean.status=='complete' and mean.enabled
    row,=mean.operations
    assert row.mean_count==(9,2) and row.quantities[0].value==45 and row.total_quantities[0].value==90
    assert mean.counts.status=='complete'
    assert [s.invocations for s in mean.counts.operations[0].samples]==[2,4]
    assert all(s.assumptions[0][0]=='possible_declared_value_work' for s in mean.counts.operations[0].samples)
    assert counts.operations[0].mean_count is None  # immutable side input


def test_output_binding_preserves_all_semantic_fields_and_maps_shards_once():
    scope,counts,ledger,plan=fixture()
    mean=prepare_average_work(scope,counts,ledger)
    bound=attach_workload(plan,scope,ledger,mean)
    for field in fields(plan):
        if field.name!='workload_binding':
            assert getattr(bound,field.name) is getattr(plan,field.name)
    binding=bound.workload_binding
    assert binding.original.status=='complete'
    assert binding.links[0].endpoint_refs==('task0','task1')
    assert len(binding.links[0].event_refs)==4 and len(binding.average.operations)==1
    assert binding.links[0].owner_task_coordinates==((0,),(1,))
    assert [(target.endpoint_ref,target.owner_task_coordinates,target.phase)
            for target in binding.links[0].targets]==[
                ('task0',(0,), 'body'),('task1',(1,), 'body')]
    assert sum(e.total_quantities[0].value for e in binding.original.events)==90


def test_per_task_mean_replacement_conserves_work_and_does_not_repeat_cap16():
    scope,counts,ledger,_=fixture()
    mean=prepare_average_work(scope,counts,ledger).operations[0]
    op=Operation('template','source','actor','copy','copy','float16',
        (Quantity('read_bytes','bytes',999.,'declared','smem','S'),),
        (Access('S','smem','read','float16',(128,),(0,),(128,)),),multiplicity=(3,2))
    bound=[replace_quantities(op,mean,ScheduledMeasure('original','owner',(3,1),fraction))
           for fraction in ((1,4),(3,4))]
    assert [o.quantities[0].value for o in bound]==[3.75,11.25]
    assert sum(o.quantities[0].value*3 for o in bound)==45
    assert all(o.accesses is op.accesses and o.multiplicity==op.multiplicity and o.actor==op.actor for o in bound)
    assert replace_quantities(op) is op
    with pytest.raises(ValueError,match='domain'):
        replace_quantities(op,mean,ScheduledMeasure('original','owner',(6,1),domain='whole_program'))


@pytest.mark.parametrize('mode,expected',[
    ('mismatch','prepared_work_count_disagrees'),('missing','prepared_work_count_missing'),
    ('wrong_actor','prepared_work_identity_mismatch')])
def test_count_join_does_not_hide_mismatch_missing_task_or_foreign_actor(mode,expected):
    scope,counts,ledger,_=fixture(unknown=mode!='mismatch')
    if mode=='mismatch':
        ledger=replace(ledger,rows=(replace(ledger.rows[0],invocation_count=3),ledger.rows[1]))
    elif mode=='missing':ledger=replace(ledger,rows=(ledger.rows[0],))
    else:ledger=replace(ledger,rows=(replace(ledger.rows[0],role_ref='other'),ledger.rows[1]))
    mean=prepare_average_work(scope,counts,ledger)
    assert mean.status=='partial' and expected in mean.operations[0].issues
    assert all(q.value is None for q in mean.operations[0].quantities)


def test_outer_owner_zero_tasks_and_zero_work_are_not_confused():
    scope,counts,ledger,_=fixture()
    # A prefix has two owning tasks even if a child performs six iterations.
    prefix=replace(counts.operations[0],phase='prefix',samples=(TaskCount((0,),1,(1,1)),TaskCount((1,),1,(1,1))),
        total_count=(2,1),mean_count=(1,1))
    rows=tuple(replace(r,phase='prefix',loop_ref=None,invocation_count=1,represented_count=(1,1),multiplicity=(1,1),
        total_quantities=(replace(r.total_quantities[0],value=10.),)) for r in ledger.rows)
    average=prepare_average_work(scope,replace(counts,operations=(prefix,)),replace(ledger,rows=rows))
    assert average.operations[0].owner_tasks==2 and average.operations[0].quantities[0].value==10
    op=Operation('x','source','actor','copy','copy','float16')
    mean=average.operations[0]
    bad=replace_quantities(op,mean,ScheduledMeasure('original','owner',(0,1)))
    assert 'positive_average_work_without_scheduled_invocation' in bad.issues
    assert bad.quantities[0].value is None
    zero=replace(mean,quantities=(replace(mean.quantities[0],value=0.),))
    assert replace_quantities(op,zero,ScheduledMeasure('original','owner',(0,1))).quantities[0].value==0


def test_no_outer_tasks_reuses_original_work_without_average_rows():
    scope,counts,ledger,plan=fixture()
    counts=replace(counts,operations=(),applicability='not_applicable_no_outer_task')
    average=prepare_average_work(scope,counts,ledger)
    assert not average.enabled and not average.operations
    binding=attach_workload(plan,scope,ledger,average).workload_binding
    assert binding.original.status=='complete' and not binding.links


def test_duplicate_prepared_instances_cannot_inflate_mean():
    scope,counts,ledger,_=fixture(unknown=True)
    with pytest.raises(ValueError,match='duplicate prepared'):
        prepare_average_work(scope,counts,replace(ledger,rows=(*ledger.rows,ledger.rows[0])))


def test_upstream_and_unmapped_local_rows_remain_visible():
    scope,counts,ledger,_=fixture()
    ledger=replace(ledger,issues=(('input','missing_mapping'),),
        rows=(*ledger.rows,replace(ledger.rows[0],instance_id='unmapped')))
    mean=prepare_average_work(scope,counts,ledger)
    assert mean.status=='partial'
    assert ('input','missing_mapping') in mean.issues
    assert ('unmapped','prepared_work_identity_missing') in mean.issues


def test_unknown_owner_does_not_become_empty_after_join():
    scope,counts,ledger,_=fixture()
    count=replace(counts.operations[0],samples=(),total_count=None,mean_count=None,nonuniform=None,
        issues=('task_count_owner_unresolved',))
    mean=prepare_average_work(scope,replace(counts,operations=(count,)),replace(ledger,rows=()))
    result=mean.counts.operations[0]
    assert result.total_count is result.mean_count is result.nonuniform is None
    assert mean.status=='partial'


def test_complete_replacement_table_checks_shard_budget_and_keeps_provenance():
    scope,counts,ledger,_=fixture()
    average=prepare_average_work(scope,counts,ledger).operations[0]
    ops=tuple(Operation(n,'source','actor','copy','copy','float16') for n in ('a','b'))
    targets={n:ScheduledMeasure('original','owner',(3,1),(1,2)) for n in ('a','b')}
    result=replace_workloads(ops,(average,),targets)
    assert sum(o.quantities[0].value*3 for o in result)==45
    assert all(dict(o.attributes)['ws_average_binding'] for o in result)
    targets['a']=replace(targets['a'],allocation_fraction=(1,1))
    with pytest.raises(ValueError,match='conserve'):
        replace_workloads(ops,(average,),targets)
