"""Compact output conserves source work and merges relation fragments by domain."""
from types import SimpleNamespace as NS
from unittest.mock import patch
from tilesight_for_tilelang.semantics.model_facts import Operation,Quantity
from tilesight_for_tilelang.semantics.dependency_pass.geometry import Box
from tilesight_for_tilelang.semantics.participant_domains import ParticipantDomain
from tilesight_for_tilelang.semantics.ws_projection.periodic import project_periodic
from tilesight_for_tilelang.semantics.ws_projection.conversion_contracts import (
    EventDisposition,OperationTemplateProjection)
from tilesight_for_tilelang.semantics.ws_projection.template_work import bind_template_work
from tilesight_for_tilelang.semantics.ws_projection.coordinates import CoordinateMap,project_relation
from tilesight_for_tilelang.semantics.scheduling_plan.ws_dependency.contracts import MappedRelation
from tilesight_for_tilelang.semantics.scheduling_plan.ws_dependency.series import Series


def test_slot_work_values_do_not_control_dependency_mapping():
    q=lambda value:Quantity('read_bytes','bytes',value,'collective_invocation')
    ops={e:Operation(e,'same_source','actor','scalar','load','float32',(q(v),))
         for e,v in (('even',10.),('odd',20.))}
    participants=ParticipantDomain(('threadIdx.x',),Box(((0,32),)),True,False)
    events=tuple(NS(event_id=e,endpoint_ref='work',role_ref='r',participants=participants,
        source=NS(node_ref='root',work_ownership='local',source_work_ref='same_source',
                  operation=NS(participants=participants)),
        operation=NS(context=NS(context=NS(axes=())))) for e in ops)
    root=NS(node_id='root',kind='role_loop',loop_ref='k',children=())
    plan=NS(scope_id='scope',rounds=(NS(minimum=0,extent=4,activation='active',source_variable='k',
        role_ref='r',loop_ref='k'),),events=events,prepared=NS(root=root),flips=())
    members=tuple(NS(event_ref=e,coordinates=(Series(i,2,2),)) for i,e in enumerate(ops))
    candidate=NS(families=(NS(loop_ref='k',members=members,dense_domain=True),))
    work=NS(status='complete',events=tuple(NS(event_ref=e,endpoint_ref='work',source_work_ref='same_source',
        ownership='local',coordinates=(Series(i,2,2),),total_quantities=(q(v*2),),issues=())
        for i,(e,v) in enumerate((('even',10.),('odd',20.)))),
        rows=(NS(endpoint_ref='work',ledger_count=4,source_totals=(q(60.),),issues=()),))
    relations=(MappedRelation('even','done','odd','start','k','k',Series(0,2,2),Series(1,2,2),'data'),
               MappedRelation('odd','done','even','start','k','k',Series(1,0,1),Series(2,0,1),'data'))
    projected=tuple(project_relation(r,{'k':CoordinateMap('k','scope')},relation_ref=str(i))
                    for i,r in enumerate(relations))
    with patch('tilesight_for_tilelang.semantics.ws_projection.periodic.bind_event_operations',return_value=ops), \
         patch('tilesight_for_tilelang.semantics.ws_projection.dispatch.selector_events',return_value=()):
        out=project_periodic(plan,candidate,projected,work,None,None)
    assert not out.requirements
    assert out.trip_count==4 and len(out.pipeline.operations)==1
    assert out.operations[0].quantities[0].value==15.
    assert out.pipeline.dependencies[0].distance==1
    assert len(out.pipeline.dependencies)==1
    assert len(out.mapping)==2
    assert out.template_projection.status=='complete'
    assert out.template_projection.control_projection==()
    assert len(out.template_projection.inventory)==2
    assert out.work_projection.status=='complete'
    assert out.relation_projection.status=='complete'
    assert out.assembly_projection.status=='complete'
    assert len(out.template_projection.dispositions)==2
    assert len(out.relation_projection.relations)==2


def test_product_a_requirements_are_not_miswired_into_control_projection():
    operation=Operation('event','source','actor','scalar','add','int32')
    family=NS(loop_ref='k',members=(NS(event_ref='event',coordinates=(Series(1,0,1),)),),
              dense_domain=False)
    from tilesight_for_tilelang.semantics.ws_projection.operation_templates import project_operation_templates
    result=project_operation_templates('scope',(family,),{'event':operation},{'event':'body'},0,2)
    assert result.control_projection==()
    assert result.requirements==( ('event','template_slot_equivalence_pending',
                                    ('domain_count_differs_from_loop',)), )
    assert result.dispositions[0].disposition=='unresolved'


def _split_collective(overlap=False):
    q=lambda value:Quantity('flops','flops',value,'collective_invocation')
    whole=ParticipantDomain(('threadIdx.x',),Box(((0,64),)),True,False)
    cells=(ParticipantDomain(('threadIdx.x',),Box(((0,32),)),True,False),
           ParticipantDomain(('threadIdx.x',),Box(((0,32) if overlap else (32,64),)),True,False))
    operations=tuple(Operation('op'+str(i),'source','actor'+str(i),'gemm','gemm','float32',(q(None),))
                     for i in range(2))
    templates=OperationTemplateProjection(operations,tuple(EventDisposition(
        'event'+str(i),'op'+str(i),'body','operation') for i in range(2)))
    event_work={f'event{i}':NS(event_ref=f'event{i}',endpoint_ref='endpoint',
        source_work_ref='source',ownership='local',coordinates=(Series(0,1,4),),issues=())
        for i in range(2)}
    event_records={f'event{i}':NS(participants=cells[i],source=NS(operation=NS(participants=whole)))
                   for i in range(2)}
    symbolic=NS(rows=(NS(endpoint_ref='endpoint',ledger_count=4,source_totals=(q(128.),),
        issues=('work_partition_not_conservative_per_coordinate',)),))
    return bind_template_work(templates,symbolic,event_work,event_records,4)


def test_product_b_partitions_one_collective_budget_across_exact_actor_cells():
    result=_split_collective()
    assert result.status=='complete'
    assert [op.quantities[0].value for op in result.operations]==[16.,16.]
    assert result.sources[0].operation_shares==( ('op0',(1,2)), ('op1',(1,2)) )
    assert result.sources[0].allocated_quantities[0].value==128.


def test_product_b_rejects_overlapping_actor_cells_instead_of_double_charging():
    result=_split_collective(overlap=True)
    assert result.status=='partial'
    assert 'work_participant_partition_not_conservative_per_coordinate' in result.sources[0].issues
    assert all(op.quantities[0].value is None for op in result.operations)


def test_product_b_reports_dependency_only_share_without_scheduling_its_cost():
    q=lambda value:Quantity('operation_count','operations',value,'scalar_invocation')
    whole=ParticipantDomain(('threadIdx.x',),Box(((0,64),)),True,False)
    cells=tuple(ParticipantDomain(('threadIdx.x',),Box((bounds,)),True,False)
                for bounds in ((0,32),(32,64)))
    operation=Operation('op','source','actor','scalar','add','int32',(q(None),))
    templates=OperationTemplateProjection((operation,),(
        EventDisposition('scheduled','op','body','operation'),
        EventDisposition('control',None,None,'dependency_only_control')))
    event_work={name:NS(event_ref=name,endpoint_ref='endpoint',source_work_ref='source',
        ownership='local',coordinates=(Series(0,1,4),),issues=()) for name in ('scheduled','control')}
    records={name:NS(participants=cells[i],source=NS(operation=NS(participants=whole)))
             for i,name in enumerate(('scheduled','control'))}
    symbolic=NS(rows=(NS(endpoint_ref='endpoint',ledger_count=4,source_totals=(q(64.),),issues=()),))
    result=bind_template_work(templates,symbolic,event_work,records,4)
    assert result.status=='complete' and result.operations[0].quantities[0].value==8.
    assert result.sources[0].disposition=='partially_zero_cost'
    assert result.sources[0].allocated_quantities[0].value==32.
    assert result.sources[0].discarded_quantities[0].value==32.
