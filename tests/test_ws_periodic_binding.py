"""Compact output conserves source work and merges relation fragments by domain."""
from dataclasses import replace
from types import SimpleNamespace as NS
from unittest.mock import patch
from tilesight_for_tilelang.semantics.model_facts import Operation,Quantity
from tilesight_for_tilelang.semantics.dependency_pass.geometry import Box
from tilesight_for_tilelang.semantics.participant_domains import ParticipantDomain
from tilesight_for_tilelang.semantics.ws_projection.periodic import project_periodic
from tilesight_for_tilelang.semantics.ws_projection.conversion_contracts import (
    EventDisposition,OperationTemplateProjection)
from tilesight_for_tilelang.semantics.ws_projection.template_work import bind_template_work
from tilesight_for_tilelang.semantics.ws_projection.binding import (
    WorkLink, WorkTargetLink, WSWorkBinding)
from tilesight_for_tilelang.semantics.ws_projection.coordinates import (
    CoordinateDomain,CoordinateMap,ProjectedRelation,project_relation)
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


def _split_collective(overlap=False, certificate=False, unrelated_gap=False):
    q=lambda value:Quantity('flops','flops',value,'collective_invocation')
    whole=ParticipantDomain(('threadIdx.x',),Box(((0,64),)),True,False)
    cells=(ParticipantDomain(('threadIdx.x',),Box(((0,32),)),True,False),
           ParticipantDomain(('threadIdx.x',),Box(((0,32) if overlap else (32,64),)),True,False))
    operations=tuple(Operation('op'+str(i),'source','actor'+str(i),'gemm','gemm','float32',(q(None),))
                     for i in range(2))
    if certificate:
        operations=tuple(replace(op, attributes=(('m','2'),('n','2'),('k','4'))) for op in operations)
    templates=OperationTemplateProjection(operations,tuple(EventDisposition(
        'event'+str(i),'op'+str(i),'body','operation') for i in range(2)))
    event_work={f'event{i}':NS(event_ref=f'event{i}',endpoint_ref='endpoint',
        source_work_ref='source',ownership='local',coordinates=(Series(0,1,4),),issues=())
        for i in range(2)}
    event_records={f'event{i}':NS(participants=cells[i],source=NS(operation=NS(participants=whole)))
                   for i in range(2)}
    symbolic=NS(rows=(NS(endpoint_ref='endpoint',ledger_count=4,source_totals=(q(128.),),
        issues=('work_partition_not_conservative_per_coordinate',)),))
    if unrelated_gap:
        symbolic.rows += (NS(endpoint_ref='unrelated',ledger_count=4,source_totals=(q(None),),issues=('unrelated_issue',)),)
    return bind_template_work(templates,symbolic,event_work,event_records,4)


def test_product_b_partitions_one_collective_budget_across_exact_actor_cells():
    result=_split_collective()
    assert result.status=='complete'
    assert [op.quantities[0].value for op in result.operations]==[16.,16.]
    assert result.sources[0].operation_shares==( ('op0',(1,2)), ('op1',(1,2)) )
    assert result.sources[0].allocated_quantities[0].value==128.
    assert ('upstream_issue_repair','endpoint','work_partition_not_conservative_per_coordinate',
            'template_source_reallocation',True) in result.audit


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


def _averaged_product(endpoint_values, owner_tasks, *, phase='body', region='body',
                      symbolic_issues=(), upstream_status='complete', event_issues=()):
    q=lambda value:Quantity('flops','flops',value,'collective_invocation')
    whole=ParticipantDomain(('threadIdx.x',),Box(((0,32),)),True,False)
    operation=Operation('template','source','actor','gemm','gemm','float32',(q(None),))
    targets=[];dispositions=[];event_work={};event_records={};rows=[]
    for index,(coordinates,value) in enumerate(endpoint_values):
        endpoint='endpoint'+str(index);event='event'+str(index)
        targets.append(WorkTargetLink(endpoint,(event,),coordinates,phase))
        dispositions.append(EventDisposition(event,'template',region,'operation'))
        event_work[event]=NS(event_ref=event,endpoint_ref=endpoint,source_work_ref='source',
            ownership='local',coordinates=(Series(0,1,3),),issues=event_issues)
        event_records[event]=NS(participants=whole,source=NS(operation=NS(participants=whole)))
        rows.append(NS(endpoint_ref=endpoint,ledger_count=3,source_totals=(q(value),),issues=()))
    templates=OperationTemplateProjection((operation,),tuple(dispositions))
    symbolic=NS(scope_id='scope',events=tuple(event_work.values()),rows=tuple(rows),
        issues=symbolic_issues,upstream_issues=(),upstream_status=upstream_status)
    mean_value=sum(value for _,value in endpoint_values)/len(owner_tasks)
    mean=NS(operation_ref='original',owner_tasks=len(owner_tasks),quantities=(q(mean_value),),issues=())
    average=NS(enabled=True,status='complete',operations=(mean,),issues=())
    link=WorkLink('original',tuple(owner_tasks),tuple(targets))
    binding=WSWorkBinding('scope',symbolic,average,(link,),())
    return bind_template_work(templates,symbolic,event_work,event_records,3,binding)


def test_product_b_applies_owner_task_average_after_endpoint_allocation():
    result=_averaged_product((((0,),30.),((1,),60.)),((0,),(1,)))
    assert result.status=='complete'
    assert result.operations[0].quantities[0].value==15.
    assert [row.source_quantities[0].value for row in result.sources]==[15.,30.]
    assert any(row[:2]==('average_replacement','applied') for row in result.audit)


def test_product_b_keeps_zero_work_task_in_average_denominator_without_endpoint():
    result=_averaged_product((((0,),30.),((1,),60.)),((0,),(1,),(2,)))
    assert result.status=='complete'
    assert result.operations[0].quantities[0].value==10.


def test_product_b_sums_multiple_endpoints_in_one_task_before_averaging():
    result=_averaged_product((((0,),10.),((0,),20.),((1,),30.)),((0,),(1,)))
    assert result.status=='complete'
    assert result.operations[0].quantities[0].value==10.


def test_product_b_blocks_phase_region_mismatch_without_partial_replacement():
    result=_averaged_product((((0,),30.),((1,),60.)),((0,),(1,)),phase='prefix',region='body')
    assert result.status=='partial'
    assert result.operations[0].quantities[0].value==30.  # original allocation remains atomic
    assert any('average_phase_region_mismatch' in row for row in result.requirements)


def test_product_b_forwards_each_symbolic_partial_source_to_final_requirements():
    global_issue=_averaged_product((((0,),30.),),((0,),),symbolic_issues=('global_issue',))
    assert ('scope','global_issue') in global_issue.requirements
    upstream=_averaged_product((((0,),30.),),((0,),),upstream_status='partial')
    assert ('scope','upstream_symbolic_work_partial') in upstream.requirements
    event=_averaged_product((((0,),30.),),((0,),),event_issues=('event_issue',))
    assert ('endpoint0','event_issue') in event.requirements


def test_product_b_averages_dependency_only_discard_with_the_same_task_weight():
    q=lambda value:Quantity('operation_count','operations',value,'scalar_invocation')
    whole=ParticipantDomain(('threadIdx.x',),Box(((0,64),)),True,False)
    cells=tuple(ParticipantDomain(('threadIdx.x',),Box((bounds,)),True,False)
                for bounds in ((0,32),(32,64)))
    operation=Operation('template','source','actor','scalar','add','int32',(q(None),))
    templates=OperationTemplateProjection((operation,),(
        EventDisposition('scheduled','template','body','operation'),
        EventDisposition('control',None,None,'dependency_only_control')))
    event_work={name:NS(event_ref=name,endpoint_ref='endpoint',source_work_ref='source',
        ownership='local',coordinates=(Series(0,1,4),),issues=()) for name in ('scheduled','control')}
    records={name:NS(participants=cells[i],source=NS(operation=NS(participants=whole)))
             for i,name in enumerate(('scheduled','control'))}
    symbolic=NS(scope_id='scope',events=tuple(event_work.values()),
        rows=(NS(endpoint_ref='endpoint',ledger_count=4,source_totals=(q(64.),),issues=()),),
        issues=(),upstream_issues=(),upstream_status='complete')
    average=NS(enabled=True,status='complete',issues=(),operations=(
        NS(operation_ref='original',owner_tasks=2,quantities=(q(32.),),issues=()),))
    binding=WSWorkBinding('scope',symbolic,average,(
        WorkLink('original',((0,),(1,)),(
            WorkTargetLink('endpoint',('scheduled','control'),(0,),'body'),)),),())
    result=bind_template_work(templates,symbolic,event_work,records,4,binding)
    assert result.status=='complete'
    assert result.operations[0].quantities[0].value==4.
    assert result.sources[0].allocated_quantities[0].value==16.
    assert result.sources[0].discarded_quantities[0].value==16.


def test_product_b_maps_prefix_body_and_finalization_to_explicit_regions():
    q=lambda value:Quantity('flops','flops',value,'scalar_invocation')
    whole=ParticipantDomain(('threadIdx.x',),Box(((0,32),)),True,False)
    phases=(('prefix','pre',12.),('body','body',30.),('finalization','post',18.))
    operations=[];dispositions=[];event_work={};records={};rows=[];means=[];links=[]
    for index,(phase,region,value) in enumerate(phases):
        op='op'+str(index);endpoint='endpoint'+str(index);event='event'+str(index)
        operations.append(Operation(op,'source'+str(index),'actor','scalar','add','float32',(q(None),)))
        dispositions.append(EventDisposition(event,op,region,'operation'))
        event_work[event]=NS(event_ref=event,endpoint_ref=endpoint,source_work_ref='source'+str(index),
            ownership='local',coordinates=(Series(0,1,3),),issues=())
        records[event]=NS(participants=whole,source=NS(operation=NS(participants=whole)))
        rows.append(NS(endpoint_ref=endpoint,ledger_count=3,source_totals=(q(value),),issues=()))
        means.append(NS(operation_ref='original'+str(index),owner_tasks=1,quantities=(q(value),),issues=()))
        links.append(WorkLink('original'+str(index),((),),(
            WorkTargetLink(endpoint,(event,),(),phase),)))
    symbolic=NS(scope_id='scope',events=tuple(event_work.values()),rows=tuple(rows),
        issues=(),upstream_issues=(),upstream_status='complete')
    binding=WSWorkBinding('scope',symbolic,
        NS(enabled=True,status='complete',operations=tuple(means),issues=()),tuple(links),())
    result=bind_template_work(OperationTemplateProjection(tuple(operations),tuple(dispositions)),
        symbolic,event_work,records,3,binding)
    assert result.status=='complete'
    assert [op.quantities[0].value for op in result.operations]==[12.,10.,18.]


def test_product_c_binds_open_flip_axis_from_solved_peer_occurrences():
    from tilesight_for_tilelang.semantics.ws_projection.template_relations import project_template_relations
    producer=Operation('producer','source-p','actor-p','copy','copy','float32')
    consumer=Operation('consumer','source-c','actor-c','gemm','gemm','float32')
    templates=OperationTemplateProjection((producer,consumer),(
        EventDisposition('producer','producer','body','operation'),
        EventDisposition('consumer','consumer','body','operation')))
    work=NS(operations=(producer,consumer))
    domain=CoordinateDomain('k','logical','logical_round',Series(0,1,4))
    issue=(('coordinate_axis_not_mapped','barrier:flip'),)
    relations=(
        ProjectedRelation('arrive','producer','done','flip','done',domain,None,
                          'unresolved',None,'arrival_contribution',issue),
        ProjectedRelation('wait','flip','done','consumer','start',None,domain,
                          'unresolved',None,'barrier_wait_completion',issue),
        ProjectedRelation('identity','flip','done','flip','done',None,None,
                          'boundary',None,'contracted_protocol_identity'))
    flips=(NS(event_id='flip',threshold=1,protocol='mbarrier'),)
    result=project_template_relations('scope',NS(),relations,flips,templates,work,{},0,4,set())
    assert result.status=='complete'
    assert len(result.operations)==3 and len(result.dependencies)==2
    assert {(d.source_event,d.target_event,d.distance) for d in result.dependencies}=={
        ('done','done',0),('done','start',0)}
    assert any(row.disposition=='protocol_identity' for row in result.relations)


def test_product_c_keeps_barrier_subgeneration_phases_as_distinct_endpoints():
    from tilesight_for_tilelang.semantics.ws_projection.template_relations import project_template_relations
    producer=Operation('producer','source-p','actor-p','copy','copy','float32')
    consumer=Operation('consumer','source-c','actor-c','gemm','gemm','float32')
    templates=OperationTemplateProjection((producer,consumer),(
        EventDisposition('producer','producer','body','operation'),
        EventDisposition('consumer','consumer','body','operation')))
    work=NS(operations=(producer,consumer))
    rounds=Series(0,1,4)
    ordinary=CoordinateDomain('k','logical','logical_round',rounds)
    phase0=CoordinateDomain('barrier:flip','logical','logical_round',rounds,
                            phase=(0,1))
    phase1=CoordinateDomain('barrier:flip','logical','logical_round',rounds,
                            phase=(1,2))
    relations=(
        ProjectedRelation('a0','producer','done','flip','done',ordinary,phase0,
                          'periodic',0,'arrival'),
        ProjectedRelation('w0','flip','done','consumer','start',phase0,ordinary,
                          'periodic',0,'wait'),
        ProjectedRelation('a1','producer','done','flip','done',ordinary,phase1,
                          'periodic',0,'arrival'),
        ProjectedRelation('w1','flip','done','consumer','start',phase1,ordinary,
                          'periodic',0,'wait'))
    flips=(NS(event_id='flip',storage_ref='barrier',slot=(0,),threshold=2,protocol='mbarrier'),)
    result=project_template_relations('scope',NS(),relations,flips,templates,work,{},0,4,set())
    assert result.status=='complete'
    flip_rows=[row for row in result.dispositions if row.event_ref=='flip']
    assert len(flip_rows)==2 and len({row.operation_ref for row in flip_rows})==2
    assert {row.domains for row in flip_rows}=={
        (('phase',(0,1)),),(('phase',(1,2)),)}
    assert len(result.dependencies)==4


def test_product_c_uses_conservative_event_envelope_across_round_variants():
    from tilesight_for_tilelang.semantics.ws_projection.template_relations import conservative_event_envelopes
    from tilesight_for_tilelang.semantics.model_facts import Dependency
    grouped={
        Dependency('gemm','start','flip','done',0):[Series(1,2,2)],
        Dependency('gemm','done','flip','done',0):[Series(0,2,2)],
    }
    merged,requirements,audit=conservative_event_envelopes(grouped)
    dependency,=merged
    assert not requirements and dependency==Dependency('gemm','done','flip','done',0)
    assert merged[dependency]==[Series(1,2,2),Series(0,2,2)]
    assert audit[0][0]=='event_envelope'


def test_product_c_maps_flip_to_flip_edges_after_flip_templates_exist():
    from tilesight_for_tilelang.semantics.ws_projection.template_relations import project_template_relations
    operation=Operation('op','source','actor','gemm','gemm','float32')
    templates=OperationTemplateProjection((operation,),(
        EventDisposition('op','op','body','operation'),))
    work=NS(operations=(operation,))
    first=CoordinateDomain('k','logical','logical_round',Series(0,0,1))
    second=CoordinateDomain('k','logical','logical_round',Series(1,0,1))
    issue=(('coordinate_axis_not_mapped','barrier:flip'),)
    relations=(
        ProjectedRelation('op-a','op','done','flip-a','done',first,None,
                          'unresolved',None,'arrival',issue),
        ProjectedRelation('a-op','flip-a','done','op','start',None,first,
                          'unresolved',None,'wait',issue),
        ProjectedRelation('op-b','op','done','flip-b','done',second,None,
                          'unresolved',None,'arrival',issue),
        ProjectedRelation('b-op','flip-b','done','op','start',None,second,
                          'unresolved',None,'wait',issue),
        ProjectedRelation('a-b','flip-a','done','flip-b','done',first,second,
                          'periodic',1,'generation_order'))
    flips=(NS(event_id='flip-a',storage_ref='barrier',slot=(0,),threshold=1,protocol='mbarrier'),
           NS(event_id='flip-b',storage_ref='barrier',slot=(1,),threshold=1,protocol='mbarrier'))
    result=project_template_relations('scope',NS(),relations,flips,templates,work,{},0,2,set())
    assert result.status=='complete'
    assert any(d.source==d.target and d.distance==1 for d in result.dependencies)


def test_product_c_preserves_solved_flip_distance_and_source_coverage():
    from tilesight_for_tilelang.semantics.ws_projection.template_relations import project_template_relations
    from tilesight_for_tilelang.semantics.model_facts import Dependency
    operation=Operation('op','source','actor','copy','copy','float16')
    templates=OperationTemplateProjection((operation,),(
        EventDisposition('op','op','body','operation'),))
    work=NS(operations=(operation,))
    whole=CoordinateDomain('k','logical','logical_round',Series(0,1,4))
    source=CoordinateDomain('barrier:flip','logical','logical_round',Series(0,1,3))
    target=CoordinateDomain('k','logical','logical_round',Series(1,1,3))
    issue=(('coordinate_axis_not_mapped','barrier:flip'),)
    relations=(
        ProjectedRelation('arrive','op','done','flip','done',whole,None,
                          'unresolved',None,'arrival',issue),
        ProjectedRelation('reuse','flip','done','op','start',source,target,
                          'periodic',1,'barrier_wait_completion'))
    flips=(NS(event_id='flip',threshold=1,protocol='mbarrier'),)
    result=project_template_relations('scope',NS(),relations,flips,templates,work,{},0,4,set())
    assert result.status=='complete'
    logical=next(row.operation_ref for row in result.dispositions if row.event_ref=='flip')
    assert Dependency(logical,'done','op','start',1) in result.dependencies


def test_product_c_places_single_use_external_seeded_flip_in_prefix():
    from tilesight_for_tilelang.semantics.ws_projection.template_relations import project_template_relations
    consumer=Operation('consumer','source','actor','copy','copy','float16')
    templates=OperationTemplateProjection((consumer,),(
        EventDisposition('consumer','consumer','body','operation'),))
    work=NS(operations=(consumer,))
    once=CoordinateDomain(None,None,'one_time_event',Series(0,1,1),'one_time')
    first=CoordinateDomain('k','logical','logical_round',Series(0,0,1))
    issue=(('coordinate_axis_not_mapped','barrier:flip'),)
    relations=(
        ProjectedRelation('seed','external','done','flip','done',once,None,
                          'unresolved',None,'arrival',issue),
        ProjectedRelation('first','flip','done','consumer','start',None,first,
                          'unresolved',None,'wait',issue))
    flips=(NS(event_id='flip',storage_ref='barrier',slot=(0,),threshold=1,protocol='mbarrier'),)
    result=project_template_relations('scope',NS(),relations,flips,templates,work,{},0,4,{'external'})
    assert result.status=='complete'
    logical=next(row.operation_ref for row in result.dispositions if row.event_ref=='flip')
    assert next(row.region for row in result.dispositions if row.event_ref=='flip')=='pre'
    assert any(row.relation_ref=='seed' and row.disposition=='external_predecessor'
               for row in result.relations)
    assert any(row.relation_ref=='first' and row.disposition=='serial_boundary'
               and row.source==logical and row.target=='consumer' for row in result.relations)


def test_product_c_separates_periodic_boundary_evidence_from_interior_gaps():
    from tilesight_for_tilelang.semantics.ws_projection.template_relations import periodic_coverage
    assert periodic_coverage((Series(1,1,4),),0,5)[0]=='extrapolated'
    assert periodic_coverage((Series(5,0,1),),0,5)[0]=='boundary_only'
    assert periodic_coverage((Series(0,2,3),),0,5)[0]=='incomplete'


def test_product_c_groups_mbarrier_boundary_phase_by_actor_topology():
    from tilesight_for_tilelang.semantics.ws_projection.template_relations import project_template_relations
    producer=Operation('producer','source-p','producer-actor','copy','copy','float16')
    consumer=Operation('consumer','source-c','consumer-actor','gemm','gemm','float16')
    templates=OperationTemplateProjection((producer,consumer),(
        EventDisposition('producer','producer','body','operation'),
        EventDisposition('consumer','consumer','body','operation')))
    work=NS(operations=(producer,consumer))
    first=CoordinateDomain('k','logical','logical_round',Series(0,1,2))
    boundary=CoordinateDomain('k','logical','logical_round',Series(2,0,1))
    issue=(('coordinate_axis_not_mapped','barrier:flip'),)
    relations=(
        ProjectedRelation('p-f0','producer','done','flip-0','done',first,None,
                          'unresolved',0,'arrival',issue),
        ProjectedRelation('p-f0-open','producer','start','flip-0','done',boundary,None,
                          'unresolved',None,'arrival',issue),
        ProjectedRelation('f0-c','flip-0','done','consumer','start',None,first,
                          'unresolved',0,'wait',issue),
        ProjectedRelation('p-f1','producer','start','flip-1','done',boundary,None,
                          'unresolved',0,'arrival',issue))
    flips=(
        NS(event_id='flip-0',storage_ref='barrier',slot=(0,),threshold=1,protocol='mbarrier'),
        NS(event_id='flip-1',storage_ref='barrier',slot=(1,),threshold=1,protocol='mbarrier'))
    result=project_template_relations('scope',NS(),relations,flips,templates,work,{},0,3,set())
    mapped={row.event_ref:row.operation_ref for row in result.dispositions
            if row.event_ref in ('flip-0','flip-1')}
    assert mapped['flip-0']==mapped['flip-1']
    kinds={row[-1] for row in result.requirements}
    assert 'relation_flip_periodic_domain_incomplete' not in kinds
    assert 'relation_endpoint_unmapped' not in kinds


def test_product_c_keeps_ordinary_one_time_flip_in_prefix():
    from tilesight_for_tilelang.semantics.ws_projection.template_relations import project_template_relations
    producer=Operation('producer','producer-source','producer-actor','copy','copy','float16')
    consumer=Operation('consumer','consumer-source','consumer-actor','copy','copy','float16')
    templates=OperationTemplateProjection((producer,consumer),(
        EventDisposition('producer','producer','pre','operation'),
        EventDisposition('consumer','consumer','body','operation')))
    work=NS(operations=(producer,consumer))
    once=CoordinateDomain(None,None,'one_time_event',Series(0,1,1),'one_time')
    issue=(('coordinate_axis_not_mapped','barrier:flip'),)
    relations=(
        ProjectedRelation('seed','producer','done','flip','done',once,None,
                          'unresolved',None,'arrival',issue),
        ProjectedRelation('first','flip','done','consumer','start',None,once,
                          'unresolved',None,'wait',issue))
    flips=(NS(event_id='flip',storage_ref='barrier',slot=(0,),threshold=1,protocol='mbarrier'),)
    result=project_template_relations('scope',NS(),relations,flips,templates,work,{},0,4,set())
    assert result.status=='complete'
    logical=next(row.operation_ref for row in result.dispositions if row.event_ref=='flip')
    assert next(row.region for row in result.dispositions if row.event_ref=='flip')=='pre'
    assert any(row.relation_ref=='seed' and row.disposition=='serial_dependency'
               and row.source=='producer' and row.target==logical for row in result.relations)
    assert any(row.relation_ref=='first' and row.disposition=='serial_boundary'
               and row.source==logical and row.target=='consumer' for row in result.relations)


def test_partition_certificate_is_local_to_proven_source_budget():
    from tilesight_for_tilelang.semantics.work_partitions import certified_flops
    result=_split_collective(certificate=True, unrelated_gap=True)
    assert result.requirements
    assert all(certified_flops(op,16.,32.)==16. for op in result.operations)
    overlap=_split_collective(overlap=True,certificate=True)
    assert all('work_partition' not in dict(op.attributes) for op in overlap.operations)
