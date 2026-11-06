from dataclasses import replace
from types import SimpleNamespace as NS

from tilesight_for_tilelang.semantics.scheduling_plan.ws_dependency.contracts import BarrierFlip
from tilesight_for_tilelang.semantics.scheduling_plan.ws_dependency.series import Series
from tilesight_for_tilelang.semantics.ws_projection.coordinates import CoordinateDomain, ProjectedRelation
from tilesight_for_tilelang.semantics.ws_projection.finite_boundaries import normalize_finite_boundaries
from tilesight_for_tilelang.semantics.ws_projection.template_relations import project_template_relations
from tilesight_for_tilelang.semantics.ws_projection.conversion_contracts import EventDisposition, OperationTemplateProjection
from tilesight_for_tilelang.semantics.model_facts import Operation


def fixture():
    flip=BarrierFlip('flip','named',(3,),256,'named')
    once=CoordinateDomain(None,None,'one_time_event',Series(0,1,1),'one_time')
    finite=lambda n:CoordinateDomain('barrier:flip','finite','finite_generation',Series(n,1,1),'finite')
    last=CoordinateDomain('k','rounds','logical_round',Series(8,1,1))
    rows=[]
    for n in (0,1):
        rows.extend((ProjectedRelation('arrive'+str(n),'sync'+str(n),'start','flip','done',once,finite(n),'boundary',None,'arrival_contribution'),
                     ProjectedRelation('wait'+str(n),'flip','done','sync'+str(n),'done',finite(n),once,'boundary',None,'barrier_wait_completion')))
    rows.append(ProjectedRelation('last','body','done','flip','done',last,finite(0),'boundary',None,'completion'))
    rows.append(ProjectedRelation('generations','flip','done','flip','start',finite(0),finite(1),'boundary',None,'generation_order'))
    return flip,tuple(rows)


def test_distinct_post_generations_keep_last_round_and_generation_order():
    flip,rows=fixture()
    normalized=normalize_finite_boundaries(rows,(flip,),{'sync0':'post','sync1':'post'},0,9)
    assert not normalized.issues and len(normalized.flips)==2
    assert all(normalized.placements[f.event_id]=='post' for f in normalized.flips)
    ops=tuple(Operation(s,s,'actor','scalar','test','int32') for s in ('sync0','sync1','body'))
    templates=OperationTemplateProjection(ops,tuple(EventDisposition(s,s,'body' if s=='body' else 'post','operation') for s in ('sync0','sync1','body')))
    result=project_template_relations('scope',NS(),normalized.relations,normalized.flips,
        templates,NS(operations=ops),normalized.placements,0,9,set())
    assert not result.requirements
    flipped=[d.operation_ref for d in result.dispositions if d.disposition=='barrier_flip']
    assert len(set(flipped))==2
    assert any(d.source in flipped and d.target in flipped and d.source!=d.target for d in result.dependencies)
    assert any(r.relation_ref.startswith('last') and r.disposition=='serial_boundary' for r in result.relations)
    assert all(r.provenance for r in normalized.relations)


def test_conflicting_pre_post_contributions_do_not_choose_by_order():
    flip,rows=fixture()
    conflict=replace(rows[0],relation_ref='conflict',source='prefix')
    result=normalize_finite_boundaries((*rows,conflict),(flip,),
        {'sync0':'post','sync1':'post','prefix':'pre'},0,9)
    assert any('finite_generation_placement_unresolved' in r for r in result.issues)


def test_finite_prefix_seed_remains_prefix_even_with_body_wait():
    flip,rows=fixture()
    row=replace(rows[1],target='body',target_domain=CoordinateDomain('k','rounds','logical_round',Series(0,1,1)))
    result=normalize_finite_boundaries((rows[0],row),(flip,),{'sync0':'pre'},0,9)
    assert not result.issues and result.placements[result.flips[0].event_id]=='pre'


def test_recurrent_domains_are_not_split_or_reclassified():
    flip,rows=fixture()
    recurrent=CoordinateDomain('barrier:flip','rounds','logical_round',Series(0,1,9))
    r=replace(rows[0],source_domain=recurrent,target_domain=recurrent,kind='periodic',distance=0)
    result=normalize_finite_boundaries((r,),(flip,),{},0,9)
    assert result.relations==(r,) and result.flips==(flip,) and not result.audit


def test_finite_generations_survive_unequal_window_partition_and_templates():
    from test_ws_region_partition import fixture as region_fixture
    from tilesight_for_tilelang.semantics.ws_projection.regions import partition_regions
    plan,candidate,ops,work,places=region_fixture()
    flip,rows=fixture()
    rows=tuple(replace(r,source={'sync0':'drain','sync1':'normalize','body':'producer'}.get(r.source,r.source),
        target={'sync0':'drain','sync1':'normalize'}.get(r.target,r.target),
        source_domain=replace(r.source_domain,coordinates=Series(3,1,1)) if r.source=='body' else r.source_domain)
        for r in rows)
    normalized=normalize_finite_boundaries(rows,(flip,),places,1,3)
    assert not normalized.issues
    partition=partition_regions(NS(flips=normalized.flips),candidate,normalized.relations,
        ops,work,normalized.placements,1,3)
    assert not partition.issues and len(partition.flips)==2
    assert all(partition.placements[f.event_id]=='post' for f in partition.flips)
    projected=tuple(partition.operations.values())
    templates=OperationTemplateProjection(projected,tuple(EventDisposition(i,i,
        partition.placements[i],'operation') for i in partition.operations))
    result=project_template_relations('scope',NS(),partition.relations,partition.flips,
        templates,NS(operations=projected),partition.placements,1,3,set())
    assert not result.requirements
    assert len({d.operation_ref for d in result.dispositions if d.disposition=='barrier_flip'})==2
    assert all(r.provenance for r in partition.relations)


def test_broadcast_to_multiple_generations_preserves_pairing_through_contraction():
    from tilesight_for_tilelang.semantics.ws_projection.dispatch import eliminate_controls
    flip,rows=fixture()
    arrive=replace(rows[0],source='control',source_domain=replace(rows[0].source_domain,
        coordinates=Series(0,0,2)),target_domain=replace(rows[0].target_domain,
        coordinates=Series(4,1,2)),provenance=(('source_arrive',),))
    normalized=normalize_finite_boundaries((arrive,),(flip,),{'control':'post'},0,9)
    assert not normalized.issues
    assert {f.event_id for f in normalized.flips}=={'flip:generation:4','flip:generation:5'}
    incoming=replace(rows[0],relation_ref='control_input',source='sync',target='control',
        target_domain=rows[0].source_domain,provenance=(('control_input',),))
    contracted,audit=eliminate_controls((incoming,*normalized.relations),('control',))
    assert len(contracted)==2 and audit
    assert {r.target for r in contracted}=={f.event_id for f in normalized.flips}
    assert all(r.source=='sync' and ('source_arrive',) in r.provenance
        and ('control_input',) in r.provenance for r in contracted)
