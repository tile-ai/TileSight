"""Representation tests use solved integer products, never a second IR parser."""
from types import SimpleNamespace as NS
from dataclasses import replace
from tilesight_for_tilelang.semantics.scheduling_plan.ws_dependency.contracts import (
    EventDomain, Validity, GuardedEdge, BoundaryEdge, MappedRelation, BarrierFlip)
from tilesight_for_tilelang.semantics.scheduling_plan.ws_dependency.series import Series
from tilesight_for_tilelang.semantics.ws_projection import build_finite_mapping, mapping_report


def fixture(domains, *, relations=(), boundaries=(), mapped=(), flips=(), initial=()):
    events=tuple(NS(event_id=d.event_id,endpoint_ref='source:'+d.event_id,
        source=NS(source_work_ref='work:'+d.event_id,work_ownership='local'),
        partition_kind='per_thread') for d in domains)
    return NS(scope_id='scope',events=events,event_domains=tuple(domains),relations=relations,
        boundaries=boundaries,protocol_relations=mapped,flips=tuple(BarrierFlip(i,'storage',(n,),1,'mbarrier')
            for n,(i,s) in enumerate(flips)),barrier_result=NS(generations=tuple(
                NS(plan_id=i,closed_generations=s,requirements=()) for i,s in flips)),
        initial_satisfactions=initial,assumptions=(),diagnostics=(),prepared=NS(diagnostics=()),
        backend_readiness='ready_for_ws_projection')


def d(name,axis=None,*series,status='resolved'):
    return EventDomain(name,axis,series or (Series(0,1,1),),status)


def v(a,b,sa=None,ta=None,first='once',last='once'):
    return Validity(sa,ta,first,last,a,b)


def expanded(mapping):
    ids={i.instance_id:(i.event_ref,i.coordinate) for i in mapping.instances}
    return {(ids[e.source],e.source_event,ids[e.target],e.target_event):e for e in mapping.edges}


def test_isolated_instances_and_independent_same_source_events_are_kept():
    p=fixture([d('a','k',Series(0,1,3)),d('b','k',Series(0,1,3))])
    for event in p.events:
        event.source.source_work_ref='common_work';event.endpoint_ref='common_endpoint'
    p.events[0].source.work_ownership='external_reference'
    result=build_finite_mapping(p)
    assert result.status=='complete' and len(result.instances)==6 and not result.edges
    assert len({i.instance_id for i in result.instances})==6
    assert sum(i.work_ownership=='external_reference' for i in result.instances)==3
    assert mapping_report(result)['workload_allocation'].startswith('not_applied')


def test_boundary_selects_union_extrema_once_not_each_residue():
    boundary=BoundaryEdge('a','done','b','start',(v('a','b','a_loop','b_loop','last_active','first_active'),),())
    result=build_finite_mapping(fixture([
        d('a','a_loop',Series(0,2,3),Series(1,2,3)),
        d('b','b_loop',Series(3,2,3),Series(2,2,3))],boundaries=(boundary,)))
    assert result.status=='complete'
    assert set(expanded(result))=={(('a',5),'done',('b',2),'start')}


def test_guarded_distance_uses_original_coordinates_and_deduplicates():
    edge=NS(source='a',source_event='done',target='b',target_event='start',distance=2)
    wrapped=GuardedEdge(edge,(v('a','b','k','k','each','each'),)*2)
    mapped=MappedRelation('a','done','b','start','k','k',Series(3,1,3),Series(5,1,3),'same_relation')
    result=build_finite_mapping(fixture([d('a','k',Series(3,1,5)),d('b','k',Series(3,1,5))],
        relations=(wrapped,),mapped=(mapped,)))
    assert result.status=='complete' and len(result.edges)==3
    assert all(e.relation_refs==('mapped:0','ordinary:0') for e in result.edges)


def test_validity_alternatives_do_not_cross_pair_different_guards():
    boundary=BoundaryEdge('a','done','b','start',(
        Validity('k','j','last_active','first_active','ga0','gb0'),
        Validity('k','j','last_active','first_active','ga1','gb1')),())
    result=build_finite_mapping(fixture([d('a','k',Series(0,1,4)),d('b','j',Series(0,1,4)),
        d('ga0','k',Series(0,1,1)),d('gb0','j',Series(1,1,1)),
        d('ga1','k',Series(2,1,1)),d('gb1','j',Series(3,1,1))],boundaries=(boundary,)))
    assert set(expanded(result))=={(('a',0),'done',('b',1),'start'),(('a',2),'done',('b',3),'start')}


def test_constant_coordinate_map_and_unawaited_closed_flip_tail():
    mapped=MappedRelation('a','done','flip','done',None,'barrier:flip',
        Series(0,0,3),Series(0,1,3),'arrival_contribution')
    result=build_finite_mapping(fixture([d('a')],mapped=(mapped,),flips=(('flip',Series(0,1,4)),)))
    assert result.status=='complete' and len(result.instances)==5 and len(result.edges)==3
    assert any(i.event_ref=='flip' and i.coordinate==3 for i in result.instances)


def test_unknown_domain_is_not_empty_and_missing_endpoint_is_not_fabricated():
    p=fixture([EventDomain('a','k',status='unresolved',issues=('unknown_mask',)),d('b')])
    r=MappedRelation('a','done','b','start','k',None,Series(0,1,1),Series(0,1,1),'data')
    p.protocol_relations=(r,)
    result=build_finite_mapping(p)
    assert result.status=='partial' and len(result.instances)==1 and not result.edges
    assert result.relations[0].issues==('occurrence_domain_unresolved',)
    p=fixture([d('a'),d('b')],mapped=(replace(r,source_loop=None,source_coordinates=Series(1,1,1)),))
    result=build_finite_mapping(p)
    assert result.status=='partial' and len(result.instances)==2
    assert result.relations[0].issues==('mapped_instance_outside_domain',)


def test_empty_loops_and_initial_satisfaction_do_not_create_negative_rounds():
    p=fixture([EventDomain('a','k',status='empty'),d('b')],
        boundaries=(BoundaryEdge('a','done','b','start',(v('a','b','k',None,'last_active','once'),),()),),
        initial=(('b',None,0,('storage',(0,),'mbarrier'),'initial_phase_satisfied'),))
    result=build_finite_mapping(p)
    assert result.status=='complete' and len(result.instances)==1 and not result.edges
    assert all(i.coordinate>=0 for i in result.instances)


def test_domain_export_does_not_call_empty_shortcut_for_unknown_event(monkeypatch):
    from tilesight_for_tilelang.semantics.scheduling_plan.ws_dependency import export_domains as module
    def unexpected(*args):raise AssertionError('unresolved events must not be queried as empty')
    monkeypatch.setattr(module,'data_occurrences',unexpected)
    records=module.export_event_domains([NS(event_id='a',loop_refs=(),disposition='unresolved'),
        NS(event_id='b',loop_refs=('k',),disposition='inactive')],{})
    assert records[0].status=='unresolved' and records[0].issues
    assert records[1].status=='inactive' and not records[1].issues


def test_budget_discards_partial_prefix_and_cycles_are_reported():
    p=fixture([d('a','k',Series(0,1,5))])
    result=build_finite_mapping(p,max_instances=3)
    assert result.status=='partial' and not result.instances and not result.edges
    p=fixture([d('a'),d('b')],mapped=(
        MappedRelation('a','done','b','start',None,None,Series(0,1,1),Series(0,1,1),'first'),
        MappedRelation('b','done','a','start',None,None,Series(0,1,1),Series(0,1,1),'second')))
    result=build_finite_mapping(p)
    assert ('scope','finite_event_cycle') in result.issues
    result=build_finite_mapping(p,max_pairs=1)
    assert result.status=='partial' and not result.instances


def test_known_subgraph_does_not_hide_incomplete_upstream_dependencies():
    p=fixture([d('a','k',Series(0,1,3))])
    p.diagnostics=(('barrier','barrier_generation_missing_contribution'),)
    p.backend_readiness='pending_ws_solver'
    result=build_finite_mapping(p)
    assert result.projection_status=='complete' and result.status==result.upstream_status=='partial'
    assert result.upstream_findings==(('P2',p.diagnostics[0]),)
    budget=build_finite_mapping(p,max_instances=1)
    assert budget.upstream_findings==result.upstream_findings and not budget.instances
