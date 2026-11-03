from types import SimpleNamespace as NS

from tilesight_for_tilelang.semantics.scheduling_plan.ws_dependency.contracts import EventDomain, MappedRelation
from tilesight_for_tilelang.semantics.scheduling_plan.ws_dependency.series import Series
from tilesight_for_tilelang.semantics.ws_projection.coordinates import CoordinateMap
from tilesight_for_tilelang.semantics.ws_projection.templates import build_candidate, candidate_report, domain_coverage


def event(identity, source='copy', axis='producer', role='p', bounds=(0, 128)):
    return NS(event_id=identity, endpoint_ref=identity, role_ref=role,
              partition_kind='per_thread', participation_fraction=(1, 1),
              participants=NS(frame=('threadIdx.x',), box=NS(bounds=(bounds,))),
              source=NS(source_work_ref=source, work_ownership='local'))


def plan(count=128):
    domains = tuple(EventDomain('copy'+str(i), 'producer',
        (Series(i, 3, max(0, (count - 1 - i)//3 + 1)),), 'resolved') for i in range(3))
    count0 = domains[0].coordinates[0].count
    arrival = MappedRelation('copy0', 'done', 'f', 'done', 'producer', 'barrier:f',
                             domains[0].coordinates[0], Series(0, 1, count0), 'arrival_contribution')
    wait = MappedRelation('f', 'done', 'copy0', 'done', 'barrier:f', 'producer',
                          Series(0, 1, count0-1), Series(3, 3, count0-1), 'barrier_wait_completion')
    return NS(scope_id='ws', rounds=(NS(loop_ref='producer', minimum=0, extent=count, activation='active'),),
              events=tuple(event('copy'+str(i)) for i in range(3)), event_domains=domains,
              protocol_relations=(arrival, wait), flips=(NS(event_id='f'),),
              relations=('guarded-source-record',), boundaries=('boundary-source-record',),
              initial_satisfactions=('first-free',))


def candidate(p):
    return build_candidate(p, {'producer': CoordinateMap('producer', 'logical')},
                           alignment_basis='test fixture source-coordinate alignment')


def test_three_slot_family_preserves_members_and_does_not_claim_equivalence():
    result = candidate(plan())
    family, = result.families
    assert family.dense_domain and len(family.members) == 3
    assert family.equivalence_status == 'not_checked'
    assert len(result.inventory) == 3
    anchor, = result.generation_anchors
    assert anchor.mapping.scale == 3 and anchor.mapping.offset == 0
    assert [r.distance for r in result.projected_relations] == [0, 3]
    assert result.guarded_relations == ('guarded-source-record',)
    assert result.boundary_relations == ('boundary-source-record',)
    assert result.initial_satisfactions == ('first-free',)
    assert candidate_report(result)['summary']['backend_status'] == 'not_projected'


def test_main_loop_size_does_not_change_template_inventory():
    small, large = candidate(plan(128)), candidate(plan(10**12))
    assert len(small.families) == len(large.families) == 1
    assert len(small.inventory) == len(large.inventory) == 3
    assert len(large.projected_relations) == 2
    assert large.families[0].dense_domain


def test_coverage_detects_holes_overlap_and_out_of_range():
    assert domain_coverage((Series(0, 2, 4),), 0, 8)[0] is False
    dense, issues = domain_coverage((Series(0, 1, 4), Series(3, 1, 4)), 0, 8)
    assert not dense and 'member_domains_overlap' in issues
    assert not domain_coverage((Series(-1, 1, 8),), 0, 8)[0]
    assert domain_coverage((Series(0, 3, 3), Series(1, 3, 3), Series(2, 3, 2)), 0, 8) == (True, ())


def test_once_inactive_and_empty_events_remain_in_inventory():
    p = plan()
    p.events += (event('once0', axis=None), event('once1', axis=None), event('inactive'), event('empty'))
    p.event_domains += (EventDomain('once0', None, (Series(0, 1, 1),), 'resolved'),
                       EventDomain('once1', None, (Series(0, 1, 1),), 'resolved'),
                       EventDomain('inactive', 'producer', status='inactive'),
                       EventDomain('empty', 'producer', status='empty'))
    result = candidate(p)
    assert len(result.inventory) == 7
    assert len([f for f in result.families if f.loop_ref is None]) == 2
    assert {m.status for f in result.families for m in f.members} == {'resolved', 'inactive', 'empty'}


def test_singleton_cannot_establish_generation_axis_and_other_contributors_survive():
    p = plan()
    p.protocol_relations = (MappedRelation('copy0', 'done', 'f', 'done', 'producer', 'barrier:f',
        Series(0, 1, 1), Series(0, 1, 1), 'arrival_contribution'),)
    result = candidate(p)
    assert not result.generation_anchors
    assert result.issues == (('barrier:f', 'periodic_model_minimum_observations_not_met'),)
    assert result.projected_relations[0].source_domain is not None
    assert result.projected_relations[0].target_domain is None

    p = plan()
    p.protocol_relations += (MappedRelation('other', 'start', 'f', 'done', 'producer', 'barrier:f',
        Series(1, 3, 42), Series(0, 1, 42), 'arrival_contribution'),)
    result = candidate(p)
    assert len(result.projected_relations) == 3
    extra = result.projected_relations[-1]
    assert extra.source == 'other' and extra.source_event == 'start' and extra.distance == -1
    assert not extra.issues


def test_same_peer_singletons_establish_generation_axis():
    p = plan()
    p.protocol_relations = (
        MappedRelation('copy0', 'done', 'f', 'done', 'producer', 'barrier:f',
            Series(1, 0, 1), Series(0, 0, 1), 'arrival_contribution'),
        MappedRelation('copy0', 'done', 'f', 'done', 'producer', 'barrier:f',
            Series(4, 0, 1), Series(1, 0, 1), 'arrival_contribution'))
    result = candidate(p)
    assert not result.issues
    anchor, = result.generation_anchors
    assert anchor.mapping.scale == 3 and anchor.mapping.offset == 1
    resolution, = result.generation_resolutions
    assert resolution.relation_refs == ('mapped:0', 'mapped:1')
    assert [relation.distance for relation in result.projected_relations] == [0, 0]


def test_singletons_from_different_peers_do_not_establish_generation_axis():
    p = plan()
    p.protocol_relations = (
        MappedRelation('copy0', 'done', 'f', 'done', 'producer', 'barrier:f',
            Series(1, 0, 1), Series(0, 0, 1), 'arrival_contribution'),
        MappedRelation('copy1', 'done', 'f', 'done', 'producer', 'barrier:f',
            Series(4, 0, 1), Series(1, 0, 1), 'arrival_contribution'))
    result = candidate(p)
    assert not result.generation_anchors
    assert result.issues == (('barrier:f',
                              'periodic_model_minimum_observations_not_met'),)


def test_different_role_starts_are_preserved_without_equal_extent_assumption():
    p = plan(64)
    p.rounds += (NS(loop_ref='consumer', minimum=1, extent=63, activation='active'),)
    p.events += (event('consumer', source='mma', axis='consumer', role='c', bounds=(128, 256)),)
    p.event_domains += (EventDomain('consumer', 'consumer', (Series(1, 1, 63),), 'resolved'),)
    result = build_candidate(p, {a: CoordinateMap(a, 'logical') for a in ('producer', 'consumer')},
                             alignment_basis='explicit source-coordinate candidate')
    assert result.loop_bounds == (('producer', 0, 64, 'active'), ('consumer', 1, 63, 'active'))
    assert all(f.dense_domain for f in result.families)


def test_missing_loop_map_is_visible_even_without_mapped_relations():
    p = plan()
    p.protocol_relations = ()
    p.flips = ()
    result = build_candidate(p, {}, alignment_basis='partial alignment')
    assert ('producer', 'loop_coordinate_map_missing') in result.issues
    assert result.families[0].dense_domain  # coverage is a different property


def test_domain_and_upstream_findings_survive_detached_report():
    from dataclasses import replace
    p = plan()
    p.event_domains = (replace(p.event_domains[0], issues=('source-query-pending',),
        assumptions=('possible-read-union',)), *p.event_domains[1:])
    p.diagnostics = ('unclosed-protocol',)
    p.prepared = NS(diagnostics=('upstream-context',))
    p.backend_readiness = 'pending_ws_solver'
    p.assumptions = ('source-assumption',)
    report = candidate_report(candidate(p))
    member = report['families'][0]['members'][0]
    assert member['issues'] == ['source-query-pending']
    assert member['assumptions'] == ['possible-read-union']
    assert dict(report['upstream'])['P2_diagnostics'] == ['unclosed-protocol']
    assert dict(report['upstream'])['P2_readiness'] == 'pending_ws_solver'


def test_closed_one_time_generation_and_entry_seed_are_finite_boundaries():
    from dataclasses import replace
    p = plan()
    p.events += (event('prime'), event('wait'))
    p.event_domains += (EventDomain('prime', None, (Series(0, 1, 1),), 'resolved'),
                       EventDomain('wait', None, (Series(0, 1, 1),), 'resolved'))
    p.flips += (NS(event_id='q'),)
    p.barrier_result = NS(generations=(NS(plan_id='q', closed_generations=Series(0, 1, 1), requirements=()),))
    p.protocol_relations += (
        MappedRelation('prime', 'done', 'q', 'done', None, 'barrier:q', Series(0, 1, 1), Series(0, 1, 1), 'arrival_contribution'),
        MappedRelation('q', 'done', 'wait', 'done', 'barrier:q', None, Series(0, 1, 1), Series(0, 1, 1), 'barrier_wait_completion'))
    result = candidate(p)
    assert not result.issues
    assert [r.kind for r in result.projected_relations[-2:]] == ['boundary', 'boundary']
    assert not any(a.axis_ref == 'barrier:q' for a in result.generation_anchors)
    assert [m for m in candidate_report(result)['coordinate_maps'] if m.get('kind') == 'one_time'] == [
        dict(axis_ref='barrier:q', kind='one_time', coordinate=0)]
    p.event_domains = (*p.event_domains[:-1], replace(p.event_domains[-1], status='unresolved'))
    assert ('barrier:q', 'recurrent_generation_anchor_unavailable') in candidate(p).issues
    p.event_domains = (*p.event_domains[:-1], replace(p.event_domains[-1], status='resolved', loop_ref='producer'))
    p.protocol_relations = (*p.protocol_relations[:-1], replace(p.protocol_relations[-1], target_loop='producer'))
    seeded = candidate(p)
    assert not seeded.issues
    resolution = next(r for r in seeded.generation_resolutions if r.axis_ref == 'barrier:q')
    assert resolution.classification == 'entry_seed'
    assert resolution.affected_relation_count == 2
    assert [r.kind for r in seeded.projected_relations[-2:]] == ['boundary', 'boundary']


def test_wait_side_can_anchor_recurrent_generation_when_contribution_is_absent():
    p = plan()
    p.protocol_relations = (MappedRelation('f', 'done', 'copy0', 'done',
        'barrier:f', 'producer', Series(0, 1, 42), Series(3, 3, 42),
        'barrier_wait_completion'),)
    result = candidate(p)
    assert not result.issues
    anchor, = result.generation_anchors
    assert anchor.mapping.scale == 3 and anchor.mapping.offset == 3
    assert result.projected_relations[0].distance == 0


def test_finite_nonpersistent_generations_do_not_become_periodic_rounds():
    p = plan()
    p.events += (event('prime0'), event('prime1'), event('wait0'), event('wait1'))
    p.event_domains += tuple(EventDomain(name, None, (Series(0, 1, 1),), 'resolved')
                             for name in ('prime0', 'prime1', 'wait0', 'wait1'))
    p.flips += (NS(event_id='q'),)
    p.barrier_result = NS(generations=(NS(plan_id='q',
        closed_generations=Series(0, 1, 2), requirements=()),))
    p.protocol_relations += (
        MappedRelation('prime0', 'done', 'q', 'done', None, 'barrier:q',
            Series(0, 1, 1), Series(0, 1, 1), 'arrival_contribution'),
        MappedRelation('q', 'done', 'wait0', 'done', 'barrier:q', None,
            Series(0, 1, 1), Series(0, 1, 1), 'barrier_wait_completion'),
        MappedRelation('prime1', 'done', 'q', 'done', None, 'barrier:q',
            Series(0, 1, 1), Series(1, 1, 1), 'arrival_contribution'),
        MappedRelation('q', 'done', 'wait1', 'done', 'barrier:q', None,
            Series(1, 1, 1), Series(0, 1, 1), 'barrier_wait_completion'))
    result = candidate(p)
    assert not result.issues
    resolution = next(r for r in result.generation_resolutions if r.axis_ref == 'barrier:q')
    assert resolution.classification == 'finite_boundary'
    assert all(r.kind == 'boundary' for r in result.projected_relations[-4:])


def test_single_task_persistent_protocol_is_finite_but_multi_task_is_not():
    p = plan()
    p.events += (event('prime0'), event('prime1'), event('wait0'), event('wait1'))
    p.event_domains += tuple(EventDomain(name, None, (Series(0, 1, 1),), 'resolved')
                             for name in ('prime0', 'prime1', 'wait0', 'wait1'))
    p.flips += (NS(event_id='q'),)
    p.barrier_result = NS(generations=(NS(plan_id='q',
        closed_generations=Series(0, 1, 2), requirements=()),))
    p.protocol_relations += (
        MappedRelation('prime0', 'done', 'q', 'done', None, 'barrier:q',
            Series(0, 1, 1), Series(0, 1, 1), 'arrival_contribution'),
        MappedRelation('q', 'done', 'wait0', 'done', 'barrier:q', None,
            Series(0, 1, 1), Series(0, 1, 1), 'barrier_wait_completion'),
        MappedRelation('prime1', 'done', 'q', 'done', None, 'barrier:q',
            Series(0, 1, 1), Series(1, 1, 1), 'arrival_contribution'),
        MappedRelation('q', 'done', 'wait1', 'done', 'barrier:q', None,
            Series(1, 1, 1), Series(0, 1, 1), 'barrier_wait_completion'))
    operations = tuple((name, 'old', 'source', (('task', 0),))
                       for name in ('prime0', 'prime1', 'wait0', 'wait1'))
    p.persistent_normalization = NS(status='prepared',
        task_axes=(('task-node', 'old-node', (), 0, 1),),
        operation_instances=operations)
    result = candidate(p)
    resolution = next(r for r in result.generation_resolutions if r.axis_ref == 'barrier:q')
    assert resolution.classification == 'persistent_finite_boundary'
    assert not resolution.issue

    p.persistent_normalization = NS(status='prepared',
        task_axes=(('task-node', 'old-node', (), 0, 2),),
        operation_instances=operations)
    unresolved = candidate(p)
    assert ('barrier:q', 'recurrent_generation_anchor_unavailable') in unresolved.issues
