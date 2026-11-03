from dataclasses import replace
from types import SimpleNamespace as NS

from tilesight_for_tilelang.semantics.scheduling_plan.ws_dependency.contracts import (
    EventDomain, Validity, GuardedEdge, BoundaryEdge)
from tilesight_for_tilelang.semantics.scheduling_plan.ws_dependency.series import Series
from tilesight_for_tilelang.semantics.scheduling_plan.composition.program_table.contracts import Dependency
from tilesight_for_tilelang.semantics.ws_projection.relations import normalize_relations, intersection


def domain(name, series, axis='k', status='resolved'):
    return EventDomain(name, axis, tuple(series), status)


def validity(sg='a', tg='b', sa='each', ta='each', sl='k', tl='k'):
    return Validity(sl, tl, sa, ta, sg, tg)


def plan(domains, validities, distance=0, boundary=False):
    edge = Dependency('a', 'done', 'b', 'start', distance)
    return NS(event_domains=tuple(domains),
        relations=() if boundary else (GuardedEdge(edge, tuple(validities)),),
        boundaries=(BoundaryEdge('a', 'done', 'b', 'start', tuple(validities), ('reason',)),) if boundary else (),
        protocol_relations=(), initial_satisfactions=('initial-state',))


def pairs(result):
    return {(r.relation.source_coordinates.first + i*r.relation.source_coordinates.step,
             r.relation.target_coordinates.first + i*r.relation.target_coordinates.step)
            for r in result.families for i in range(r.relation.source_coordinates.count)}


def test_each_join_applies_distance_after_correlated_guard_intersection():
    p = plan([domain('a', [Series(0, 1, 12)]), domain('b', [Series(0, 1, 12)]),
              domain('sg', [Series(0, 2, 6)]), domain('tg', [Series(3, 3, 3)])],
             [validity('sg', 'tg')], 1)
    result = normalize_relations(p)
    assert not result.issues and pairs(result) == {(2, 3), (8, 9)}
    assert result.initial_satisfactions == ('initial-state',)


def test_validity_alternatives_never_cross_pair():
    p = plan([domain('a', [Series(0, 1, 8)]), domain('b', [Series(0, 1, 8)]),
              domain('first', [Series(0, 1, 2)]), domain('last', [Series(6, 1, 2)])],
             [validity('first', 'last'), validity('last', 'first')])
    assert pairs(normalize_relations(p)) == set()


def test_first_last_use_global_guard_intersection_not_each_fragment():
    p = plan([domain('a', [Series(0, 1, 20)]), domain('b', [Series(0, 1, 20)]),
              domain('sg', [Series(2, 2, 3), Series(12, 2, 3)]),
              domain('tg', [Series(1, 3, 3), Series(11, 3, 3)])],
             [validity('sg', 'tg', 'last_active', 'first_active')], boundary=True)
    result = normalize_relations(p)
    assert not result.issues and pairs(result) == {(16, 1)}


def test_empty_and_unknown_domains_are_distinct():
    p = plan([domain('a', [], status='empty'), domain('b', [Series(0, 1, 5)])], [validity()])
    assert not normalize_relations(p).issues and not normalize_relations(p).families
    p.event_domains = (replace(p.event_domains[0], status='unresolved'), p.event_domains[1])
    assert normalize_relations(p).issues == (('ordinary:0', 0, 'occurrence_domain_unresolved'),)


def test_zero_stride_sets_overlap_and_once_boundaries():
    assert intersection(Series(4, 0, 99), Series(0, 2, 8)) == Series(4, 0, 1)
    p = plan([domain('a', [Series(0, 0, 9)], None), domain('b', [Series(2, 2, 4)])],
             [validity(sa='once', ta='first_active', sl=None)], boundary=True)
    assert pairs(normalize_relations(p)) == {(0, 2)}
    p = plan([domain('a', [Series(0, 1, 5), Series(3, 1, 5)]),
              domain('b', [Series(0, 1, 8)])], [validity(), validity()])
    assert pairs(normalize_relations(p)) == {(i, i) for i in range(8)}
    assert {f.validity_index for f in normalize_relations(p).families} == {0, 1}


def test_axis_mismatch_and_unsupported_anchor_stay_visible():
    p = plan([domain('a', [Series(0, 1, 3)]), domain('b', [Series(0, 1, 3)], 'j')], [validity()])
    assert normalize_relations(p).issues == (('ordinary:0', 0, 'relation_axis_mismatch'),)
    p.relations = (replace(p.relations[0], validity=(validity(tl='j'),)),)
    assert normalize_relations(p).issues == (('ordinary:0', 0, 'unaligned_recurrent_axes'),)


def test_trillion_rounds_remain_one_symbolic_relation():
    p = plan([domain('a', [Series(0, 1, 10**12)]), domain('b', [Series(0, 1, 10**12)])],
             [validity()], 3)
    result = normalize_relations(p)
    family, = result.families
    assert not result.issues
    assert family.relation.source_coordinates == Series(0, 1, 10**12-3)
    assert family.relation.target_coordinates == Series(3, 1, 10**12-3)


def test_original_reasons_survive_normalization_and_coordinate_projection():
    from tilesight_for_tilelang.semantics.scheduling_plan.pipeline_state import EventEdge
    from tilesight_for_tilelang.semantics.ws_projection.coordinates import CoordinateMap, project_relation
    reasons = (('local_RAW', 'precise', 'region:1'), ('local_WAW', 'conservative', 'region:2'))
    for boundary in (False, True):
        p = plan([domain('a', [Series(0, 1, 4)]), domain('b', [Series(0, 1, 4)])],
                 [validity(sa='last_active', ta='first_active') if boundary else validity()], boundary=boundary)
        if boundary:
            p.boundaries = (replace(p.boundaries[0], reasons=reasons),)
        else:
            p.relations = (replace(p.relations[0], edge=EventEdge('a', 'done', 'b', 'start', 0, reasons)),)
        family, = normalize_relations(p).families
        category = 'boundary' if boundary else 'ordinary'
        assert family.provenance == ((category+':0', 0, reasons),)
        maps = {'k': CoordinateMap('k', 'scope')}
        plain = project_relation(family.relation, maps, relation_ref='f')
        annotated = project_relation(family.relation, maps, relation_ref='f', provenance=family.provenance)
        assert replace(annotated, provenance=()) == plain
        assert annotated.provenance == family.provenance
        assert annotated.reason == category


def test_mapped_protocol_reason_is_forwarded_without_reclassification():
    from tilesight_for_tilelang.semantics.scheduling_plan.ws_dependency.contracts import MappedRelation
    p = plan([], [])
    p.relations = ()
    relation = MappedRelation('copy', 'done', 'flip', 'done', 'k', 'generation',
                             Series(0, 1, 4), Series(0, 1, 4), 'transaction_completion')
    p.protocol_relations = (relation,)
    family, = normalize_relations(p).families
    assert family.relation is relation
    assert family.provenance == (('mapped:0', None, ('transaction_completion',)),)
