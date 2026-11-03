"""Exact finite domains and relative rounds survive symbolic WS conversion."""
from fractions import Fraction

import pytest

from tilesight_for_tilelang.semantics.scheduling_plan.ws_dependency.contracts import MappedRelation
from tilesight_for_tilelang.semantics.scheduling_plan.ws_dependency.series import Series
from tilesight_for_tilelang.semantics.ws_projection.coordinates import (
    CoordinateMap, PhasedCoordinateMap, project_relation)


def relation(a, b, source_axis='generation', target_axis='producer'):
    return MappedRelation('flip', 'done', 'wait', 'done', source_axis, target_axis,
                          a, b, 'barrier_wait_completion')


def test_three_slot_reuse_parity_halves_keep_residue_and_distance():
    maps = {'generation': CoordinateMap('generation', 'ws', 3),
            'producer': CoordinateMap('producer', 'ws')}
    families = [(Series(0, 2, 21), Series(3, 6, 21)),
                (Series(1, 2, 21), Series(6, 6, 21))]
    projected = [project_relation(relation(a, b), maps, relation_ref=str(i))
                 for i, (a, b) in enumerate(families)]
    assert all(p.kind == 'periodic' and p.distance == 3 and not p.issues for p in projected)
    assert [p.source_domain.coordinates for p in projected] == [Series(0, 6, 21), Series(3, 6, 21)]
    assert all((p.source_event, p.target_event) == ('done', 'done') for p in projected)


def test_barrier_generation_offset_preserves_v_previous_round():
    # A consumer body's k refers to V[k-1]. The free flip releases producer k+1.
    maps = {'generation': CoordinateMap('generation', 'ws', 2, 1),
            'producer': CoordinateMap('producer', 'ws')}
    p = project_relation(relation(Series(0, 1, 31), Series(2, 2, 31)), maps, relation_ref='v')
    assert p.distance == 1 and p.source_domain.coordinates == Series(1, 2, 31)


def test_large_count_does_not_expand_and_exact_fraction_is_allowed():
    count = 10**12
    maps = {'generation': CoordinateMap('generation', 'ws', Fraction(1, 2)),
            'producer': CoordinateMap('producer', 'ws')}
    p = project_relation(relation(Series(0, 2, count), Series(2, 1, count)), maps, relation_ref='large')
    assert p.distance == 2 and p.source_domain.coordinates == Series(0, 1, count)
    assert not p.issues


def test_barrier_subgeneration_phase_is_preserved_without_rounding():
    maps = {'generation': PhasedCoordinateMap(
                'generation', 'ws', Fraction(1, 2), Fraction(1, 2)),
            'producer': CoordinateMap('producer', 'ws')}
    p = project_relation(relation(Series(0, 2, 32), Series(0, 1, 32)),
                         maps, relation_ref='phase')
    assert not p.issues and p.kind == 'periodic' and p.distance == 0
    assert p.source_domain.coordinates == Series(0, 1, 32)
    assert p.source_domain.phase == (1, 2)
    assert p.target_domain.phase == (0, 1)


def test_barrier_phase_must_be_constant_within_one_relation_family():
    maps = {'generation': PhasedCoordinateMap(
                'generation', 'ws', Fraction(1, 2)),
            'producer': CoordinateMap('producer', 'ws')}
    p = project_relation(relation(Series(0, 1, 4), Series(0, 1, 4)),
                         maps, relation_ref='alternating')
    assert p.kind == 'unresolved' and p.distance is None
    assert p.issues == (('coordinate_phase_varies', 'generation'),)


def test_once_event_remains_boundary_and_cannot_become_recurrent_zero_distance():
    maps = {'producer': CoordinateMap('producer', 'ws')}
    p = project_relation(relation(Series(0, 1, 1), Series(0, 1, 1), None), maps, relation_ref='init')
    assert p.kind == 'boundary' and p.distance is None
    assert p.source_domain.unit == 'one_time_event'


@pytest.mark.parametrize('maps,expected', [
    ({}, 'coordinate_axis_not_mapped'),
    ({'generation': CoordinateMap('generation', 'a'), 'producer': CoordinateMap('producer', 'b')},
     'coordinate_system_mismatch'),
    ({'generation': CoordinateMap('generation', 'ws', Fraction(1, 2)),
      'producer': CoordinateMap('producer', 'ws')}, 'coordinate_not_on_integer_lattice')])
def test_missing_mapping_or_incompatible_lattice_is_preserved(maps, expected):
    p = project_relation(relation(Series(1, 1, 4), Series(1, 1, 4)), maps, relation_ref='r')
    assert expected in {issue[0] for issue in p.issues}
    assert p.kind == 'unresolved' and p.distance is None
    assert p.original_domains == (('generation', Series(1, 1, 4)), ('producer', Series(1, 1, 4)))


def test_nonuniform_distance_is_unresolved_and_signed_distance_is_preserved():
    maps = {a: CoordinateMap(a, 'ws') for a in ('generation', 'producer')}
    varying = project_relation(relation(Series(0, 1, 4), Series(0, 2, 4)), maps, relation_ref='v')
    assert varying.issues == (('relative_distance_varies',),)
    backwards = project_relation(relation(Series(2, 1, 4), Series(1, 1, 4)), maps, relation_ref='b')
    assert backwards.distance == -1
    assert backwards.kind == 'periodic' and not backwards.issues


def test_empty_and_singleton_domains_do_not_invent_occurrences():
    maps = {'generation': CoordinateMap('generation', 'ws', Fraction(1, 2)),
            'producer': CoordinateMap('producer', 'ws')}
    empty = project_relation(relation(Series(1, 1, 0), Series(1, 1, 0)), maps, relation_ref='e')
    assert empty.kind == 'empty' and not empty.issues
    one = project_relation(relation(Series(2, 1, 1), Series(2, 1, 1)), maps, relation_ref='one')
    assert one.kind == 'point' and one.distance == 1 and not one.issues


def test_zero_stride_is_not_a_periodic_family_and_counts_must_match():
    maps = {a: CoordinateMap(a, 'ws') for a in ('generation', 'producer')}
    fanout = project_relation(relation(Series(0, 0, 4), Series(1, 1, 4)), maps, relation_ref='fanout')
    assert fanout.kind == 'degenerate' and fanout.distance is None
    assert fanout.source_domain.coordinates == Series(0, 0, 4)
    mismatch = project_relation(relation(Series(0, 1, 3), Series(1, 1, 4)), maps, relation_ref='bad')
    assert mismatch.issues == (('relation_coordinate_count_mismatch',),)


def test_two_consumers_remain_distinct_contributors_to_k_free():
    from dataclasses import replace
    maps = {'consumer': CoordinateMap('consumer', 'ws'),
            'generation': CoordinateMap('generation', 'ws', 2)}
    base = MappedRelation('consumer0', 'done', 'flip', 'done', 'consumer', 'generation',
                         Series(0, 2, 32), Series(0, 1, 32), 'arrival_contribution')
    projected = [project_relation(replace(base, source='consumer'+str(i)), maps, relation_ref=str(i))
                 for i in range(2)]
    assert {p.source for p in projected} == {'consumer0', 'consumer1'}
    assert all(p.distance == 0 and p.target == 'flip' for p in projected)
    wait = relation(Series(0, 1, 31), Series(2, 2, 31))
    release = project_relation(wait, {**maps, 'producer': CoordinateMap('producer', 'ws')}, relation_ref='k')
    assert release.distance == 2


def test_fraction_coefficients_never_accept_rounded_float():
    with pytest.raises(TypeError, match='exact rational'):
        CoordinateMap('a', 'ws', 0.5)
def test_one_time_generation_retains_source_axis_and_rejects_other_generations():
    import pytest
    from types import SimpleNamespace as NS
    from tilesight_for_tilelang.semantics.ws_projection.coordinates import OneTimeCoordinateMap, project_relation
    mapping = {'barrier:q': OneTimeCoordinateMap('barrier:q', 0)}
    r = NS(source='flip', source_event='done', target='wait', target_event='done',
        source_loop='barrier:q', target_loop=None,
        source_coordinates=Series(0, 1, 1), target_coordinates=Series(0, 1, 1), reason='wait')
    out = project_relation(r, mapping, relation_ref='q')
    assert out.kind == 'boundary' and not out.issues
    assert out.source_domain.source_axis == 'barrier:q'
    assert out.source_domain.kind == 'one_time'
    r.source_coordinates = Series(1, 1, 1)
    assert project_relation(r, mapping, relation_ref='q').issues == (('one_time_coordinate_mismatch', 'barrier:q'),)
    r.source_coordinates = Series(0, 0, 2)
    assert project_relation(r, mapping, relation_ref='q').issues
    with pytest.raises(ValueError):
        CoordinateMap('k', 'logical', unit='one_time_event')
