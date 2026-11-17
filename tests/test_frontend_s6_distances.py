"""Minimum-distance policy checked against finite difference-set oracles."""
from itertools import product
from tilesight_for_tilelang.frontend.dependency.distances import minimum_possible, intersect_families
from tilesight_for_tilelang.semantics.dependency_pass.relative import DistanceFamily, RelativeOverlap


def span(first, step, count):
    return dict(first=first, step=step, count=count)


def test_partial_family_is_not_replaced_by_one():
    for step in (2, 3, 128):
        r = RelativeOverlap('unresolved', DistanceFamily(step, step*2, step), ('retained_coordinates_not_equated',))
        selected = minimum_possible(r, step*2+1, lambda _: False)
        assert selected.distance == step and selected.status == 'selected'
    assert minimum_possible(RelativeOverlap('unresolved'), 8, lambda _: False).distance == 1
    assert minimum_possible(RelativeOverlap('empty'), 8, lambda _: False).status == 'empty'


def test_partial_and_bounded_families_are_intersected():
    assert intersect_families(DistanceFamily(3, 12, 3), DistanceFamily(2, 8, 2), 16) == DistanceFamily(6, 6, 6, 16)
    assert intersect_families(DistanceFamily(2, 8, 2), DistanceFamily(3, 9, 2), 16) is None


def test_finite_difference_holes_and_large_singleton_gap():
    r = RelativeOverlap('unresolved')
    # gcd hull includes 2,6,8; actual positive differences are only 4,10.
    a, b = span(0, 10, 2), span(4, 6, 2)
    assert minimum_possible(r, 12, lambda _: False, source=a, target=b).distance == 4
    assert minimum_possible(r, 12, lambda d: d==4, source=a, target=b).distance == 10
    selected = minimum_possible(r, 10**9+1, lambda _: False, source=span(0,1,1), target=span(10**9,1,1))
    assert selected.distance == 10**9 and selected.checks == 1


def test_empty_and_budget_exhausted_are_distinct():
    r = RelativeOverlap('unresolved', DistanceFamily(3, 12, 3))
    assert minimum_possible(r, 16, lambda _: True).status == 'empty'
    s = minimum_possible(r, 16, lambda _: True, budget=2)
    assert s.status == 'budget_exhausted' and s.distance is None


def test_sparse_selection_matches_exhaustive_small_domain_oracle():
    spans = [span(*p) for p in product(range(3), range(1,5), range(1,4))]
    families = [None, DistanceFamily(2,14,2), DistanceFamily(3,15,3)]
    for a,b,family in product(spans,spans,families):
        possible = sorted({b['first']+j*b['step']-a['first']-i*a['step']
            for i in range(a['count']) for j in range(b['count'])
            if 0 < b['first']+j*b['step']-a['first']-i*a['step'] < 16})
        expected = next((d for d in possible if (family is None or family.contains(d)) and d != 4), None)
        got = minimum_possible(RelativeOverlap('unresolved',family),16,lambda d:d==4,source=a,target=b)
        assert got.distance == expected, (a,b,family,got,expected)
