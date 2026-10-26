"""P1-owned coordinate images: bounds never become must-write sets."""
from dataclasses import replace
import pytest

from tilesight_for_tilelang.semantics.dependency_pass.relative import Affine, Modulo, IntervalMap, SymbolicRegion
from tilesight_for_tilelang.semantics.scheduling_plan.access_regions.footprints import (
    CoordinateDomain, element_footprint, may_bound)
from tilesight_for_tilelang.semantics.scheduling_plan.access_regions.geometry import intersect_regions, subtract_region
from tilesight_for_tilelang.semantics.scheduling_plan.pipeline_state import ForwardMemoryState, MemoryUse
from tilesight_for_tilelang.semantics.scheduling_plan.pipeline_recurrence import close_memory_recurrence, shift_region


def region(*dims):
    return SymbolicRegion('S', 'S', tuple(IntervalMap(start, size) for start, size in dims), frame_basis='test')


def domain(symbol='j', size=8, *, complete=True, role='element'):
    return CoordinateDomain(symbol, role, 0, size, 'p1', complete)


@pytest.mark.parametrize('coefficient,extent,expected', [(1, 1, (0, 8)), (-1, 1, (-7, 8)), (2, 2, (0, 16))])
def test_contiguous_element_images(coefficient, extent, expected):
    image = element_footprint(region((Affine((('j', coefficient),)), extent)), (domain(),))
    assert (image.dimensions[0].start.constant, image.dimensions[0].extent) == expected
    assert not image.dimensions[0].start.terms


def test_sparse_and_correlated_images_are_not_promoted():
    sparse = element_footprint(region((Affine((('j', 2),)), 1)), (domain(),))
    whole = region((Affine(), 16))
    assert sparse.dimensions[0].start.terms
    assert may_bound(sparse).dimensions[0].extent == 15
    assert subtract_region(whole, sparse) == (whole,)
    diagonal = element_footprint(region((Affine((('j', 1),)), 1), (Affine((('j', 1),)), 1)), (domain(),))
    assert all(d.start.terms for d in diagonal.dimensions)


@pytest.mark.parametrize('other', [Modulo(Affine((('j', 1),)), 2), None])
def test_modular_or_unknown_dimension_cannot_hide_correlation(other):
    image = element_footprint(region((Affine((('j', 1),)), 1), (other, 1)), (domain(size=4),))
    assert image.dimensions[0].start.terms == (('j', 1),)


@pytest.mark.parametrize('fact', [domain(complete=False), domain(size=None), domain(role='thread')])
def test_incomplete_or_thread_domain_does_not_become_must_write(fact):
    image = element_footprint(region((Affine((('j', 1),)), 1)), (fact,))
    assert image.dimensions[0].start.terms


def test_pipeline_axis_and_private_owner_correlation_survive():
    image = element_footprint(region((Affine((('k', 8), ('j', 1))), 1)), (domain(),))
    assert image.dimensions[0].start.terms == (('k', 8),)
    assert image.dimensions[0].extent == 8
    private = element_footprint(region((Affine((('tx', 1),)), 1), (Affine((('tx', 1), ('j', 1))), 1)),
                                (domain(), domain('tx', 128, role='thread')))
    assert private.dimensions[0].start.terms == (('tx', 1),)
    assert private.dimensions[1].start.terms == (('tx', 1),)


def test_directional_containment_and_frontier_closure():
    full = region((Affine(), 1024))
    point = element_footprint(region((Affine((('tx', 8),), 7), 1)), (domain('tx', 128, role='thread'),))
    overlap = intersect_regions(full, point)
    assert overlap.status == 'contained' and overlap.right_covered and not overlap.left_covered
    assert subtract_region(point, full) == ()
    assert subtract_region(full, point) == (full,)
    state = ForwardMemoryState(equal_symbols=('k',))
    state.process('copy', writes=(MemoryUse(full, 'copy'),))
    state.process('read', reads=(MemoryUse(point, 'read'),))
    assert not state.snapshot().incoming_reads
    assert not state.snapshot().findings
    closure = close_memory_recurrence(state.snapshot(), 'k', trip_count=8)
    assert not closure.findings
    assert not closure.remainders
    assert {(r.source, r.target, r.distance) for r in closure.relations} == {('copy', 'copy', 1), ('read', 'copy', 1)}


def test_bounds_are_recomputed_after_shift_and_slice():
    image = element_footprint(region((Affine((('k', 8), ('tx', 2))), 1)), (domain('tx', 4, role='thread'),))
    shifted = shift_region(image, 'k', -2)
    assert may_bound(shifted).dimensions[0].start.constant == -16
    sliced = replace(shifted, dimensions=(IntervalMap(Affine((('k', 8), ('tx', 2)), -15), 0),))
    assert may_bound(sliced).dimensions[0].extent == 0
    assert may_bound(sliced).dimensions[0].start.constant == -15


def test_sparse_bound_distance_family_is_not_silently_closed():
    sparse = element_footprint(region((Affine((('k', 3), ('j', 2))), 1)), (domain(size=4),))
    point = region((Affine((('k', 3),)), 1))
    state = ForwardMemoryState(equal_symbols=('k',))
    state.process('read', reads=(MemoryUse(point, 'read'),))
    state.process('write', writes=(MemoryUse(sparse, 'write'),))
    result = close_memory_recurrence(state.snapshot(), 'k', trip_count=8)
    assert any(f.reason == 'bounded_distance_family_unclosed' for f in result.findings)
    assert any(r.kind == 'RAW' for r in result.remainders)
