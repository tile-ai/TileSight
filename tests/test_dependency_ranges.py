from tilesight_for_tilelang.semantics.dependency_pass.geometry import Box
from tilesight_for_tilelang.semantics.dependency_pass.ranges import affine_envelope
from tilesight_for_tilelang.semantics.dependency_pass.relative import Affine, IntervalMap, SymbolicRegion
from tilesight_for_tilelang.semantics.dependency_pass.regional import (
    AccessEvent, Participants, FrontierItem, OrderingBasis, overlap, remainder)


def region(start, extent=1):
    return SymbolicRegion('s', 'v', (IntervalMap(start, extent),), frame_basis='test')


def test_affine_range_keeps_symbolic_map_and_negative_coefficients():
    r = region(Affine((('i', 16), ('j', 1))))
    assert affine_envelope(r, {'i': (0, 128), 'j': (0, 16)}).box == Box(((0, 2048),))
    assert r.dimensions[0].start.terms == (('i', 16), ('j', 1))
    assert affine_envelope(region(Affine((('i', -2),), 10)), {'i': (1, 4)}).box == Box(((4, 9),))
    assert affine_envelope(r, {'i': (0, 128)}).box is None


def event(name, mode, box=None, envelope=None):
    return FrontierItem.initial(AccessEvent(name, name, 's', 'v', mode, box,
        Participants('thread', Box(((0, 4),))), private=True, envelope=envelope))


def order(a, b, query):
    return OrderingBasis('common_participants', 'test')


def test_sparse_envelope_never_erases_old_versions():
    old = event('old', 'write', Box(((0, 16),)))
    sparse = event('even', 'write', envelope=Box(((0, 15),)))
    assert overlap(old, sparse).certainty == 'contained'
    assert remainder(old, sparse, order) == (old,)


def test_exact_full_cover_can_satisfy_symbolic_read_without_partial_subtraction():
    read = event('read', 'read', envelope=Box(((0, 16),)))
    full = event('full', 'write', Box(((0, 16),)))
    partial = event('partial', 'write', Box(((0, 8),)))
    assert remainder(read, full, order, cover_before=True) == ()
    assert remainder(read, partial, order, cover_before=True) == (read,)
    assert overlap(read, event('disjoint', 'write', Box(((16, 32),)))) is None
