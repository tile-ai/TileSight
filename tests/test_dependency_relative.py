"""Finite trace geometry is a test oracle only; no reaching-writer claim."""
from itertools import product
import random
import pytest
from tilesight_for_tilelang.semantics.dependency_pass.relative import (
    Affine, Modulo, IntervalMap, SymbolicRegion, DistanceFamily, relative_overlap)


def region(*dimensions, view='view', storage='S'):
    return SymbolicRegion(storage, view, dimensions, frame_basis='test injective integer coordinates')


def interval(a=1, c=0, size=1, modulus=None, retained=()):
    value = Affine((('k', a), *retained), c)
    return IntervalMap(value if modulus is None else Modulo(value, modulus), size)


def values(start, env):
    linear = start.value if isinstance(start, Modulo) else start
    value = linear.constant + sum(env[key] * coefficient for key, coefficient in linear.terms)
    return value % start.modulus if isinstance(start, Modulo) else value


def overlaps(left, right, i, j, retained=(), minimum=0):
    # Independent brute-force oracle over tiny point sets and concrete iterations.
    a = dict(retained, k=minimum+i); b = dict(retained, k=minimum+j)
    return all(set(range(values(x.start, a), values(x.start, a)+x.extent)) &
               set(range(values(y.start, b), values(y.start, b)+y.extent))
               for x, y in zip(left.dimensions, right.dimensions))


def test_offsets_invariant_and_slot_reuse():
    for offset in (1, 2, 17):
        result = relative_overlap(region(interval()), region(interval(c=-offset)), 'k', trip_count=30)
        assert result.status == 'exact'
        assert result.family == DistanceFamily(offset, offset, 1, 30)
        assert result.family.source_domain(offset) == (0, 30-offset)
    assert relative_overlap(region(interval()), region(interval()), 'k').status == 'empty'
    invariant = relative_overlap(region(interval(a=0)), region(interval(a=0)), 'k')
    assert invariant.family == DistanceFamily(1, None)
    slots = relative_overlap(region(interval(modulus=3)), region(interval(modulus=3)), 'k', trip_count=11)
    assert slots.family == DistanceFamily(3, 9, 3, 11)
    # Geometry says all these distances may alias; it does NOT choose a producer.
    assert slots.family.contains(6) and not slots.family.contains(4)


@pytest.mark.parametrize('trips', [0, 1])
def test_no_positive_distance_for_zero_or_one_iteration(trips):
    assert relative_overlap(region(interval(a=0)), region(interval(a=0)), 'k', trip_count=trips).status == 'empty'


def test_empty_dimension_and_unknown_geometry():
    empty = region(interval(a=0, size=0))
    assert relative_overlap(empty, region(interval(a=0, c=-1, size=2)), 'k').status == 'empty'
    unknown = IntervalMap(None, None, ('test_unknown',))
    unresolved = relative_overlap(region(unknown), region(interval()), 'k', trip_count=4)
    assert unresolved.status == 'unresolved' and unresolved.family == DistanceFamily(1, 3, trip_count=4)
    assert relative_overlap(region(unknown, interval(a=0)), region(unknown, interval(a=0, c=8)), 'k').status == 'empty'
    # A possible alias view cannot use index disjointness to prune physical addresses.
    assert relative_overlap(region(interval(a=0)), region(interval(a=0, c=8), view='alias'), 'k').status == 'unresolved'
    assert relative_overlap(region(unknown), region(unknown, storage='Other'), 'k').status == 'empty'


def test_modular_gcd_and_non_coprime_crt():
    impossible = relative_overlap(region(interval(a=2, modulus=4)), region(interval(a=2, c=1, modulus=4)), 'k')
    assert impossible.status == 'empty'
    possible = relative_overlap(region(interval(modulus=4), interval(modulus=6)),
                                region(interval(c=-2, modulus=4), interval(c=-2, modulus=6)), 'k')
    assert possible.family == DistanceFamily(2, None, 12)
    impossible = relative_overlap(region(interval(modulus=4), interval(modulus=6)),
                                  region(interval(c=-1, modulus=4), interval(c=-2, modulus=6)), 'k')
    assert impossible.status == 'empty'
    wide = relative_overlap(region(interval(modulus=3, size=2)), region(interval(modulus=3)), 'k')
    assert wide.status == 'unresolved' and 'modular_region_unresolved' in wide.reasons


def test_thread_identity_does_not_equal_same_participant():
    access = region(interval(a=4, retained=(('tx', 1),)))
    result = relative_overlap(access, access, 'k', trip_count=8)
    assert result.status == 'unresolved' and result.family.contains(1)
    # i=0, tx_source=4; j=1, tx_target=0. Both address 4.
    assert values(access.dimensions[0].start, {'k': 0, 'tx': 4}) == values(access.dimensions[0].start, {'k': 1, 'tx': 0})
    same_thread = relative_overlap(access, access, 'k', trip_count=8, equal_symbols=('tx',))
    assert same_thread.status == 'empty'


def test_unknown_constraints_do_not_poison_proved_disjoint_dimensions():
    a = region(interval(), interval(a=0))
    b = region(interval(a=2), interval(a=0, c=5))
    assert relative_overlap(a, b, 'k').status == 'empty'
    unresolved = relative_overlap(region(interval()), region(interval(a=2)), 'k', trip_count=8)
    assert unresolved.status == 'unresolved' and 'iteration_coefficients_differ' in unresolved.reasons


def test_random_affine_and_modular_families_match_all_iteration_pairs():
    rng = random.Random(731)
    for _ in range(500):
        pairs = []
        for dim in range(rng.randrange(1, 4)):
            slope = rng.randrange(-4, 5)
            modulus = rng.choice((None, None, 1, 2, 3, 4, 6))
            retained = (('outer', rng.randrange(-2, 3)),)
            pairs.append(tuple(interval(slope, rng.randrange(-8, 9),
                                        rng.randrange(0, 5) if modulus is None else 1, modulus, retained)
                               for _ in range(2)))
        left, right = region(*(p[0] for p in pairs)), region(*(p[1] for p in pairs))
        trips, minimum = rng.randrange(0, 14), rng.randrange(-5, 6)
        result = relative_overlap(left, right, 'k', trip_count=trips, equal_symbols=('outer',))
        assert result.status in ('empty', 'exact')
        for outer in (-3, 0, 5):
            expected = {(i, j) for i, j in product(range(trips), repeat=2)
                        if i < j and overlaps(left, right, i, j, (('outer', outer),), minimum)}
            actual = {(i, j) for i, j in product(range(trips), repeat=2)
                      if i < j and result.family is not None and result.family.contains(j-i)}
            assert actual == expected


def test_large_period_is_algebraic_not_residue_enumeration():
    m, n = 1_000_000_007, 1_000_000_009
    result = relative_overlap(region(interval(modulus=m), interval(modulus=n)),
                              region(interval(modulus=m), interval(modulus=n)), 'k')
    assert result.family == DistanceFamily(m*n, None, m*n)


def test_unknown_storage_map_does_not_use_logical_disjointness():
    unknown_frame = SymbolicRegion('S', 'view', (interval(),))
    result = relative_overlap(unknown_frame, unknown_frame, 'k', trip_count=8)
    assert result.status == 'unresolved' and result.family.contains(1)
