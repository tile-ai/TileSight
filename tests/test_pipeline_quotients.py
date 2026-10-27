"""Quotient coordinates preserve symbol identity and distinguish may from must."""
from dataclasses import replace

import pytest
from conftest import needs_tilelang
from tilesight_for_tilelang.semantics.dependency_pass.relative import Affine, Modulo, IntervalMap, SymbolicRegion
from tilesight_for_tilelang.semantics.scheduling_plan.access_regions.coordinates import (
    QuotientTerm, QuotientSum, combine, add, scale, symbols, shift, bounds, parse_coordinate)
from tilesight_for_tilelang.semantics.scheduling_plan.access_regions.footprints import (
    CoordinateDomain, element_footprint, may_bound)
from tilesight_for_tilelang.semantics.scheduling_plan.access_regions.geometry import intersect_regions, subtract_region


def quotient(symbol='i', divisor=32):
    return combine(Affine(), (QuotientTerm(Affine(((symbol, 1),)), divisor),))


def value(expr, bindings):
    if isinstance(expr, Affine):
        return expr.constant + sum(bindings[s] * c for s, c in expr.terms)
    if isinstance(expr, Modulo):
        return value(expr.value, bindings) % expr.modulus
    return value(expr.base, bindings) + sum(
        q.coefficient * (value(q.numerator, bindings) // q.divisor) for q in expr.quotients)


def test_constant_division_and_negative_floor():
    for n in range(-70, 71):
        result = combine(Affine(), (QuotientTerm(Affine(constant=n), 32),))
        assert value(result, {}) == n // 32
    result = combine(Affine(), (QuotientTerm(Affine((('k', 64),), -1), 32),))
    assert result == Affine((('k', 2),), -1)


def test_quotient_add_scale_shift_keeps_time_symbol():
    expr = add(Affine((('k', 2),)), quotient())
    assert symbols(expr) == {'k', 'i'}
    shifted = shift(expr, 'k', 3)
    for k in range(4):
        for i in range(-33, 65):
            assert value(shifted, {'k': k, 'i': i}) == value(expr, {'k': k + 3, 'i': i})
    assert value(scale(expr, -2), {'k': 5, 'i': 33}) == -22


def test_correlated_modulo_quotient_is_not_a_rectangular_write():
    dims = (IntervalMap(Modulo(Affine((('i', 1),)), 32), 1), IntervalMap(quotient(), 1))
    source = SymbolicRegion('S', 'S', dims, frame_basis='checked')
    # Only 33 points: quotient=1 occurs only with remainder=0.
    region = element_footprint(source, (CoordinateDomain('i', 'element', 0, 33, 'loop', True),))
    assert region.dimensions == dims
    outer = may_bound(region)
    assert tuple(d.extent for d in outer.dimensions) == (32, 2)
    missing = SymbolicRegion('S', 'S', (IntervalMap(Affine(constant=31), 1),
                                       IntervalMap(Affine(constant=1), 1)), frame_basis='checked')
    assert subtract_region(missing, region) == (missing,)
    assert not intersect_regions(missing, region).left_covered
    assert subtract_region(region, outer) == ()  # An actual rectangle covers the outer bound.


def test_quotient_identity_requires_equated_input_coordinates():
    a = SymbolicRegion('S', 'S', (IntervalMap(quotient('tx'), 1),), frame_basis='checked')
    assert intersect_regions(a, a).status == 'unknown'
    assert intersect_regions(a, a, equal_symbols=('tx',)).status == 'exact'


def test_mixed_time_quotient_never_samples_time_to_get_width():
    domain = {'tx': CoordinateDomain('tx', 'thread', 0, 32, 'thread', False)}
    expr = combine(Affine(), (QuotientTerm(Affine((('k', 1), ('tx', 1))), 32),))
    assert bounds(expr, domain) is None
    expr = combine(Affine(), (QuotientTerm(Affine((('k', 32), ('tx', 1)), -2), 32),))
    lo, width = bounds(expr, domain)
    assert lo == Affine((('k', 1),), -1) and width == 1
    for k in range(-4, 4):
        for tx in range(32):
            assert value(lo, {'k': k}) <= value(expr, {'k': k, 'tx': tx}) <= value(lo, {'k': k}) + width


@needs_tilelang
def test_native_quotient_parser_matches_group_conv_address():
    from tilelang import tvm
    t = tvm.tirx
    k, i = t.Var('k_iter', 'int32'), t.Var('k', 'int32')
    expr, reasons = parse_coordinate(k * 2 + i // 32, {k: 'k', i: 'i'})
    assert not reasons and isinstance(expr, QuotientSum)
    for ki in range(3):
        for j in range(64):
            assert value(expr, {'k': ki, 'i': j}) == ki * 2 + j // 32
    assert parse_coordinate(i // k, {k: 'k', i: 'i'})[1] == ('coordinate_divisor_unresolved',)
