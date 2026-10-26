"""Same-round symbolic region algebra; no source parser or iteration solver.

Only coordinates explicitly equated by the caller can cancel between accesses.
In particular, shared-memory accesses may come from different thread lanes.
"""
from dataclasses import dataclass, replace

from ..dependency_pass.geometry import Box, intersection, subtract
from ..dependency_pass.relative import Affine, Modulo


@dataclass(frozen=True)
class RegionIntersection:
    status: str  # exact | empty | unknown
    left: object = None
    right: object = None
    reason: str = ''


def _empty(region):
    return any(d.extent == 0 for d in region.dimensions)


def _boxes(left, right, equal_symbols):
    """Place both regions in left's symbolic coordinate frame."""
    if _empty(left) or _empty(right):
        return 'empty', None, None, ''
    if left.storage is not None and right.storage is not None and left.storage != right.storage:
        return 'empty', None, None, ''
    if (left.storage is None or right.storage is None or left.view is None or
            left.view != right.view or not left.frame_basis or not right.frame_basis or
            len(left.dimensions) != len(right.dimensions)):
        return 'unknown', None, None, 'coordinate_frame_unresolved'
    if left.reasons or right.reasons:
        return 'unknown', None, None, 'region_geometry_unresolved'
    equal_symbols = frozenset(equal_symbols)
    a_bounds, b_bounds = [], []
    for a, b in zip(left.dimensions, right.dimensions):
        if a.extent is None or b.extent is None or a.reasons or b.reasons:
            return 'unknown', None, None, 'region_extent_or_coordinate_unresolved'
        if isinstance(a.start, Affine) and isinstance(b.start, Affine):
            if a.start.terms != b.start.terms or not {k for k, _ in a.start.terms} <= equal_symbols:
                return 'unknown', None, None, 'coordinate_values_not_equated'
            delta = b.start.constant - a.start.constant
        elif isinstance(a.start, Modulo) and isinstance(b.start, Modulo):
            if a.extent != 1 or b.extent != 1 or a.start.modulus != b.start.modulus:
                return 'unknown', None, None, 'modular_regions_not_comparable'
            if (a.start.value.terms != b.start.value.terms or
                    not {k for k, _ in a.start.value.terms} <= equal_symbols):
                return 'unknown', None, None, 'coordinate_values_not_equated'
            if (b.start.value.constant - a.start.value.constant) % a.start.modulus:
                return 'empty', None, None, ''
            delta = 0
        else:
            return 'unknown', None, None, 'coordinate_forms_not_comparable'
        a_bounds.append((0, a.extent))
        b_bounds.append((delta, delta + b.extent))
    return 'exact', Box(tuple(a_bounds)), Box(tuple(b_bounds)), ''


def _slice(region, box):
    dimensions = []
    for dimension, (lo, hi) in zip(region.dimensions, box.bounds):
        start = dimension.start
        if isinstance(start, Affine):
            start = start.add(Affine(constant=lo))
        elif lo != 0 or hi != 1:
            raise ValueError('modular slice must be the complete unit slot')
        dimensions.append(replace(dimension, start=start, extent=hi - lo))
    return replace(region, dimensions=tuple(dimensions))


def intersect_regions(left, right, *, equal_symbols=()):
    status, a, b, reason = _boxes(left, right, equal_symbols)
    if status != 'exact':
        return RegionIntersection(status, reason=reason)
    common = intersection(a, b)
    if common is None:
        return RegionIntersection('empty')
    in_right = Box(tuple((lo - origin, hi - origin)
                         for (lo, hi), (origin, _) in zip(common.bounds, b.bounds)))
    return RegionIntersection('exact', _slice(left, common), _slice(right, in_right))


def subtract_region(left, right, *, equal_symbols=()):
    """Keep all of left if coverage cannot be established; never guess a kill."""
    status, a, b, _ = _boxes(left, right, equal_symbols)
    if status != 'exact':
        return () if _empty(left) else (left,)
    return tuple(_slice(left, piece) for piece in subtract(a, b))
