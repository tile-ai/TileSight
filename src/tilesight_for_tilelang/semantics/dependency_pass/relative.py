"""Relative-iteration address geometry, not reaching-version or scheduling edges.

All coefficients are mathematical integers. Native callers must first validate
finite-width arithmetic. No loop iterations, addresses or residues are enumerated.
"""
from dataclasses import dataclass
from math import gcd


@dataclass(frozen=True)
class Affine:
    terms: tuple = ()  # Stable symbol identity -> integer coefficient.
    constant: int = 0

    def __post_init__(self):
        ids = [key for key, _ in self.terms]
        if (type(self.constant) is not int or len(ids) != len(set(ids)) or
                any(not isinstance(key, str) or type(value) is not int for key, value in self.terms)):
            raise ValueError('affine forms require unique symbol identities and integer coefficients')
        object.__setattr__(self, 'terms', tuple(sorted((key, value) for key, value in self.terms if value)))

    def scale(self, factor):
        return Affine(tuple((key, value * factor) for key, value in self.terms), self.constant * factor)

    def add(self, other):
        terms = dict(self.terms)
        for key, value in other.terms:
            terms[key] = terms.get(key, 0) + value
        return Affine(tuple(terms.items()), self.constant + other.constant)


@dataclass(frozen=True)
class Modulo:
    value: Affine
    modulus: int

    def __post_init__(self):
        if type(self.modulus) is not int or self.modulus <= 0:
            raise ValueError('slot modulus must be a positive constant integer')


@dataclass(frozen=True)
class IntervalMap:
    start: Affine | Modulo | None
    extent: int | None
    reasons: tuple = ()

    def __post_init__(self):
        if self.extent is not None and (type(self.extent) is not int or self.extent < 0):
            raise ValueError('region extent must be nonnegative or explicitly unknown')


@dataclass(frozen=True)
class SymbolicRegion:
    storage: str | None
    view: str | None
    dimensions: tuple
    reasons: tuple = ()
    frame_basis: str = ''  # Why logical coordinates form an injective storage map.


@dataclass(frozen=True)
class DistanceFamily:
    """Inclusive arithmetic progression of positive ordinal distances."""
    first: int
    last: int | None
    step: int = 1
    trip_count: int | None = None

    def __post_init__(self):
        if (type(self.first) is not int or self.first < 1 or type(self.step) is not int or self.step < 1 or
                self.last is not None and (type(self.last) is not int or self.last < self.first or
                                           (self.last - self.first) % self.step)):
            raise ValueError('invalid distance progression')
        if self.trip_count is not None and (type(self.trip_count) is not int or self.trip_count < 0):
            raise ValueError('trip count must be nonnegative or unknown')
        if self.trip_count is not None and (self.last is None or self.last >= self.trip_count):
            raise ValueError('distance family must stay inside its iteration domain')

    def contains(self, distance):
        return (distance >= self.first and (self.last is None or distance <= self.last) and
                (distance - self.first) % self.step == 0)

    def source_domain(self, distance):
        """Half-open source ordinal domain; unknown trip count has no fixed end."""
        if not self.contains(distance):
            return (0, 0)
        return (0, None if self.trip_count is None else self.trip_count - distance)


@dataclass(frozen=True)
class RelativeOverlap:
    status: str  # empty | exact | unresolved; exact is geometry, not dependence.
    family: DistanceFamily | None = None
    reasons: tuple = ()


def _crt(residue, period, other, modulus):
    common = gcd(period, modulus)
    if (other - residue) % common:
        return None
    reduced = modulus // common
    advance = 0 if reduced == 1 else ((other - residue) // common * pow(period // common, -1, reduced)) % reduced
    new_period = period * reduced
    return (residue + period * advance) % new_period, new_period


def relative_overlap(source, target, axis, *, trip_count=None, equal_symbols=()):
    """Address intersection at i and i+d, qualified by explicit equal-symbol facts.

    Non-axis symbols are independent on the two sides unless equal_symbols says
    otherwise. In particular, shared addresses can be accessed by different tx.
    Conditions/participants are NOT intersected by this geometry-only helper.
    """
    if trip_count is not None and (type(trip_count) is not int or trip_count < 0):
        raise ValueError('trip count must be nonnegative or unknown')
    if (trip_count is not None and trip_count < 2 or
            any(d.extent == 0 for d in (*source.dimensions, *target.dimensions))):
        return RelativeOverlap('empty')
    if source.storage is not None and target.storage is not None and source.storage != target.storage:
        return RelativeOverlap('empty')
    lower, upper, residue, period = 1, None if trip_count is None else trip_count - 1, 0, 1
    reasons = list(source.reasons + target.reasons)
    if (source.storage is None or source.storage != target.storage or source.view is None or
            source.view != target.view or len(source.dimensions) != len(target.dimensions) or
            not source.frame_basis or not target.frame_basis):
        return RelativeOverlap('unresolved', DistanceFamily(lower, upper, trip_count=trip_count),
                               tuple(dict.fromkeys((*reasons, 'coordinate_frame_unresolved'))))
    equal_symbols = frozenset(equal_symbols)
    for left, right in zip(source.dimensions, target.dimensions):
        reasons.extend(left.reasons + right.reasons)
        if left.start is None or right.start is None or left.extent is None or right.extent is None:
            reasons.append('dimension_map_unresolved')
            continue
        modular = isinstance(left.start, Modulo) and isinstance(right.start, Modulo)
        if modular:
            if left.start.modulus != right.start.modulus or left.extent != 1 or right.extent != 1:
                reasons.append('modular_region_unresolved')
                continue
            a, b = left.start.value, right.start.value
        elif isinstance(left.start, Affine) and isinstance(right.start, Affine):
            a, b = left.start, right.start
        else:
            reasons.append('coordinate_forms_differ')
            continue
        source_terms, target_terms = dict(a.terms), dict(b.terms)
        slope, other_slope = source_terms.pop(axis, 0), target_terms.pop(axis, 0)
        if slope != other_slope:
            reasons.append('iteration_coefficients_differ')
            continue
        if source_terms != target_terms or not set(source_terms) <= equal_symbols:
            reasons.append('retained_coordinates_not_equated')
            continue
        delta = a.constant - b.constant
        if modular:
            modulus = left.start.modulus
            common = gcd(slope, modulus)
            if delta % common:
                return RelativeOverlap('empty')
            modulus //= common
            solved = 0 if modulus == 1 else (delta // common * pow(slope // common, -1, modulus)) % modulus
            combined = _crt(residue, period, solved, modulus)
            if combined is None:
                return RelativeOverlap('empty')
            residue, period = combined
        else:
            # Integer form of delta-right.extent < slope*d < delta+left.extent.
            lo, hi = delta - right.extent + 1, delta + left.extent - 1
            if slope == 0:
                if not lo <= 0 <= hi:
                    return RelativeOverlap('empty')
                continue
            if slope < 0:
                slope, lo, hi = -slope, -hi, -lo
            lower = max(lower, -(-lo // slope))
            bound = hi // slope
            upper = bound if upper is None else min(upper, bound)
    first = lower + (residue - lower) % period
    if upper is not None and first > upper:
        return RelativeOverlap('empty')
    last = None if upper is None else upper - (upper - residue) % period
    return RelativeOverlap('unresolved' if reasons else 'exact',
        DistanceFamily(first, last, period, trip_count), tuple(dict.fromkeys(reasons)))
