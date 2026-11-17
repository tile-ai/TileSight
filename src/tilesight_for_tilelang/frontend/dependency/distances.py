"""Minimum possible positive distance, independent of ordinary/WS parsers.

Precision labels never discard a partial family. Finite occurrence pairing is
checked separately from congruences; a difference hull can contain holes.
"""
from dataclasses import dataclass
from math import gcd
from ...semantics.dependency_pass.relative import DistanceFamily


def congruence(a, p, b, q):
    common = gcd(p, q)
    if (b-a) % common:
        return None
    modulus = q // common
    advance = 0 if modulus == 1 else (b-a)//common * pow(p//common, -1, modulus) % modulus
    period = p * modulus
    return (a+p*advance) % period, period


def intersect_families(left, right, extent):
    """None inputs mean unrestricted; None output means an empty intersection."""
    first, last, residue, step = 1, extent-1, 0, 1
    for family in (left, right):
        if family is None:
            continue
        first = max(first, family.first)
        if family.last is not None:
            last = min(last, family.last)
        common = congruence(residue, step, family.first, family.step)
        if common is None:
            return None
        residue, step = common
    first = residue + (first-residue+step-1)//step*step
    last = first + (last-first)//step*step
    return DistanceFamily(first, last, step, extent) if first <= last else None


def span_last(span):
    return span['first'] + (span['count']-1)*span['step']


def paired(source, target, distance):
    """Existence of a finite source i and target i+d, without enumerating i."""
    lo = max(source['first'], target['first']-distance)
    hi = min(span_last(source), span_last(target)-distance)
    if lo > hi:
        return False
    common = congruence(source['first'], source['step'], target['first']-distance, target['step'])
    if common is None:
        return False
    residue, step = common
    return residue + (lo-residue+step-1)//step*step <= hi


@dataclass(frozen=True)
class Selection:
    status: str  # selected | empty | budget_exhausted
    distance: int | None = None
    checks: int = 0


def minimum_possible(result, extent, disjoint, *, source=None, target=None, budget=4096):
    """Select the first admissible distance not disproved by the caller.

Only negative proofs reject a pair. Unknown address precision remains possible.
Budget bounds proof work, not loop size, and never invents a fallback distance.
"""
    if result.status == 'empty' or extent < 2:
        return Selection('empty')
    family = intersect_families(result.family, None, extent)
    if family is None:
        return Selection('empty')
    if (source is None) != (target is None):
        raise ValueError('source and target occurrence domains must be supplied together')
    if source is not None:
        if source['count'] <= 0 or target['count'] <= 0:
            return Selection('empty')
        lo = max(1, target['first']-span_last(source))
        hi = min(extent-1, span_last(target)-source['first'])
        if lo > hi:
            return Selection('empty')
        # Singleton progressions impose their actual fixed coordinate, not an
        # artificial step=1 that would destroy the other side's congruence.
        step = gcd(source['step'] if source['count']>1 else 0,
                   target['step'] if target['count']>1 else 0)
        delta = target['first']-source['first']
        if step == 0:
            if not family.contains(delta):
                return Selection('empty')
            lo = hi = delta
            step = 1
        lo = delta + (lo-delta+step-1)//step*step
        hi = lo + (hi-lo)//step*step
        if lo > hi:
            return Selection('empty')
        family = intersect_families(family, DistanceFamily(lo, hi, step, extent), extent)
        if family is None:
            return Selection('empty')
    checks = 0
    for distance in range(family.first, family.last+1, family.step):
        if checks >= budget:
            return Selection('budget_exhausted', checks=checks)
        checks += 1
        if source is not None and not paired(source, target, distance):
            continue
        if not disjoint(distance):
            return Selection('selected', distance, checks)
    return Selection('empty', checks=checks)
