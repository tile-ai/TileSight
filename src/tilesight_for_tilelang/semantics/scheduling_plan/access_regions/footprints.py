"""Affine images of P1 element/thread domains, separate from relative time axes."""
from dataclasses import dataclass, replace
from collections import Counter

from ...dependency_pass.relative import Affine, Modulo, SymbolicRegion
from .coordinates import QuotientSum, bounds


@dataclass(frozen=True)
class CoordinateDomain:
    symbol: str
    role: str  # element | thread (never Pipeline or outer temporal axes)
    lower: int | None
    upper: int | None
    source: str
    complete: bool = False


@dataclass(frozen=True)
class AccessRegion(SymbolicRegion):
    coordinate_domains: tuple = ()
    # Audit-only source coordinates. Geometry never reads these after slicing.
    source_dimensions: tuple = ()


def _known(domain):
    return domain.lower is not None and domain.upper is not None and domain.upper >= domain.lower


def element_footprint(region, domains):
    """Promote only proven rectangular, contiguous element-domain images."""
    domains = tuple(domains)
    result = AccessRegion(region.storage, region.view, region.dimensions, region.reasons,
                          region.frame_basis, domains, region.dimensions)
    if region.reasons or not region.frame_basis:
        return result
    eligible = {d.symbol: d for d in domains if d.role == 'element' and d.complete and _known(d)}
    coordinates = tuple(dim.start.value if isinstance(dim.start, Modulo) else dim.start
                        for dim in region.dimensions)
    if not all(isinstance(value, Affine) for value in coordinates):
        return result  # Independence is unknown when a coordinate cannot be inspected.
    uses = Counter(key for value in coordinates for key, _ in value.terms)
    if any(d.upper == d.lower for d in eligible.values()):
        return replace(result, dimensions=tuple(replace(dim, extent=0) for dim in region.dimensions))
    dimensions = []
    for dim in region.dimensions:
        if dim.reasons or dim.extent is None or not isinstance(dim.start, Affine):
            dimensions.append(dim)
            continue
        terms = [(key, coefficient) for key, coefficient in dim.start.terms
                 if key in eligible and uses[key] == 1]
        span, offset = dim.extent, dim.start.constant
        dense = True
        for key, coefficient in sorted(terms, key=lambda item: abs(item[1])):
            domain = eligible[key]; count = domain.upper - domain.lower
            if count > 1 and abs(coefficient) > span:
                dense = False
                break
            offset += min(coefficient * domain.lower, coefficient * (domain.upper - 1))
            span += abs(coefficient) * (count - 1)
        if dense and terms and dim.extent:
            removed = {key for key, _ in terms}
            dimensions.append(replace(dim, start=Affine(tuple((k, v) for k, v in dim.start.terms
                                                               if k not in removed), offset), extent=span))
        else:
            dimensions.append(dim)
    return replace(result, dimensions=tuple(dimensions))


def may_bound(region):
    """Outer affine box, retaining every time coordinate; not a must-write set."""
    if region.reasons or not region.frame_basis:
        return None
    domains = {d.symbol: d for d in getattr(region, 'coordinate_domains', ())}
    dimensions = []
    for dim in region.dimensions:
        if dim.reasons or dim.extent is None:
            return None
        if isinstance(dim.start, (QuotientSum, Modulo)):
            bound = bounds(dim.start, domains)
            if bound is None:
                return None
            start, width = bound
            dimensions.append(replace(dim, start=start, extent=width + dim.extent if dim.extent else 0))
            continue
        if not isinstance(dim.start, Affine):
            return None
        lo = hi = dim.start.constant
        retained = []
        for key, coefficient in dim.start.terms:
            if key not in domains:
                retained.append((key, coefficient))
                continue
            domain = domains[key]
            if not _known(domain):
                return None
            if domain.lower == domain.upper:
                return SymbolicRegion(region.storage, region.view,
                    tuple(replace(d, extent=0) for d in region.dimensions), frame_basis=region.frame_basis)
            a, b = coefficient * domain.lower, coefficient * (domain.upper - 1)
            lo += min(a, b); hi += max(a, b)
        dimensions.append(replace(dim, start=Affine(tuple(retained), lo), extent=hi-lo+dim.extent if dim.extent else 0))
    return SymbolicRegion(region.storage, region.view, tuple(dimensions), frame_basis=region.frame_basis)
