"""Dependency-only affine envelopes. An envelope is never a must-write set."""
from dataclasses import dataclass

from .geometry import Box
from .relative import Affine


@dataclass(frozen=True)
class RangeEnvelope:
    box: Box | None
    reasons: tuple = ()


def affine_envelope(region, domains):
    """Bound integer affine coordinates over identity-keyed half-open domains.

    Symbols and correlated dimensions are preserved in the original region.
    The result may contain holes and is only an upper bound on touched points.
    """
    if region.reasons or not region.frame_basis:
        return RangeEnvelope(None, region.reasons or ('coordinate_frame_unresolved',))
    bounds = []
    for dim in region.dimensions:
        if dim.reasons or not isinstance(dim.start, Affine) or dim.extent is None:
            return RangeEnvelope(None, dim.reasons or ('affine_range_unavailable',))
        lo = hi = dim.start.constant
        for symbol, coefficient in dim.start.terms:
            domain = domains.get(symbol)
            if domain is None:
                return RangeEnvelope(None, ('symbol_domain_unavailable:' + symbol,))
            first, stop = domain
            if stop <= first:
                return RangeEnvelope(Box(tuple((0, 0) for _ in region.dimensions)))
            a, b = coefficient * first, coefficient * (stop - 1)
            lo += min(a, b)
            hi += max(a, b)
        bounds.append((lo, hi + dim.extent) if dim.extent else (lo, lo))
    return RangeEnvelope(Box(tuple(bounds)))


def contextual_domains(endpoint, index):
    """Use existing definition/context domains, never names or kernel execution."""
    def integer(value):
        return value if type(value) is int else int(value) if type(value).__name__ == 'IntImm' else None

    tables = dict(endpoint.node.context.expressions.tables)
    ranges, values = dict(tables.get('ranges', ())), dict(tables.get('vmap', ()))
    result = {}
    for symbol in index.symbols:
        value = integer(values.get(symbol.variable))
        bound = ranges.get(symbol.variable)
        lo = value if value is not None else integer(bound.min) if bound is not None else None
        extent = 1 if value is not None else integer(bound.extent) if bound is not None else None
        if lo is not None and extent is not None and extent >= 0:
            result[symbol.symbol_id] = (lo, lo + extent)
    for axis in endpoint.node.context.axes:
        identity = next((s.symbol_id for s in index.symbols if s.variable.same_as(axis.variable)), None)
        if identity not in result and axis.numeric_minimum is not None and axis.numeric_extent is not None:
            result[identity] = (axis.numeric_minimum, axis.numeric_minimum + axis.numeric_extent)
    return result


def contains(outer, inner):
    return (outer is not None and inner is not None and len(outer.bounds) == len(inner.bounds)
            and all(a <= c and d <= b for (a, b), (c, d) in zip(outer.bounds, inner.bounds)))
