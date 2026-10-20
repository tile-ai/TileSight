"""Local lane-independence for grouping interpreted scalar stores by tile.

This checks existing access facts before eliminating their lane coordinates.
It neither selects source branches nor creates synchronization events.
"""
from dataclasses import replace
from math import prod

from ..accesses import storage_compatible
from .regions import _allocation, _integer, _same, compare, normalize


def _canonical(access, node, axes):
    """Undo only the adapter's recorded nonzero-origin lane normalization."""
    from tilelang import tvm
    t = tvm.tirx
    substitutions = {}
    for original, lane, start, count in access.participation.lane_coordinates:
        if not any(_same(original, a.variable) and (start, count) == (a.start, a.extent)
                   for a in axes):
            return None
        substitutions[lane] = original - t.IntImm(original.dtype, start)

    def expression(value):
        return t.stmt_functor.substitute(value, substitutions) if substitutions else value

    if not access.normalized_expressions:
        return None
    return replace(access,
        normalized_expressions=tuple(expression(x) for x in access.normalized_expressions),
        predicate_expressions=tuple(expression(x) for x in access.predicate_expressions),
        participation=replace(access.participation,
            lane_bindings=tuple((a.variable, a.extent, a.execution) for a in axes),
            lane_coordinates=(),
            predicate_expressions=tuple(expression(x) for x in access.participation.predicate_expressions)))


def _injective(access, region, node, axes):
    # Exact rectangular image + equal domain/image cardinality establishes
    # injectivity for point accesses. A bounding hull would not suffice.
    if region.bounds is None or region.empty or any(_integer(n) != 1 for n in access.extents):
        return False
    # Hydration already requires a contiguous source layout. Keep that contract
    # explicit here: coordinate injectivity is not physical injectivity for an
    # overlapping strided view. Do not invent a general layout model.
    shape = tuple(_integer(n) for n in access.storage.shape)
    if any(n is None or n <= 0 for n in shape):
        return False
    if access.storage.strides:
        expected = tuple(prod(shape[i+1:]) for i in range(len(shape)))
        if tuple(_integer(n) for n in access.storage.strides) != expected:
            return False
    context = node.domain.expression_context
    sizes = tuple(_integer(context.analyzer.simplify(hi - lo)) for lo, hi in region.bounds)
    if any(n is None or n <= 0 for n in sizes):
        return False
    for axis in axes:
        interval = context.ranges.get(axis.variable)
        if interval is None or (_integer(interval.min), _integer(interval.extent)) != (axis.start, axis.extent):
            return False
    return prod(sizes) == prod(a.extent for a in axes)


def interchange_gaps(leaves):
    """Return local reasons; all RAW/WAR/WAW including self-writes are checked.

    leaves contains (interpreted store, eliminated element axes). Synthetic
    vocabulary operands are statement-local value work, not source storage.
    They remain in the projected products and target operand validation; only
    original storage accesses determine whether source lane order may commute.
    """
    facts, gaps = [], []
    for node, axes in leaves:
        for product in node.products:
            for access in product.accesses:
                if access.storage.synthetic:
                    # Never treat a source declaration as a synthetic scratch.
                    if access.storage.data is not None or access.storage.declaration is not None:
                        gaps.append('element_interchange_synthetic_storage_identity')
                    continue
                if access.mode not in ('read', 'write'):
                    gaps.append('element_interchange_access_mode')
                    continue
                canonical = _canonical(access, node, axes)
                if canonical is None:
                    gaps.append('element_interchange_lane_map_missing')
                    continue
                region = normalize(canonical, node.domain)
                if region.bounds is None or region.empty:
                    gaps.append('element_interchange_access_image:' + (region.reason or 'empty'))
                    continue
                injective = _injective(canonical, region, node, axes)
                if access.mode == 'write' and not injective:
                    gaps.append('element_interchange_noninjective_write')
                facts.append((canonical, region, node, axes, injective))

    for i, (left, left_region, node, axes, injective) in enumerate(facts):
        for right, right_region, other, other_axes, other_injective in facts[i+1:]:
            if left.mode == right.mode == 'read' or not _allocation(left.storage, right.storage):
                continue
            relation = compare(left_region, right_region, node.domain.expression_context)
            if relation.kind == 'disjoint':
                continue
            same_axes = len(axes) == len(other_axes) and all(
                a.source == b.source and _same(a.variable, b.variable)
                and (a.start, a.extent) == (b.start, b.extent)
                for a, b in zip(axes, other_axes))
            context = node.domain.expression_context
            same_map = (storage_compatible(left.storage, right.storage)
                and len(left.normalized_expressions) == len(right.normalized_expressions)
                and all(context.analyzer.can_prove_equal(a, b)
                        for a, b in zip(left.normalized_expressions, right.normalized_expressions)))
            if not (same_axes and injective and other_injective and same_map):
                gaps.append('element_interchange_cross_lane_or_alias_conflict')
    return tuple(dict.fromkeys(gaps))
