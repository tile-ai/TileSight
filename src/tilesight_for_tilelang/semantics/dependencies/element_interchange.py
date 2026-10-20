"""Local lane-independence for grouping interpreted scalar stores by tile.

This checks existing access facts before eliminating their lane coordinates.
It neither selects source branches nor creates synchronization events.
"""
from dataclasses import replace
from math import prod

from ..accesses import storage_compatible
from .regions import _allocation, _integer, _same, compare, normalize
from .domains import domain_gaps, for_access, fork, with_range
from .participation import bound_lane_coordinates


def _canonical(access, node, axes):
    """Undo only the adapter's recorded nonzero-origin lane normalization."""
    from tilelang import tvm
    t = tvm.tirx
    substitutions = {}
    coordinates = bound_lane_coordinates(access.participation, node.domain, axes)
    if coordinates is None:
        return None
    for original, lane, start, count, axis in coordinates:
        substitutions[lane] = original - t.IntImm(original.dtype, start)

    def expression(value):
        return t.stmt_functor.substitute(value, substitutions) if substitutions else value

    if not access.normalized_expressions:
        return None
    physical = []
    for lane, count, kind in access.participation.lane_bindings:
        if kind != 'thread':
            continue
        original = next((o for o, l, _, n, a in coordinates if _same(l, lane)
                         and n == count and a.execution == 'thread'), lane)
        physical.append((original, count, kind))
    return replace(access,
        normalized_expressions=tuple(expression(x) for x in access.normalized_expressions),
        predicate_expressions=tuple(expression(x) for x in access.predicate_expressions),
        participation=replace(access.participation,
            lane_bindings=tuple((a.variable, a.extent, a.execution) for a in axes) + tuple(physical),
            lane_coordinates=(),
            predicate_expressions=tuple(expression(x) for x in access.participation.predicate_expressions)))


def _proof_axes(access, node, elements):
    """Joint scalar lane domain; explicit parallel tiles do not multiply CTA threads."""
    result = list(elements)
    seen = []
    for variable, count, kind in access.participation.lane_bindings:
        if kind != 'thread':
            continue
        if any(_same(variable, v) for v in seen):
            return None
        seen.append(variable)
        axis = next((a for a in node.domain.axes if a.execution == 'thread'
                     and _same(a.variable, variable)), None)
        bounds = node.domain.expression_context.ranges.get(variable)
        start = _integer(bounds.min) if bounds is not None else None
        if (axis is None or start is None or _integer(bounds.extent) != count
                or not _same(variable, access.participation.physical_binding)
                or access.participation.physical_threads != (start, start + count)
                or access.participation.thread_selection is not None):
            return None
        if not any(_same(a.variable, variable) for a in result):
            result.append(replace(axis, start=start, extent=count))
    return tuple(result)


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
    counts = []
    for axis in axes:
        interval = context.ranges.get(axis.variable)
        if interval is None:
            return False
        start, extent = _integer(interval.min), _integer(interval.extent)
        if (start is None or extent is None or extent <= 0
                or not axis.start <= start < start + extent <= axis.start + axis.extent):
            return False
        counts.append(extent)
    return prod(sizes) == prod(counts)


def _whole_axis_map(access, node, axes):
    """Prove lane identity on the common domain, not each guarded arm alone.

    This is a proof-only view. The real access image and work stay guarded.
    Two disjoint arms of i % 8 are individually injective but may communicate
    between different lanes; their union must not be reordered by statement.
    """
    whole = fork(node.domain, predicates=())
    for axis in axes:
        whole = with_range(whole, axis.variable, axis.start, axis.extent)
    unguarded = replace(access, predicate=None, predicate_expressions=(),
        participation=replace(access.participation, predicates=(),
                              predicate_expressions=(), guard_facts=()))
    region = normalize(unguarded, whole)
    return whole, _injective(unguarded, region, replace(node, domain=whole), axes)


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
                proof_axes = _proof_axes(canonical, node, axes)
                if proof_axes is None:
                    gaps.append('element_interchange_physical_domain_not_bound')
                    continue
                active = for_access(node.domain, canonical)
                if domain_gaps(active) or active.empty:
                    gaps.append('element_interchange_access_activation_not_interpreted')
                    continue
                region = normalize(canonical, active)
                if region.bounds is None or region.empty:
                    gaps.append('element_interchange_access_image:' + (region.reason or 'empty'))
                    continue
                injective = _injective(canonical, region, replace(node, domain=active), proof_axes)
                if access.mode == 'write' and not injective:
                    gaps.append('element_interchange_noninjective_write')
                facts.append((canonical, region, node, proof_axes, injective))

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
            whole, jointly_injective = _whole_axis_map(left, node, axes)
            _, other_jointly_injective = _whole_axis_map(right, other, other_axes)
            context = whole.expression_context
            same_map = (storage_compatible(left.storage, right.storage)
                and len(left.normalized_expressions) == len(right.normalized_expressions)
                and all(context.analyzer.can_prove_equal(a, b)
                        for a, b in zip(left.normalized_expressions, right.normalized_expressions)))
            if not (same_axes and injective and other_injective and same_map
                    and jointly_injective and other_jointly_injective):
                gaps.append('element_interchange_cross_lane_or_alias_conflict')
    return tuple(dict.fromkeys(gaps))
