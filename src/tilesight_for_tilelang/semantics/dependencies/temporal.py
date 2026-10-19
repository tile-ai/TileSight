"""Exact translated tile maps, not a loop/version/synchronization resolver."""

from dataclasses import replace

from ..contracts import TemporalRegionMatch
from .regions import _allocation, _frame, _integer, _safe, _same


def _effective_interval(axis, context):
    from tilelang import tvm
    if axis.execution != 'temporal' or type(axis.start) is not int or type(axis.extent) is not int:
        return None
    if axis.extent < 0 or axis.variable not in context.ranges or axis.variable in context.vmap:
        return None
    bounds = context.ranges[axis.variable]
    begin, count = _integer(bounds.min), _integer(bounds.extent)
    if begin is None or count is None or count < 0:
        return None
    if begin < axis.start or begin + count > axis.start + axis.extent:
        return None
    dtype = tvm.DataType(str(axis.variable.dtype))
    if dtype.lanes != 1 or not str(dtype).startswith(('int', 'uint')):
        return None
    low, high = ((0, 2**dtype.bits - 1) if str(dtype).startswith('uint') else
                 (-2**(dtype.bits-1), 2**(dtype.bits-1)-1))
    if count and not low <= begin <= begin + count - 1 <= high:
        return None
    return begin, begin + count


def _affine(expr, variable, context):
    """Extract integer coefficients only after checking original intermediates."""
    from tilelang import tvm
    t = tvm.tirx
    if type(expr) is int:
        return 0, expr
    if not isinstance(expr, t.PrimExpr):
        return None
    expr = t.stmt_functor.substitute(expr, context.vmap)
    if not _safe(expr, context):
        return None

    def visit(value):
        integer = _integer(value)
        if integer is not None:
            return 0, integer
        if isinstance(value, t.Var):
            return (1, 0) if _same(value, variable) else None
        if isinstance(value, t.Cast):
            return visit(value.value)
        if not isinstance(value, (t.Add, t.Sub, t.Mul)):
            return None
        a, b = visit(value.a), visit(value.b)
        if a is None or b is None:
            return None
        if isinstance(value, t.Add):
            return a[0] + b[0], a[1] + b[1]
        if isinstance(value, t.Sub):
            return a[0] - b[0], a[1] - b[1]
        if a[0] and b[0]:
            return None
        return a[0]*b[1] + b[0]*a[1], a[1]*b[1]

    return visit(expr)


def _box(region, axis, context):
    if region.bounds is None:
        return None
    result = []
    for low, high in region.bounds:
        a, b = _affine(low, axis.variable, context), _affine(high, axis.variable, context)
        if a is None or b is None or a[0] != b[0] or b[1] < a[1]:
            return None
        result.append((a[0], a[1], b[1]-a[1]))
    return tuple(result)


def match_translated(source, target, source_axis, target_axis, source_context, target_context):
    """Match W(i) == R(j) without choosing a reaching writer.

    Equal-width injective sweeps yield i=j-coordinate_delta. Effective domains
    restrict that equation; original loop origins normalize ordinal_delta.
    Inexact/partial matches remain unresolved, never silently disjoint.
    """
    result = TemporalRegionMatch('unresolved', source_axis, target_axis)
    if source.empty or target.empty:
        return replace(result, kind='empty')
    if not _allocation(source.access.storage, target.access.storage):
        return replace(result, kind='disjoint', reason='different_allocations')
    if not _frame(source, target):
        return replace(result, reason='common_coordinate_frame_unavailable')
    sw = _effective_interval(source_axis, source_context)
    tr = _effective_interval(target_axis, target_context)
    if sw is None or tr is None:
        return replace(result, reason='effective_temporal_domain_not_interpreted')
    if sw[0] == sw[1] or tr[0] == tr[1]:
        return replace(result, kind='empty')
    a, b = _box(source, source_axis, source_context), _box(target, target_axis, target_context)
    if a is None or b is None or len(a) != len(b):
        return replace(result, reason='affine_box_or_finite_width_not_interpreted')
    if any(width == 0 for _, _, width in a+b):
        return replace(result, kind='empty')
    delta = None
    injective = False
    for (sa, oa, wa), (sb, ob, wb) in zip(a, b):
        if sa != sb or wa != wb:
            return replace(result, reason='unequal_translation_or_extent')
        if sa == 0:
            if oa != ob:
                if oa + wa <= ob or ob + wb <= oa:
                    return replace(result, kind='disjoint', reason='disjoint_fixed_dimension')
                return replace(result, reason='fixed_dimensions_not_equal')
            continue
        if (oa-ob) % sa:
            return replace(result, reason='partial_shift_not_an_exact_image')
        candidate = (oa-ob) // sa
        if delta is not None and delta != candidate:
            return replace(result, reason='dimensions_require_different_rounds')
        delta = candidate
        injective |= abs(sa) >= wa
    if delta is None:
        return replace(result, kind='invariant', source_interval=sw, target_interval=tr)
    if not injective:
        return replace(result, reason='overlapping_round_images_not_interpreted')
    lower, upper = max(tr[0], sw[0]+delta), min(tr[1], sw[1]+delta)
    result = replace(result, coordinate_delta=delta,
                     ordinal_delta=delta + source_axis.start - target_axis.start)
    if lower >= upper:
        return replace(result, kind='empty')
    return replace(result, kind='exact', source_interval=(lower-delta, upper-delta),
                   target_interval=(lower, upper))
