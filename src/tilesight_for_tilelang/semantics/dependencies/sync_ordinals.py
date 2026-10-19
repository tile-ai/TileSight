"""Bounded symbolic inverses of recursively ranked synchronization occurrences.

No round enumeration, peer selection, hardware generation or completion claim.
"""
from dataclasses import replace

from ..contracts import SyncOrdinalMap
from .domains import domain_gaps, _safe_value
from .participants import _bounds
from .regions import _integer, _same
from .sync_streams import lookup_sync_cursor, LIMIT


def _safe_rank(value, context):
    """Count expressions may contain guarded terms; check both arms first."""
    from tilelang import tvm
    t = tvm.tirx
    context = context.fork()
    def visit(node):
        if isinstance(node, t.Select):
            arms = (visit(node.true_value), visit(node.false_value))
            if not _safe_value(node.condition, context) or not all(
                    _safe_value(arm, context) for arm in arms):
                raise ValueError('unsafe guarded count')
            bounds = [context.analyzer.const_int_bound(arm) for arm in arms]
            lo = min(int(b.min_value) for b in bounds)
            hi = max(int(b.max_value) for b in bounds)
            if not -LIMIT <= lo <= hi <= LIMIT or hi-lo+1 > LIMIT:
                raise ValueError('guarded count range too wide')
            variable = t.Var('guarded_count', node.dtype)
            context.bind_range(variable, tvm.ir.Range.from_min_extent(
                t.IntImm(node.dtype, lo), t.IntImm('int64', hi-lo+1)))
            return variable
        if isinstance(node, t.Cast):
            return t.Cast(node.dtype, visit(node.value))
        if isinstance(node, (t.Add, t.Sub, t.Mul, t.Min, t.Max, t.FloorDiv, t.FloorMod)):
            return type(node)(visit(node.a), visit(node.b))
        return node
    try:
        # Abstract only safe Select arms; preserve every arithmetic operator.
        # Simplifying an outer expression here could hide a wrapped intermediate.
        return _safe_value(visit(value), context)
    except ValueError:
        return False


def _coefficients(value, variables):
    """Exact syntax-directed affine algebra, never point interpolation."""
    from tilelang import tvm
    t = tvm.tirx
    zero = (0,) * len(variables)
    integer = _integer(value)
    if integer is not None:
        return integer, zero
    if isinstance(value, t.Var):
        position = next((i for i, v in enumerate(variables) if _same(value, v)), None)
        return None if position is None else (0, tuple(int(i == position) for i in range(len(variables))))
    if isinstance(value, t.Cast):
        # Caller checked representability over the full effective domain.
        return _coefficients(value.value, variables)
    if not isinstance(value, (t.Add, t.Sub, t.Mul)):
        return None
    left, right = _coefficients(value.a, variables), _coefficients(value.b, variables)
    if left is None or right is None:
        return None
    a, av = left
    b, bv = right
    if isinstance(value, (t.Add, t.Sub)):
        sign = -1 if isinstance(value, t.Sub) else 1
        return a + sign*b, tuple(x + sign*y for x, y in zip(av, bv))
    if any(av) and any(bv):
        return None
    return a*b, tuple(x*b + y*a for x, y in zip(av, bv))


def build_sync_ordinal_map(streams, summary, family, channel=None):
    """Invert one owned advancing channel under its original effective domain.

    image is exact, possibly sparse. bounds alone never implies membership.
    The caller must also retain family.domain and establish uniqueness across
    other families before looking up a channel-wide occurrence.
    """
    from tilelang import tvm
    t = tvm.tirx
    integer = lambda n: t.IntImm('int64', n)
    channel = family.channel if channel is None else channel
    q = t.Var('sync_ordinal', 'int64')
    result = SyncOrdinalMap(family, channel, q, image=t.const(False, 'bool'))
    def gap(reason):
        return replace(result, gaps=(reason,))
    if not family.advances or not (
            channel == family.channel or
            channel == 'release' and family.effect.kind == 'arrive_wait'):
        return gap('sync_ordinal_channel_not_advancing')
    cursor, reasons = lookup_sync_cursor(streams, summary, family,
                                        family.effect.identity, family.slot, channel)
    if reasons:
        return replace(result, gaps=reasons)
    reasons = domain_gaps(family.domain)
    if reasons:
        return replace(result, gaps=reasons)
    if family.domain.empty:
        return gap('sync_ordinal_domain_empty')
    context = family.domain.expression_context.fork()
    raw = integer(cursor.value) if type(cursor.value) is int else cursor.value
    raw = t.stmt_functor.substitute(raw, context.vmap)
    if not _safe_rank(raw, context):
        return gap('sync_ordinal_rank_arithmetic_not_interpreted')

    axes, variables, substitutions = [], [], {}
    for axis in family.domain.axes:
        if axis.execution != 'temporal' or any(axis is e for e in cursor.epoch_axes):
            continue
        bounds = _bounds(family.domain, axis)
        if bounds is None:
            return gap('sync_ordinal_axis_range_not_interpreted')
        first, stop = bounds
        step = 1
        if family.visit is not None and family.visit.axis is axis:
            step = family.visit.period
            first += (family.visit.residue-first) % step
        count = max(0, (stop-first+step-1)//step)
        if not count:
            return gap('sync_ordinal_domain_empty')
        # All inverse arithmetic is signed int64; original casts occur last.
        dtype = tvm.DataType(str(axis.variable.dtype))
        if dtype.lanes != 1 or not str(dtype).startswith(('int', 'uint')):
            return gap('sync_ordinal_axis_type_not_interpreted')
        low, high = ((0, 2**dtype.bits-1) if str(dtype).startswith('uint') else
                     (-2**(dtype.bits-1), 2**(dtype.bits-1)-1))
        span = step*(count-1)
        if (not -LIMIT <= first <= first+span <= LIMIT or span > LIMIT or
                not low <= first <= first+span <= high):
            return gap('sync_ordinal_coordinate_width_not_interpreted')
        if count == 1:
            n = integer(0)
        else:
            n = t.Var('sync_digit_%d' % len(variables), 'int64')
            context.bind_range(n, tvm.ir.Range.from_min_extent(integer(0), integer(count)))
            variables.append(n)
        axes.append((axis, first, step, count, n))
        substitutions[axis.variable] = t.Cast(axis.variable.dtype, integer(first)+integer(step)*n)

    normalized = t.stmt_functor.substitute(raw, substitutions)
    if not _safe_rank(normalized, context):
        return gap('sync_ordinal_normalization_width_not_interpreted')
    normalized = context.analyzer.simplify(normalized)
    affine = _coefficients(normalized, variables)
    if affine is None:
        return gap('sync_ordinal_rank_not_affine')
    base, strides = affine
    varying = [item for item in axes if item[3] > 1]
    suffix = 0
    for stride, item in reversed(tuple(zip(strides, varying))):
        if stride <= suffix:
            return gap('sync_ordinal_rank_not_lexicographically_injective')
        suffix += stride*(item[3]-1)
    if not 0 <= base <= base+suffix <= LIMIT:
        return gap('sync_ordinal_image_width_not_interpreted')

    image = t.And(q >= integer(base), q <= integer(base+suffix))
    if family.visit is not None and any(family.visit.axis is e for e in cursor.epoch_axes):
        # This slot varies between initialization lifetimes, not generations.
        # Its coordinate stays a parameter, but slot membership must not vanish.
        visit = family.visit
        lo, hi = _bounds(family.domain, visit.axis)
        x = t.Cast('int64', visit.axis.variable)
        image = t.And(image, t.And(t.And(x >= integer(lo), x < integer(hi)),
                                  t.floormod(x, visit.period) == visit.residue))
    remainder = q-integer(base)
    digits = {}
    for stride, item in zip(strides, varying):
        digit = t.floordiv(remainder, integer(stride))
        image = t.And(image, t.And(digit >= 0, digit < integer(item[3])))
        digits[item[4]] = digit
        remainder = t.floormod(remainder, integer(stride))
    image = t.And(image, remainder == 0)
    coordinates = tuple((axis, t.Cast(axis.variable.dtype,
        integer(first)+integer(step)*(integer(0) if count == 1 else digits[n])))
        for axis, first, step, count, n in axes)
    simplify = tvm.arith.Analyzer().simplify
    return replace(result, coordinates=tuple((a, simplify(v)) for a, v in coordinates),
                   image=simplify(image), bounds=(base, base+suffix))
