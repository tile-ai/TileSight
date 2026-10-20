"""Shared symbolic occurrence arithmetic, independent of synchronization kinds.

No tree walk, device inference, ownership validation or completion claim.
"""

from dataclasses import replace

from ..contracts import OrdinalImage
from .domains import domain_gaps, _safe_value
from .participants import _bounds
from .regions import _integer, _same

LIMIT = 2**63 - 1


def _member(axis, axes):
    return any(axis is original for original in axes)


def visit_count(visit, stop=None):
    """Exact Python-integer count in [begin, stop), for summaries/oracles."""
    end = visit.end if stop is None else stop
    if type(end) is not int or not visit.begin <= end <= visit.end:
        raise ValueError('stop is outside the slot-visit domain')
    if visit.empty:
        return 0
    return ((end-1-visit.residue)//visit.period -
            (visit.begin-1-visit.residue)//visit.period)


def count_occurrences(terms, fixed, prefix=None):
    """Integrate interpreted independent axes; preserve outer coordinates.

    Callers supply nonempty domains with resolved finite rectangular bounds
    and supported selectors. Ownership, domain diagnostics and channel lifetime
    checks stay at the calling consumer, just as before the extraction. Selector,
    fixed and prefix axes refer by identity to the original domain axes; selector
    ranges must match their effective bounds, with a positive period.
    """
    from tilelang import tvm
    t = tvm.tirx
    integer = lambda n: t.IntImm('int64', n)
    total, upper = integer(0), 0
    for term in terms:
        value, bound = integer(1), 1
        for axis in term.domain.axes:
            if axis.execution == 'thread':
                continue
            lo, hi = _bounds(term.domain, axis)
            visit = term.visit if term.visit is not None and term.visit.axis is axis else None
            integrated = axis.execution == 'temporal' and not _member(axis, fixed)
            if axis is prefix:
                x = t.Cast('int64', axis.variable)
                stop = t.Min(t.Max(x, integer(lo)), integer(hi))
                if visit is None:
                    factor, maximum = stop-integer(lo), hi-lo
                else:
                    factor = (t.floordiv(stop-integer(1+visit.residue), visit.period) -
                              integer((lo-1-visit.residue)//visit.period))
                    maximum = visit_count(visit)
            elif integrated:
                maximum = visit_count(visit) if visit is not None else hi-lo
                factor = integer(maximum)
            else:
                x = t.Cast('int64', axis.variable)
                condition = (t.const(True,'bool') if (lo,hi)==(axis.start,axis.start+axis.extent)
                             else t.And(x >= integer(lo), x < integer(hi)))
                if visit is not None:
                    condition = t.And(condition, t.floormod(x, visit.period) == visit.residue)
                factor, maximum = t.Select(condition, integer(1), integer(0)), 1
            bound *= maximum
            if bound > LIMIT:
                raise OverflowError('ordinal_count_exceeds_int64')
            value = value * factor
        upper += bound
        if upper > LIMIT:
            raise OverflowError('ordinal_count_exceeds_int64')
        total = total + value
    # Never use an event's restricted analyzer here: it would erase guards that
    # must still be evaluated in another branch/iteration's context.
    return tvm.arith.Analyzer().simplify(total), upper


def safe_rank(value, context):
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


def affine_coefficients(value, variables):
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
        return affine_coefficients(value.value, variables)
    if not isinstance(value, (t.Add, t.Sub, t.Mul)):
        return None
    left, right = affine_coefficients(value.a, variables), affine_coefficients(value.b, variables)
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


def invert_ordinal(domain, rank, *, visit=None, epoch_axes=(), ordinal=None):
    """Invert a checked source rank, retaining sparse image and source domain.

    The caller validates ownership and channel/lifetime semantics. This helper
    does not assign generations or establish uniqueness among source families.
    A supplied selector and all epoch axes must belong by identity to domain;
    selector bounds match the effective domain bounds and its period is positive.
    The synchronization wrapper gets these invariants from stream construction;
    other consumers must establish them in their own wrapper.
    """
    from tilelang import tvm
    t = tvm.tirx
    integer = lambda n: t.IntImm('int64', n)
    q = t.Var('occurrence_ordinal', 'int64') if ordinal is None else ordinal
    result = OrdinalImage(domain, q, image=t.const(False, 'bool'))
    def gap(reason):
        return replace(result, gaps=(reason,))
    reasons = domain_gaps(domain)
    if reasons:
        return replace(result, gaps=reasons)
    if domain.empty:
        return gap('ordinal_domain_empty')
    context = domain.expression_context.fork()
    raw = integer(rank) if type(rank) is int else rank
    raw = t.stmt_functor.substitute(raw, context.vmap)
    if not safe_rank(raw, context):
        return gap('ordinal_rank_arithmetic_not_interpreted')

    axes, variables, substitutions = [], [], {}
    for axis in domain.axes:
        if axis.execution != 'temporal' or any(axis is e for e in epoch_axes):
            continue
        bounds = _bounds(domain, axis)
        if bounds is None:
            return gap('ordinal_axis_range_not_interpreted')
        first, stop = bounds
        step = 1
        if visit is not None and visit.axis is axis:
            step = visit.period
            first += (visit.residue-first) % step
        count = max(0, (stop-first+step-1)//step)
        if not count:
            return gap('ordinal_domain_empty')
        # All inverse arithmetic is signed int64; original casts occur last.
        dtype = tvm.DataType(str(axis.variable.dtype))
        if dtype.lanes != 1 or not str(dtype).startswith(('int', 'uint')):
            return gap('ordinal_axis_type_not_interpreted')
        low, high = ((0, 2**dtype.bits-1) if str(dtype).startswith('uint') else
                     (-2**(dtype.bits-1), 2**(dtype.bits-1)-1))
        span = step*(count-1)
        if (not -LIMIT <= first <= first+span <= LIMIT or span > LIMIT or
                not low <= first <= first+span <= high):
            return gap('ordinal_coordinate_width_not_interpreted')
        if count == 1:
            n = integer(0)
        else:
            n = t.Var('occurrence_digit_%d' % len(variables), 'int64')
            context.bind_range(n, tvm.ir.Range.from_min_extent(integer(0), integer(count)))
            variables.append(n)
        axes.append((axis, first, step, count, n))
        substitutions[axis.variable] = t.Cast(axis.variable.dtype, integer(first)+integer(step)*n)

    normalized = t.stmt_functor.substitute(raw, substitutions)
    if not safe_rank(normalized, context):
        return gap('ordinal_normalization_width_not_interpreted')
    normalized = context.analyzer.simplify(normalized)
    affine = affine_coefficients(normalized, variables)
    if affine is None:
        return gap('ordinal_rank_not_affine')
    base, strides = affine
    varying = [item for item in axes if item[3] > 1]
    suffix = 0
    for stride, item in reversed(tuple(zip(strides, varying))):
        if stride <= suffix:
            return gap('ordinal_rank_not_lexicographically_injective')
        suffix += stride*(item[3]-1)
    if not 0 <= base <= base+suffix <= LIMIT:
        return gap('ordinal_image_width_not_interpreted')

    image = t.And(q >= integer(base), q <= integer(base+suffix))
    if visit is not None and any(visit.axis is e for e in epoch_axes):
        # This slot varies between initialization lifetimes, not generations.
        # Its coordinate stays a parameter, but slot membership must not vanish.
        lo, hi = _bounds(domain, visit.axis)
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
