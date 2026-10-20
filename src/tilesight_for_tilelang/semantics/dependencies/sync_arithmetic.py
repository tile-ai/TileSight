"""Issuer cardinalities and symbolic slot visits, not barrier generation matching."""

from math import gcd, prod

from ..contracts import SyncContribution, SyncIssuerSupport, SlotVisit, SlotVisits
from .domains import constant, domain_gaps, resolve
from .participation import measure_domain
from .participants import _bounds
from .regions import _integer, _same, _true
from .temporal import _affine, _effective_interval
from .ordinal_arithmetic import visit_count


def visit_prefix(visit):
    """TIR int64 rank expression before the current original loop coordinate."""
    from tilelang import tvm
    t = tvm.tirx
    if visit.empty:
        return t.IntImm('int64', 0)
    x = t.Cast('int64', visit.axis.variable)
    return (t.floordiv(x - t.IntImm('int64', 1 + visit.residue), visit.period) -
            t.IntImm('int64', (visit.begin-1-visit.residue)//visit.period))


def _separated(left, right):
    """Only proven disjoint nonphysical intervals separate source occurrences."""
    for a in left.axes:
        if a.execution == 'thread':
            continue
        other = next((b for b in right.axes if b.source == a.source and
                      _same(b.variable, a.variable)), None)
        if other is not None:
            x, y = _bounds(left, a), _bounds(right, other)
            if x is not None and y is not None and (x[1] <= y[0] or y[1] <= x[0]):
                return True
    return False


def executing_thread_support(effect):
    """An explicit instruction executes on its original participating threads."""
    measure = measure_domain(effect.domain)
    reasons = measure.gaps
    if not reasons and measure.physical_threads is None:
        reasons = ('sync_physical_population_not_interpreted',)
    return SyncIssuerSupport(effect, measure.physical_threads, gaps=reasons)


def issuer_support(effect, inventory):
    """Interpret the original election once, retaining possible issuer lanes."""
    def gap(reason):
        return SyncIssuerSupport(effect, gaps=(reason,))
    measure = measure_domain(effect.domain)
    if measure.gaps:
        return SyncIssuerSupport(effect, gaps=measure.gaps)
    if effect.domain.empty:
        return SyncIssuerSupport(effect, 0)
    if measure.physical_threads is None:
        return gap('sync_physical_population_not_interpreted')
    if effect.contribution == 'each_participating_thread':
        return SyncIssuerSupport(effect, measure.physical_threads)
    if effect.contribution != 'canonical_warp_mod_ceil_scope32_then_elect_active_lane':
        return gap('sync_contribution_rule_not_interpreted')
    # A partitioned branch is one source instruction, not several elections.
    # Do not guess the default leader scope from its split rectangles either.
    for other in inventory.effects:
        if (other.source == effect.source and other.effect_index == effect.effect_index
                and other.domain is not effect.domain and not other.domain.empty
                and not _separated(other.domain, effect.domain)):
            return gap('elected_active_set_union_not_interpreted')
    physical = tuple(a for a in effect.domain.axes if a.execution == 'thread')
    # CUDA's linear thread coordinate is x when the other declared dimensions
    # are the original zero-based singleton dimensions. Do not erase a genuine
    # multidimensional launch merely narrowed to a singleton by a branch.
    physical = tuple(a for a in physical if not (
        a.physical_tag in ('threadIdx.y','threadIdx.z') and a.start == 0 and
        a.extent == 1 and _bounds(effect.domain,a) == (0,1)))
    if len(physical) != 1 or physical[0].physical_tag != 'threadIdx.x':
        return gap('elected_physical_coordinates_not_interpreted')
    annotation = dict(effect.annotations).get('leader_scope_threads')
    scope = constant(annotation if annotation is not None else effect.leader_scope,
                     effect.domain) if effect.leader_scope is not None else None
    if scope is None or scope <= 0 or (annotation is not None and scope % 32):
        return gap('elected_leader_scope_not_interpreted')
    lo, hi = _bounds(effect.domain, physical[0])
    if hi <= lo:
        return SyncIssuerSupport(effect, 0)
    period = (scope + 31) // 32
    first, last = lo // 32, (hi - 1) // 32
    return SyncIssuerSupport(effect, last // period - (first - 1) // period,
                             physical[0], period)


def contribution(effect, inventory):
    """Compatibility count API; cells never create additional elections."""
    support = issuer_support(effect, inventory)
    return SyncContribution(effect, support.count, support.gaps)


def issuer_lane_cardinality(support, box):
    """Potential issuer lanes inside a box; not the number of elections."""
    if support.gaps or support.count is None:
        return None
    domain = support.effect.domain
    if domain.empty or support.count == 0:
        return 0
    axes = tuple(a for a in domain.axes if a.execution == 'thread')
    if len(axes) != len(box.axes) or any(
            sum(a is b for b in box.axes) != 1 for a in axes):
        return None
    widths = []
    for axis in axes:
        original = _bounds(domain, axis)
        selected = next(r for a, r in zip(box.axes, box.intervals) if a is axis)
        if original is None:
            return None
        lo, hi = max(original[0], selected[0]), min(original[1], selected[1])
        if lo >= hi:
            return 0
        if axis is support.warp_axis:
            period = 32 * support.warp_period
            prefix = lambda n: (n // period) * 32 + min(n % period, 32)
            widths.append(prefix(hi) - prefix(lo))
        else:
            widths.append(hi - lo)
    return prod(widths)


def slot_visits(expression, axis, domain, slot_count):
    """Resolve an original slot operand to residue classes, preserving its axis."""
    from tilelang import tvm
    t = tvm.tirx
    def gap(reason):
        return SlotVisits(expression, axis, domain, gaps=(reason,))
    if type(slot_count) is not int or slot_count <= 0:
        return gap('barrier_slot_count_not_interpreted')
    if not any(original is axis for original in domain.axes):
        return gap('slot_axis_not_owned_by_domain')
    if domain_gaps(domain):
        return gap('slot_execution_domain_not_interpreted')
    interval = _effective_interval(axis, domain.expression_context)
    if interval is None:
        return gap('slot_temporal_axis_not_interpreted')
    lo, hi = interval
    if domain.empty or lo == hi:
        return SlotVisits(expression, axis, domain, tuple(
            SlotVisit(axis, domain, s, lo, hi, empty=True) for s in range(slot_count)))
    value, reason = resolve(expression, domain)
    if reason:
        return gap('slot_expression_not_interpreted:' + reason)
    ctx = domain.expression_context
    if type(value) is int:
        value = t.IntImm('int64', value)
    if not _true(t.And(value >= 0, value < slot_count), ctx):
        return gap('slot_allocation_range_not_interpreted')
    fixed = constant(expression, domain)
    if fixed is not None:
        if not -(2**63) <= lo-1 <= hi-1 < 2**63:
            return gap('slot_prefix_width_not_interpreted')
        return SlotVisits(expression, axis, domain, tuple(
            SlotVisit(axis, domain, s, lo, hi, empty=s != fixed) for s in range(slot_count)))
    # resolve checked every original finite-width intermediate first.
    # Preserve the outer modulo. Analyzer canonicalization can distribute a
    # common factor or rewrite negative slopes into a different expression.
    while isinstance(value, t.Cast):
        value = value.value
    if not isinstance(value, t.FloorMod):
        return gap('slot_ring_form_not_interpreted')
    modulus = _integer(value.b)
    affine = _affine(value.a, axis.variable, ctx)
    if modulus is None or modulus <= 0 or affine is None:
        return gap('slot_affine_ring_not_interpreted')
    a, b = affine
    divisor = gcd(a, modulus)
    period = modulus // divisor
    result = []
    for s in range(slot_count):
        empty = s >= modulus or (s - b) % divisor != 0
        residue = 0 if empty or period == 1 else (
            ((s-b)//divisor) * pow(a//divisor, -1, period)) % period
        # Prefix is evaluated as int64 in source coordinates, not rebased ones.
        if not -(2**63) <= lo-1-residue <= hi-1-residue < 2**63:
            return gap('slot_prefix_width_not_interpreted')
        result.append(SlotVisit(axis, domain, s, lo, hi, residue, period, empty))
    return SlotVisits(expression, axis, domain, tuple(result))
