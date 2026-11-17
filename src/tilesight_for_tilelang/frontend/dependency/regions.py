"""Adapt frozen S3 addresses to pure region algebra; never query tensor values.

The imported modules perform mathematical geometry only. Legacy projections,
frontiers, dependency parsers and workload binding are deliberately not used.
"""
from dataclasses import replace

from ...semantics.dependency_pass.relative import Affine, Modulo, IntervalMap, SymbolicRegion, RelativeOverlap, relative_overlap
from .distances import intersect_families
from ...semantics.scheduling_plan.access_regions.coordinates import QuotientSum, parse_coordinate, shift
from ...semantics.scheduling_plan.access_regions.footprints import CoordinateDomain, element_footprint
from ...semantics.scheduling_plan.access_regions.geometry import (
    intersect_regions, subtract_region, relative_candidates)


def number(value):
    return int(value) if isinstance(value, int) or type(value).__name__ == 'IntImm' else None


class Regions:
    def __init__(self, facts):
        self.f, self.m, self.t = facts, facts.m, facts.t
        self.symbols = {v: k for k, v in self.m.symbol_objects.items()}
        self._projections = {}

    def project(self, access, event):
        if access.region is not None:
            return access.region
        key = (id(access), id(event))
        if key not in self._projections:
            # Retain references along with the result: temporary object IDs
            # cannot be recycled into a different cache entry. S1-S5 are frozen.
            self._projections[key] = (access, event, self._project(access, event))
        return self._projections[key][2]

    def _project(self, access, event):
        context = self.m.contexts[event.context_ref]
        analyzer = self.f.q.tvm.arith.Analyzer()
        domains, guarded = [], set()
        for ref, _ in event.guards:
            self.t.stmt_functor.post_order_visit(self.m.expressions[ref].raw,
                lambda n: guarded.add(n) if isinstance(n, self.t.Var) else None)
        for axis in context.axes:
            lo = number(axis['lower'].value) if axis['lower'].state == 'known' else None
            count = number(axis['extent'].value) if axis['extent'].state == 'known' else None
            var = self.m.symbol_objects[axis['axis_id']]
            step = number(axis.get('step', 1))
            if lo is not None and count is not None and count > 0 and step is not None:
                last = lo + (count-1)*step
                analyzer.bind(var, self.f.q.tvm.ir.Range.from_min_extent(min(lo,last), abs(last-lo)+1))
            if axis['kind'] not in ('physical_thread', 'logical_element') or axis['axis_id'] in event.bindings:
                continue
            role = 'thread' if axis['kind'] == 'physical_thread' else 'element'
            domain_lo = min(lo,lo+(count-1)*step) if lo is not None and count is not None and count > 0 and step is not None else None
            domain_hi = max(lo,lo+(count-1)*step)+1 if domain_lo is not None else None
            domains.append(CoordinateDomain(axis['axis_id'], role, domain_lo, domain_hi, event.context_ref,
                role == 'element' and step == 1 and var not in guarded and self.f.executes_when_participating(event)))
        # A representative covers a source-coordinate domain, not its ordinal.
        # These may-access domains must never become a definite write cover.
        for item in event.inner_iterations:
            if item['actual_value'] is None:
                domains.append(CoordinateDomain(item['axis_id'], 'element', item['lower'],
                    item['lower'] + item['extent'], event.context_ref, False))

        def coordinate(expr):
            if number(expr) is not None:
                return Affine(constant=number(expr)), ()
            if not hasattr(expr, 'dtype'):
                return None, ('address_coordinate_unresolved',)
            # Region arithmetic uses mathematical integers. Do not erase casts
            # or fixed-width wraparound without a finite-width proof.
            unsafe = []
            def check(node):
                if not isinstance(node, (self.t.Add, self.t.Sub, self.t.Mul, self.t.Cast)):
                    return
                dtype = str(node.dtype)
                signed = dtype.startswith('int')
                digits = dtype[3:] if signed else dtype[4:] if dtype.startswith('uint') else ''
                if not digits.isdigit():
                    unsafe.append('coordinate_dtype_unresolved')
                    return
                bits = int(digits)
                value = node.value if isinstance(node, self.t.Cast) else node
                bound = analyzer.const_int_bound(value)
                lo, hi = (-(1 << (bits-1)), (1 << (bits-1))-1) if signed else (0, (1 << bits)-1)
                if bound.min_value < lo or bound.max_value > hi:
                    unsafe.append('coordinate_overflow_unproven')
            self.t.stmt_functor.post_order_visit(expr, check)
            return (None, tuple(sorted(set(unsafe)))) if unsafe else parse_coordinate(analyzer.simplify(expr), self.symbols)

        dimensions = []
        for offset, extent in zip(access.offsets, access.extents):
            start, reasons = coordinate(offset)
            size = number(analyzer.simplify(extent)) if hasattr(extent, 'dtype') else number(extent)
            dimensions.append(IntervalMap(start, size if size is not None and size >= 0 else None, reasons))
        view = self.m.views.get(access.view_ref, {})
        strides = view.get('strides', ())
        frame = bool(view) and len(view.get('shape', ())) == len(dimensions)
        if strides:
            # A view identity alone does not establish an injective coordinate
            # frame. Permit contiguous, permuted and padded positive layouts
            # only when their strides separate the declared coordinate ranges.
            shape = [number(analyzer.simplify(s)) for s in view.get('shape', ())]
            layout = [number(analyzer.simplify(s)) for s in strides]
            frame = frame and len(layout) == len(shape) and all(
                n is not None and n > 0 and s is not None and s > 0 for n,s in zip(shape,layout))
            if frame:
                span = 1
                for stride, size in sorted(zip(layout,shape)):
                    if size > 1 and stride < span:
                        frame = False
                        break
                    span += (size-1)*stride
        region = SymbolicRegion(access.storage_ref, access.view_ref, tuple(dimensions),
            () if access.exact and dimensions else ('address_geometry_unresolved',),
            'S3_injective_view_coordinates' if frame else '')
        return element_footprint(region, domains)

    def relation_domain(self, a, b, events):
        """Storage identity and equal coordinates, separately from issue order."""
        if a.storage_ref and b.storage_ref and a.storage_ref != b.storage_ref:
            left, right = self.m.storages[a.storage_ref], self.m.storages[b.storage_ref]
            inputs = left.get('input') and right.get('input')
            noalias = left.get('noalias_evidence') and right.get('noalias_evidence')
            return ('unknown' if inputs and not noalias else 'empty'), ()
        ea, eb = events[a.event_ref], events[b.event_ref]
        if a.scope.startswith('local') and self.f.actor_overlap(ea, eb) is False:
            return 'empty', ()
        axes_a = {x['axis_id']: x for x in self.m.contexts[ea.context_ref].axes}
        axes_b = {x['axis_id']: x for x in self.m.contexts[eb.context_ref].axes}
        equal = {key for key, axis in axes_a.items() if key in axes_b and axis['kind'] == 'temporal_loop'}
        equal.difference_update(x['axis_id'] for event in (ea, eb) for x in event.inner_iterations
                                if x['actual_value'] is None)
        if a.scope.startswith('local') and b.scope.startswith('local'):
            equal.update(key for key, axis in axes_a.items() if key in axes_b and axis['kind'] == 'physical_thread')
        return 'comparable', tuple(equal)

    def shifted(self, access, events, axis, distance):
        region = self.project(access, events[access.event_ref])
        if not axis or not distance:
            return replace(access, region=region)
        step = number(axis.get('step', 1))
        if step is None:
            return replace(access, region=replace(region, reasons=(*region.reasons, 'loop_step_unresolved')))
        var = self.m.symbol_objects[axis['axis_id']]
        mapping = {var: var + self.t.const(distance * step, str(var.dtype))}
        shifted_raw = lambda x: self.t.stmt_functor.substitute(x, mapping) if hasattr(x, 'dtype') else x
        return replace(access, offsets=tuple(shifted_raw(x) for x in access.offsets),
                       extents=tuple(shifted_raw(x) for x in access.extents),
                       region=replace(region, dimensions=tuple(
            replace(d, start=shift(d.start, axis['axis_id'], distance * step)) for d in region.dimensions)))

    def intersect(self, a, b, events):
        status, equal = self.relation_domain(a, b, events)
        if status != 'comparable':
            from ...semantics.scheduling_plan.access_regions.geometry import RegionIntersection
            return RegionIntersection(status, reason='input_alias_unresolved' if status == 'unknown' else '')
        result = intersect_regions(self.project(a, events[a.event_ref]), self.project(b, events[b.event_ref]), equal_symbols=equal)
        if result.status == 'unknown' and self.dimension_disjoint(a, b, events, equal):
            from ...semantics.scheduling_plan.access_regions.geometry import RegionIntersection
            return RegionIntersection('empty', reason='native_separated_coordinate_dimension')
        return result

    def dimension_disjoint(self, a, b, events, equal):
        """Negative proof only, over one comparable coordinate at a time.

        Raw source boxes overapproximate residuals. Unknown state is never
        cancelled, and thread coordinates on opposite sides are independent.
        """
        left, right = self.project(a, events[a.event_ref]), self.project(b, events[b.event_ref])
        if any('loop_step_unresolved' in r.reasons for r in (left, right)):
            return False
        if not (a.view_ref == b.view_ref and left.frame_basis and right.frame_basis
                and len(a.offsets) == len(b.offsets) == len(left.dimensions) == len(right.dimensions)):
            return False
        shared = {self.m.symbol_objects[s] for s in equal}
        for index, (x, nx, y, ny) in enumerate(zip(a.offsets, a.extents, b.offsets, b.extents)):
            if any(reason in ('coordinate_overflow_unproven', 'coordinate_dtype_unresolved')
                   for d in (left.dimensions[index], right.dimensions[index]) for reason in d.reasons):
                continue
            terms = (x, nx, y, ny)
            if any(not hasattr(v, 'dtype') for v in terms):
                continue
            # This proof compares scalar interval endpoints. A vector address
            # denotes ALL lanes, not a scalar cast or a lane-wise comparison:
            # lane 0 of one access can alias lane 1 of the other. Unsupported
            # vector forms leave this dimension unknown; another dimension
            # may still prove separation.
            def lane_bounds(value):
                if 'x' not in str(value.dtype):
                    return value, value
                if isinstance(value, self.t.Broadcast):
                    return lane_bounds(value.value)
                if isinstance(value, self.t.Ramp):
                    lanes = number(value.lanes)
                    dtype = str(value.base.dtype)
                    digits = dtype[3:] if dtype.startswith('int') else dtype[4:] if dtype.startswith('uint') else ''
                    # Prove the widened hull arithmetic itself cannot wrap.
                    # Wider/scalable forms stay unknown rather than computing
                    # int64 endpoints and then checking already-wrapped values.
                    bits = int(digits) if digits.isdigit() else None
                    if (lanes is not None and lanes > 0 and bits is not None
                            and bits <= 32 and (1 << bits) * lanes < (1 << 63)):
                        start = self.t.Cast('int64', value.base)
                        end = start + self.t.Cast('int64', value.stride) * (lanes - 1)
                        return self.t.Min(start, end), self.t.Max(start, end)
                return None
            hulls = [lane_bounds(v) for v in terms]
            if any(h is None for h in hulls):
                continue
            vector_hulls = [(str(v.dtype).split('x')[0], h) for v, h in zip(terms, hulls)
                            if 'x' in str(v.dtype)]
            x, xmax = hulls[0]
            y, ymax = hulls[2]
            nx = hulls[1][1] if x.same_as(xmax) else xmax - x + hulls[1][1]
            ny = hulls[3][1] if y.same_as(ymax) else ymax - y + hulls[3][1]
            terms = (x, nx, y, ny)
            variables, unsafe = set(), []
            def inspect(n):
                if isinstance(n, self.t.Var):
                    variables.add(n)
                if isinstance(n, self.t.BufferLoad):
                    unsafe.append(n)
                if isinstance(n, self.t.Call) and getattr(n.op, 'name', '').split('.')[-1] not in ('bitwise_xor', 'bitwise_and', 'bitwise_or'):
                    unsafe.append(n)
            for v in terms:
                self.t.stmt_functor.post_order_visit(v, inspect)
            if unsafe:
                continue
            analyzer = self.f.q.tvm.arith.Analyzer()
            mapping = {v: self.t.Var(v.name + '_other', str(v.dtype)) for v in variables if v not in shared}
            domains = {}
            for access, rename in ((a, {}), (b, mapping)):
                for axis in self.m.contexts[events[access.event_ref].context_ref].axes:
                    var = self.m.symbol_objects[axis['axis_id']]
                    lo, n, step = number(axis['lower'].value), number(axis['extent'].value), number(axis.get('step', 1))
                    if var not in variables or lo is None or n is None or step is None or n <= 0:
                        continue
                    last = lo + (n - 1) * step
                    symbol = rename.get(var, var)
                    lower, upper = min(lo, last), max(lo, last)
                    if symbol in domains:
                        lower, upper = min(lower, domains[symbol][0]), max(upper, domains[symbol][1])
                    domains[symbol] = (lower, upper)
            for symbol, (lower, upper) in domains.items():
                analyzer.bind(symbol, self.f.q.tvm.ir.Range.from_min_extent(lower, upper-lower+1))
            safe = True
            for dtype, (lower, upper) in vector_hulls:
                signed = dtype.startswith('int')
                digits = dtype[3:] if signed else dtype[4:] if dtype.startswith('uint') else ''
                if not digits.isdigit():
                    safe = False
                    break
                bits = int(digits)
                low, high = (-(1 << (bits-1)), (1 << (bits-1))-1) if signed else (0, (1 << bits)-1)
                if analyzer.const_int_bound(lower).min_value < low or analyzer.const_int_bound(upper).max_value > high:
                    safe = False
                    break
            if not safe:
                continue
            y, ny = (self.t.stmt_functor.substitute(v, mapping) for v in (y, ny))
            bounds = [analyzer.const_int_bound(v) for v in (x, nx, y, ny)]
            if any(c.min_value < -(1 << 63) or c.max_value >= (1 << 63) for c in bounds):
                continue
            if bounds[1].min_value < 0 or bounds[3].min_value < 0:
                continue
            if any(bounds[i].max_value + bounds[i+1].max_value >= (1 << 63) for i in (0, 2)):
                continue
            x, nx, y, ny = (self.t.Cast('int64', v) for v in (x, nx, y, ny))
            if analyzer.can_prove(self.t.Or(x + nx <= y, y + ny <= x)):
                return True
        return False

    def subtract(self, a, b, events):
        status, equal = self.relation_domain(a, b, events)
        if status != 'comparable':
            return (a,)
        return tuple(replace(a, region=p) for p in subtract_region(
            self.project(a, events[a.event_ref]), self.project(b, events[b.event_ref]), equal_symbols=equal))

    def candidates(self, source, target, events, axis, extent):
        status, equal = self.relation_domain(source, target, events)
        if status != 'comparable':
            return RelativeOverlap('empty' if status == 'empty' else 'unresolved', reasons=('input_alias_unresolved',) if status == 'unknown' else ())
        step = number(axis.get('step', 1))
        lower = number(axis['lower'].value)
        if step is None or lower is None:
            return RelativeOverlap('unresolved', reasons=('loop_ordinal_map_unresolved',))
        def ordinal(value):
            if isinstance(value, Affine):
                coefficient = dict(value.terms).get(axis['axis_id'], 0)
                return Affine(tuple((s, c*step if s == axis['axis_id'] else c) for s,c in value.terms),
                              value.constant + coefficient*lower)
            if isinstance(value, Modulo):
                return replace(value, value=ordinal(value.value))
            if isinstance(value, QuotientSum):
                return replace(value, base=ordinal(value.base), quotients=tuple(
                    replace(q, numerator=ordinal(q.numerator)) for q in value.quotients))
            return value
        def normalized(access):
            r = self.project(access, events[access.event_ref])
            return replace(r, dimensions=tuple(replace(d, start=ordinal(d.start)) for d in r.dimensions))
        left, right = normalized(source), normalized(target)
        original = relative_overlap(left, right, axis['axis_id'], trip_count=extent, equal_symbols=equal)
        result = relative_candidates(left, right, axis['axis_id'], trip_count=extent,
                                     equal_symbols=equal)
        if original.status == 'empty' or result.status == 'empty':
            return RelativeOverlap('empty')
        family = intersect_families(original.family, result.family, extent)
        if family is None:
            return RelativeOverlap('empty')
        result = replace(result, family=family, reasons=tuple(dict.fromkeys((*original.reasons, *result.reasons))))
        if result.status == 'unresolved' and self.native_disjoint(source, target, events, axis, extent):
            return RelativeOverlap('empty')
        return result

    def native_disjoint(self, source, target, events, axis, extent):
        """Bounded negative proof only; each pair needs one separated dimension.

        Substitute only the main axis. Other same-iteration coordinates are
        independent unless they are enclosing axes or same-lane local storage.
        This creates no loop events, coverage image, ordering or workload.
        """
        lo, step = number(axis['lower'].value), number(axis.get('step', 1))
        if lo is None or step is None or not 2 <= extent <= 16:
            return False
        equal = []
        for access in (source, target):
            common = set()
            before_loop = True
            for item in self.m.contexts[events[access.event_ref].context_ref].axes:
                ref = item['axis_id']
                if ref == axis['axis_id']:
                    before_loop = False
                if (item['kind'] == 'temporal_loop' and before_loop or
                        item['kind'] == 'physical_thread' and
                        source.scope.startswith('local') and target.scope.startswith('local')):
                    common.add(ref)
            equal.append(common)
        var = self.m.symbol_objects[axis['axis_id']]
        def at(access, ordinal):
            mapping = {var: self.t.const(lo + ordinal * step, str(var.dtype))}
            substitute = lambda v: self.t.stmt_functor.substitute(v, mapping) if hasattr(v, 'dtype') else v
            return replace(access, offsets=tuple(map(substitute, access.offsets)),
                           extents=tuple(map(substitute, access.extents)), region=None)
        for distance in range(1, extent):
            for ordinal in range(extent - distance):
                if not self.dimension_disjoint(at(source, ordinal), at(target, ordinal + distance),
                                               events, equal[0] & equal[1]):
                    return False
        return True
