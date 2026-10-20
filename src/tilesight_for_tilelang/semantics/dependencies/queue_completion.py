"""Source-qualified WGMMA completion cuts, without enumerating iterations.

Queue counts and exact occurrence images are inputs. No new statement walk,
instruction cost, implicit synchronization or collective-owner join is added.
"""
from itertools import combinations

from ..contracts import (QueueCompletionWitness, QueueCompletionCut,
                         QueueGroupCompletion, QueueCompletions)
from .domains import expand_preserving_evaluation
from .ordinal_arithmetic import LIMIT, safe_rank
from .participants import _bounds
from .queue_streams import COMMIT, lookup_queue_cursor, build_queue_ordinal_map
from .sequence import _gap


class _Unknown(Exception):
    pass


def _tir():
    from tilelang import tvm
    return tvm, tvm.tirx


def _int(value):
    return _tir()[1].IntImm('int64', value)


def _or(values):
    _, t = _tir()
    result = t.const(False, 'bool')
    for value in values:
        result = t.Or(result, value)
    return result


def _domain_guard(domain):
    """Keep target applicability explicit; analyzer assumptions are not output."""
    _, t = _tir()
    guard = t.const(True, 'bool')
    for axis in domain.axes:
        if axis.execution not in ('temporal', 'coherent_parameter'):
            continue
        bounds = _bounds(domain, axis)
        if bounds is None:
            raise _Unknown('queue_target_domain_not_interpreted')
        lo, hi = bounds
        value = t.Cast('int64', axis.variable)
        guard = t.And(guard, t.And(value >= _int(lo), value < _int(hi)))
    return guard


class _Context:
    def __init__(self, row):
        self.row = row
        self.context = row.domain.expression_context.fork()
        self.analyzer = self.context.analyzer

    def expr(self, raw):
        value, reason = expand_preserving_evaluation(raw, self.row.domain)
        if reason:
            raise _Unknown('queue_expression:' + reason)
        value = _int(value) if type(value) is int else value
        if not safe_rank(value, self.context):
            raise _Unknown('queue_completion_arithmetic_not_interpreted')
        return self.analyzer.simplify(value)

    def proves(self, condition, guard=None):
        _, t = _tir()
        if guard is None:
            return bool(self.analyzer.can_prove(condition))
        if self.analyzer.can_prove(t.Not(guard)):
            return True
        with self.analyzer.constraint_scope(guard):
            return bool(self.analyzer.can_prove(condition))


class _Index:
    def __init__(self, streams, summary):
        self.streams, self.summary = streams, summary
        self.channels, self.views, self.partitions = {}, {}, {}
        for row in summary.endpoints:
            if row.advances is not None:
                self.channels.setdefault(row.advances, []).append(row)

    def cursor(self, row, channel):
        cursor, reasons = lookup_queue_cursor(self.streams, self.summary, row, channel)
        if reasons:
            raise _Unknown(reasons[0])
        return _Context(row).expr(cursor.value)

    def view(self, row):
        if id(row) not in self.views:
            view = build_queue_ordinal_map(self.streams, self.summary, row)
            if view.gaps:
                raise _Unknown(view.gaps[0])
            self.views[id(row)] = view
        return self.views[id(row)]

    def partition(self, context, channel):
        """Certify a full ordinal interval from exact disjoint finite images.

        This uses static source families, not dynamic groups. Injectivity and
        rectangular-domain validity come from the existing ordinal inverse.
        Cardinality plus disjointness establishes coverage independently of a
        particular query's nested Max/Select expression.
        """
        tvm, t = _tir()
        parameters = tuple(a for a in context.row.domain.axes
                           if a.execution == 'coherent_parameter')
        key = (channel, tuple((id(a), _bounds(context.row.domain, a))
                              for a in parameters))
        if key in self.partitions:
            return self.partitions[key]
        self.partitions[key] = None
        families = self.channels.get(channel, ())
        if not families:
            return None
        q, images, cardinality, bounds = t.Var('partition_ordinal', 'int64'), [], 0, []
        for source in families:
            view = self.view(source)
            size = 1
            for axis in source.domain.axes:
                lo, hi = _bounds(source.domain, axis)
                if axis.execution == 'coherent_parameter':
                    if not any(axis is a for a in parameters):
                        return None
                    target = _bounds(context.row.domain, axis)
                    if target is None or not lo <= target[0] <= target[1] <= hi:
                        return None
                elif axis.execution == 'temporal':
                    size *= hi-lo
            image = t.stmt_functor.substitute(view.image, {view.ordinal: q})
            variables = []
            t.stmt_functor.post_order_visit(image,
                lambda v: variables.append(v) if isinstance(v, t.Var) else None)
            if any(not v.same_as(q) for v in variables):
                return None
            cardinality += size
            images.append(image)
            bounds.append(view.bounds)
        lo, hi = min(b[0] for b in bounds), max(b[1] for b in bounds)
        if not 0 < cardinality == hi-lo+1 <= LIMIT:
            return None
        interval = t.And(q >= _int(lo), q <= _int(hi))
        analyzer = tvm.arith.Analyzer()
        for image in images:
            with analyzer.constraint_scope(image):
                if not analyzer.can_prove(interval):
                    return None
        analyzer.bind(q, tvm.ir.Range.from_min_extent(_int(lo), _int(cardinality)))
        for left, right in combinations(images, 2):
            if not analyzer.can_prove(t.Not(t.And(left, right))):
                return None
        self.partitions[key] = (lo, hi)
        return lo, hi

    def locate(self, context, channel, ordinal, active):
        """Exact guarded source pieces, with coverage and uniqueness checks."""
        _, t = _tir()
        if context.proves(t.Not(active)):
            return ()
        pieces = []
        for source in self.channels.get(channel, ()):
            view = self.view(source)
            mapping = {view.ordinal: ordinal}
            guard = t.And(_domain_guard(context.row.domain),
                          t.And(active, t.stmt_functor.substitute(view.image, mapping)))
            for axis in source.domain.axes:
                if axis.execution != 'coherent_parameter':
                    continue
                if not any(axis is a for a in context.row.domain.axes):
                    raise _Unknown('queue_occurrence_parameter_not_shared')
                lo, hi = _bounds(source.domain, axis)
                guard = t.And(guard, t.And(axis.variable >= lo, axis.variable < hi))
            if context.proves(t.Not(guard)):
                continue
            coordinates = tuple((a, t.stmt_functor.substitute(v, mapping))
                                for a, v in view.coordinates)
            pieces.append((source, guard, coordinates))
        partition = self.partition(context, channel)
        if partition is not None and context.proves(t.And(
                ordinal >= _int(partition[0]), ordinal <= _int(partition[1])), active):
            return tuple(pieces)
        if not context.proves(_or(p[1] for p in pieces), active):
            raise _Unknown('queue_occurrence_not_covered')
        for left, right in combinations(pieces, 2):
            if not context.proves(t.Not(t.And(left[1], right[1]))):
                raise _Unknown('queue_occurrence_not_unique')
        return tuple(pieces)

    def before(self, row):
        """Known preceding guarantees plus gaps; never a guessed initial zero."""
        _, t = _tir()
        context = _Context(row)
        prefix, witnesses, gaps = _int(0), [], []
        for channel in self.channels:
            if channel.kind != 'wait':
                continue
            try:
                count = self.cursor(row, channel)
                active = count > 0
                # Zero is known absence, not failure to invert count-1.
                if context.proves(t.Not(active)):
                    continue
                for source, guard, coordinates in self.locate(
                        context, channel, count-1, active):
                    if source.gaps or source.wait_limit is None:
                        witnesses.append(QueueCompletionWitness(
                            source, count-1, coordinates, guard, None))
                        gaps.append('queue_prior_wait_limit_not_interpreted')
                        continue
                    committed = self.cursor(source, COMMIT)
                    # Source arithmetic was checked in its ORIGINAL domain.
                    # The exact inverse image guards all narrowed coordinates.
                    committed = t.stmt_functor.substitute(
                        committed, {a.variable: v for a, v in coordinates})
                    completed = t.Max(_int(0), committed-_int(source.wait_limit))
                    witnesses.append(QueueCompletionWitness(
                        source, count-1, coordinates, guard, completed))
                    prefix = t.Max(prefix, t.Select(guard, completed, _int(0)))
            except _Unknown as error:
                gaps.append(str(error))
        return (context.analyzer.simplify(prefix), tuple(witnesses),
                tuple(dict.fromkeys(gaps)))

    def associations(self, cut):
        """Associate the new interval, not all groups completed by later drains."""
        tvm, t = _tir()
        context = _Context(cut.wait)
        active = cut.after > cut.before
        if cut.gaps or context.proves(t.Not(active)):
            return ()
        if context.proves(cut.after-cut.before == 1, active):
            group = cut.before
        else:
            total = next(c for c in self.summary.totals if c.channel == COMMIT)
            if total.upper_bound <= 0:
                raise _Unknown('queue_completion_group_bound_not_interpreted')
            group = t.Var('completed_group', 'int64')
            context.context.bind_range(group, tvm.ir.Range.from_min_extent(
                _int(0), _int(total.upper_bound)))
        interval = t.And(active, t.And(group >= cut.before, group < cut.after))
        pieces = self.locate(context, COMMIT, group, interval)
        return tuple(QueueGroupCompletion(cut, source, group, coordinates, guard)
                     for source, guard, coordinates in pieces)


def resolve_queue_completions(streams):
    """Interpret per-cell cuts and source-coordinate relations, not whole owners."""
    _, t = _tir()
    cuts, relations, gaps = [], [], list(streams.gaps)
    for summary in streams.summaries:
        gaps.extend(summary.gaps)
        index = _Index(streams, summary)
        for row in summary.endpoints:
            if row.effect is None or row.effect.mechanism != 'wgmma' or row.effect.kind != 'group_wait':
                continue
            try:
                context = _Context(row)
                committed = index.cursor(row, COMMIT)
                before, witnesses, reasons = index.before(row)
                reasons = tuple(dict.fromkeys(reasons + row.gaps))
                after = (before if row.wait_limit is None else
                         context.analyzer.simplify(t.Max(before,
                             t.Max(_int(0), committed-_int(row.wait_limit)))))
                cut = QueueCompletionCut(summary.identity, row, committed,
                                         before, after, witnesses, reasons)
                cuts.append(cut)
                gaps.extend(_gap(row.source, reason) for reason in reasons)
                relations.extend(index.associations(cut))
            except _Unknown as error:
                gaps.append(_gap(row.source, str(error)))
    return QueueCompletions(streams, tuple(cuts), tuple(relations),
                            tuple(dict.fromkeys(gaps)))
