"""Invariant loop closure over a single body summary, without round expansion."""

from dataclasses import replace

from ..contracts import (AxisRelation, EffectiveDomain, IterationSelection, SequenceState,
                         SequenceTransfer)
from .domains import with_range
from .regions import _same
from .sequence import _edges, _gap, _remaining, _select, specialize


def _qualify(occurrence, axis, interval):
    return replace(occurrence, iterations=occurrence.iterations +
                   (IterationSelection(axis, interval),))


def _frontiers(frontiers, axis, interval):
    return tuple(replace(f, occurrence=_qualify(f.occurrence, axis, interval)) for f in frontiers)


def _relation(edge, axis, distance, target_interval):
    source_interval = tuple(x - distance for x in target_interval)
    return replace(edge, source=_qualify(edge.source, axis, source_interval),
                   target=_qualify(edge.target, axis, target_interval),
                   axis_relations=edge.axis_relations +
                   (AxisRelation(axis, axis, distance, target_interval),))


def _invariant(region, axis, context):
    from tilelang import tvm
    if region.bounds is None:
        return False
    t = tvm.tirx
    for pair in region.bounds:
        for bound in pair:
            if type(bound) is int:
                continue
            value = context.analyzer.simplify(t.stmt_functor.substitute(bound, context.vmap))
            variables = []
            t.stmt_functor.post_order_visit(value,
                lambda x: variables.append(x) if isinstance(x, t.Var) else None)
            if any(_same(x, axis.variable) for x in variables):
                return False
    return True


def _partition(frontiers, writes, context):
    outside, reason = _remaining(frontiers, writes, context)
    if outside is None:
        return None, reason
    inside, reason = _remaining(frontiers, outside, context)
    return ((inside, outside), '') if inside is not None else (None, reason)


def _close_bucket(bucket, entry, first, axis, context, active_interval):
    start, end = active_interval
    all_rounds, first_round, last_round = (start, end), (start, start+1), (end-1, end)
    carry = []
    if end-start > 1:
        for sources, targets, kind in ((bucket.writers, entry, 'RAW'),
                                       (bucket.writers, first, 'WAW'),
                                       (bucket.readers, first, 'WAR')):
            edges, reason = _edges(sources, targets, kind, context, include_self=True)
            if edges is None:
                return None, reason
            carry.extend(_relation(d, axis, 1, (start+1, end)) for d in edges)
    demands, reason = _partition(entry, first, context)
    if demands is None:
        return None, reason
    readers, reason = _partition(bucket.readers, first, context)
    if readers is None:
        return None, reason
    touched_entry, readonly_entry = demands
    touched_readers, readonly_readers = readers
    result = replace(bucket, writers=_frontiers(bucket.writers, axis, last_round),
        readers=(_frontiers(touched_readers, axis, last_round) +
                 _frontiers(readonly_readers, axis, all_rounds)))
    return (result, tuple(carry),
            _frontiers(touched_entry, axis, first_round) + _frontiers(readonly_entry, axis, all_rounds),
            _frontiers(first, axis, first_round)), ''


def close_loop(body, axis, context, *, active_interval=None):
    """Scope/axis identity is retained, including independently selected inner axes.

    A varying map stays a local gap; affine matching is not producer selection.
    The child record is the selected body snapshot, not an unselected template
    or a trace. Nested diagnostic children retain their own original snapshots.
    """
    start,end = active_interval or (axis.start,axis.start+axis.extent)
    if not axis.start <= start <= end <= axis.start+axis.extent:
        return SequenceTransfer(SequenceState(unknown_effects=True),
            gaps=(_gap(axis.source,'loop_interval_outside_declared_axis'),))
    if start == end:
        return SequenceTransfer(SequenceState())
    context = with_range(EffectiveDomain(context), axis.variable,
                         start, end-start).expression_context
    body = specialize(body, context)
    if not body.complete:
        return SequenceTransfer(SequenceState(unknown_effects=True),
            gaps=body.gaps + (_gap(axis.source, 'loop_body_not_fully_interpreted'),),
            children=((axis.source, body),))
    buckets, entry, first, dependencies, unresolved, gaps = [], [], [], [], [], []
    all_rounds = (start,end)
    for bucket in body.state.allocations:
        demands, writes = _select(body.entry_reads, bucket.storage), _select(body.first_writes, bucket.storage)
        internal = tuple(d for d in body.dependencies
                         if _select((d.source,), bucket.storage))
        regions = [f.region for f in demands + writes + bucket.writers + bucket.readers]
        regions += [r for d in internal for r in (d.source.region, d.target.region, d.intersection)]
        reason = ('varying_loop_region_not_closed' if
                  any(not _invariant(r, axis, context) for r in regions) else '')
        result = None
        if not reason:
            result, reason = _close_bucket(bucket, demands, writes, axis, context, all_rounds)
        if result is None:
            occurrences = tuple(f.occurrence for f in demands + writes + bucket.writers + bucket.readers)
            buckets.append(replace(bucket, writers=(), readers=(), unresolved=occurrences))
            unresolved.extend(f.occurrence for f in demands)
            gaps.append(_gap(axis.source, reason, ':' + str(len(buckets)-1)))
        else:
            closed, carries, reads, overwrites = result
            buckets.append(closed)
            entry.extend(reads)
            first.extend(overwrites)
            dependencies.extend(_relation(d, axis, 0, all_rounds) for d in internal)
            dependencies.extend(carries)
    return SequenceTransfer(SequenceState(tuple(buckets)), tuple(dependencies), tuple(entry),
        tuple(unresolved), tuple(gaps), tuple(first), ((axis.source, body),))
