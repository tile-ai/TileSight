"""Compositional logical-tile scope transfers.

One region/frontier algebra serves operation summaries, sequence composition and
application to a caller state. No flattened writer search or second resolver.
Temporal closure is deliberately a separately reviewed extension of this seam.
"""

from dataclasses import replace

from ..contracts import (AccessOccurrence, AllocationFrontier, DataDependency,
                         InterpretationGap, Op, RegionFrontier, SequenceState,
                         SequenceTransfer, SourceRef)
from .regions import _allocation, compare, normalize, subtract


def _gap(source, reason, suffix=''):
    return InterpretationGap(source.node_id + ':sequence:' + reason + suffix,
        'data_transfer', 'logical_tile_sequence', reason, (source,))


def _remaining(frontiers, writes, context):
    result = []
    for old in frontiers:
        pieces = (old.region,)
        for write in writes:
            residual = []
            for piece in pieces:
                parts, reason = subtract(piece, write.region, context)
                if parts is None:
                    return None, reason
                residual.extend(parts)
            pieces = tuple(residual)
        result.extend(replace(old, region=piece) for piece in pieces)
    return tuple(result), ''


def _edges(frontiers, targets, kind, context, *, include_self=False):
    result = []
    for target in targets:
        for old in frontiers:
            relation = compare(old.region, target.region, context)
            if relation.kind == 'unresolved' or relation.used_bytes:
                return None, relation.reason or 'byte_partition_not_projected_to_source_view'
            different_rounds=any(a.axis.source==b.axis.source and
                                 (a.interval[1]<=b.interval[0] or b.interval[1]<=a.interval[0])
                                 for a in old.occurrence.iterations for b in target.occurrence.iterations)
            if (relation.kind != 'disjoint' and
                    (include_self or different_rounds or
                     old.occurrence.operation_key != target.occurrence.operation_key)):
                result.append(DataDependency(old.occurrence, target.occurrence, kind,
                                             relation.intersection))
    return tuple(result), ''


def _ordinary(op):
    return (isinstance(op, Op) and op.kind in ('elementwise', 'reduce') and
            op.actor is None and op.engine in (None, 'cuda') and
            op.barrier is None and op.ring is None and not op.window and bool(op.accesses))


def _logical_access(access):
    p, s = access.participation, access.storage
    return ((s.synthetic or s.scope == 'register' or s.scope.startswith('local.fragment')) and
            not (p.temporal or p.logical_lanes or p.lane_bindings or p.physical_threads or
                 p.thread_selection or p.physical_binding is not None))


def _frontiers(occurrences, mode):
    return tuple(RegionFrontier(x, x.region) for x in occurrences if x.region.access.mode == mode)


def _select(frontiers, storage):
    return tuple(x for x in frontiers if _allocation(x.region.access.storage, storage))


def _leaf_bucket(storage, occurrences, context, *, participant_mode=False):
    """One read-before-write transaction, independent of operand list order."""
    for occurrence in occurrences:
        region = occurrence.region
        if not participant_mode and not _logical_access(region.access):
            return None, 'participation_or_storage_not_interpreted'
        if region.bounds is None:
            return None, region.reason or 'indexed_region'
        if region.access.mode not in ('read', 'write'):
            return None, 'access_mode_not_interpreted'
    reads, writes = _frontiers(occurrences, 'read'), _frontiers(occurrences, 'write')
    readers, reason = _remaining(reads, writes, context)
    if readers is None:
        return None, reason
    return (AllocationFrontier(storage, writes, readers), reads, writes), ''


def _operation(node, *, owner=None, participants=None, physical_accesses=None):
    aggregate = (len(node.products) == 1 and node.aggregate_basis == 'synchronous_tile' and
                 node.products[0].kind in ('load', 'store', 'move', 'elementwise', 'reduce'))
    if len(node.products) != 1 or not (_ordinary(node.products[0]) or aggregate):
        return SequenceTransfer(SequenceState(unknown_effects=True),
            gaps=(_gap(node.source, 'operation_completion_or_effects_not_interpreted'),))
    buckets, grouped = [], {}
    for operand, access in enumerate(node.products[0].accesses):
        if participants is None:
            region = normalize(access, node.domain)
        else:
            from .participants import participant_region
            region = participant_region(access,node.domain,owner.domain)
        if region.empty:
            continue
        key = node.product_keys[0] if len(node.product_keys) == 1 else None
        occurrence = AccessOccurrence(node.source, key[1] if key is not None else 0, operand, region,
            owner_id=owner.owner_id if owner is not None else None,participants=participants,
            domain=node.domain, product_key=key)
        if physical_accesses is not None and access.storage.scope in ('shared','shared.dyn','global'):
            physical_accesses.append(occurrence)
        index = next((i for i, b in enumerate(buckets) if _allocation(b.storage, access.storage)), None)
        if index is None:
            index = len(buckets)
            buckets.append(AllocationFrontier(access.storage))
        grouped.setdefault(index, []).append(occurrence)
    entry, first, unresolved, gaps = [], [], [], []
    for index, occurrences in grouped.items():
        result, reason = _leaf_bucket(buckets[index].storage, occurrences,
                                      node.domain.expression_context,participant_mode=participants is not None)
        if result is None:
            buckets[index] = replace(buckets[index], unresolved=tuple(occurrences))
            unresolved.extend(x for x in occurrences if x.region.access.mode == 'read')
            gaps.append(_gap(node.source, reason, ':' + str(index)))
        else:
            buckets[index], reads, writes = result
            entry.extend(reads)
            first.extend(writes)
    return SequenceTransfer(SequenceState(tuple(buckets)), entry_reads=tuple(entry),
        unresolved_reads=tuple(unresolved), gaps=tuple(gaps), first_writes=tuple(first))


def _compose_bucket(a, b, entry, first, previous_first, context):
    """One allocation transaction: commit all boundary classifications or none."""
    if a.unresolved or b.unresolved:
        return None, 'allocation_transfer_already_unresolved'
    dependencies = []
    for frontier, targets, kind in ((a.writers, entry, 'RAW'), (a.writers, first, 'WAW'),
                                    (a.readers, first, 'WAR')):
        edges, reason = _edges(frontier, targets, kind, context)
        if edges is None:
            return None, reason
        dependencies.extend(edges)
    outputs = []
    for frontiers, writes in ((entry, a.writers), (first, previous_first),
                              (a.writers, first), (a.readers, first)):
        residual, reason = _remaining(frontiers, writes, context)
        if residual is None:
            return None, reason
        outputs.append(residual)
    entry, first, writers, readers = outputs
    return (replace(a, writers=writers + b.writers, readers=readers + b.readers),
            tuple(dependencies), entry, first), ''


def specialize(summary, context):
    """Restrict existing boundary geometry; never reconstruct an old operand.

    Bounds have already passed finite-width normalization. Simplifying these
    mathematical coordinates under a narrower domain preserves cut fragments.
    Child summaries remain read-only diagnostic snapshots, not live frontiers.
    Existing gaps remain gaps even when their diagnostic regions become empty.
    """
    def region(value):
        if value.bounds is None or value.empty:
            return value
        bounds = tuple(tuple(x if type(x) is int else context.analyzer.simplify(x)
                             for x in pair) for pair in value.bounds)
        empty = any((hi <= lo if type(hi) is int and type(lo) is int else
                     bool(context.analyzer.can_prove(hi <= lo))) for lo, hi in bounds)
        return replace(value, bounds=bounds, empty=empty)

    def occurrence(value):
        return replace(value, region=region(value.region))

    def occurrences(values):
        return tuple(item for value in values
                     if not (item := occurrence(value)).region.empty)

    def frontiers(values):
        result = []
        for value in values:
            fragment = region(value.region)
            if not fragment.empty:
                result.append(replace(value, occurrence=occurrence(value.occurrence),
                                      region=fragment))
        return tuple(result)

    dependencies = []
    for edge in summary.dependencies:
        fragment = region(edge.intersection)
        if not fragment.empty:
            dependencies.append(replace(edge, source=occurrence(edge.source),
                target=occurrence(edge.target), intersection=fragment))
    allocations = tuple(replace(bucket, writers=frontiers(bucket.writers),
        readers=frontiers(bucket.readers), unresolved=occurrences(bucket.unresolved))
        for bucket in summary.state.allocations)
    return replace(summary, state=replace(summary.state, allocations=allocations),
        dependencies=tuple(dependencies), entry_reads=frontiers(summary.entry_reads),
        first_writes=frontiers(summary.first_writes),
        unresolved_reads=occurrences(summary.unresolved_reads))


def compose(left, right, context, *, source=None):
    """A followed by B, using only scope boundaries, never B's source subtree.

    Inputs are specialized to the common effective subdomain. Known internal edges
    survive an unknown incoming definition; uncertain *boundary* links do not.
    An unknown effect taints subsequent transfers, not earlier resolved work.
    """
    left, right = specialize(left, context), specialize(right, context)
    source = source or SourceRef(('scope-composition',))
    buckets = list(left.state.allocations)
    dependencies = list(left.dependencies + right.dependencies)
    entry, first = list(left.entry_reads), list(left.first_writes)
    unresolved = list(left.unresolved_reads + right.unresolved_reads)
    gaps = list(left.gaps + right.gaps)
    for b in right.state.allocations:
        index = next((i for i, a in enumerate(buckets) if _allocation(a.storage, b.storage)), None)
        if index is None:
            index = len(buckets)
            buckets.append(AllocationFrontier(b.storage))
        a = buckets[index]
        demands, overwrites = _select(right.entry_reads, b.storage), _select(right.first_writes, b.storage)
        reason = 'enclosing_effects_not_interpreted' if left.state.unknown_effects else ''
        result = None
        if not reason:
            result, reason = _compose_bucket(a, b, demands, overwrites,
                                             _select(left.first_writes, a.storage), context)
        if result is None:
            # Keep the earlier state but taint this allocation. Do not publish
            # tentative first writes or claim B's missing reads are external.
            affected = tuple(x.occurrence for x in demands + overwrites + b.writers + b.readers)
            buckets[index] = replace(a, unresolved=a.unresolved + b.unresolved + affected)
            unresolved.extend(x.occurrence for x in demands)
            gaps.append(_gap(source, reason, ':' + str(index)))
        else:
            buckets[index], edges, reads, writes = result
            dependencies.extend(edges)
            entry.extend(reads)
            first.extend(writes)
    return SequenceTransfer(SequenceState(tuple(buckets), left.state.unknown_effects or right.state.unknown_effects),
        tuple(dependencies), tuple(entry), tuple(unresolved), tuple(gaps), tuple(first),
        left.children + right.children)


def summarize(node):
    """Compatibility seam; recursive interpretation has one case-aware owner."""
    from .choices import selected_summary
    return selected_summary(node)


def apply(summary, state, context, *, source=None):
    """Compose with a caller summary, returning the whole composed scope.

    A bare SequenceState is the legacy known-caller seam: it carries definitions
    only, not historical diagnostics or internal edges. Use the whole summary
    when those records must survive application; its first writes and entry
    requirements then also belong to the returned composed scope.
    """
    incoming = state if isinstance(state, SequenceTransfer) else SequenceTransfer(state)
    return compose(incoming, summary, context, source=source)


def transfer(node, state=None):
    """Compatibility seam; all version decisions are made by summary algebra."""
    result = summarize(node)
    return result if state is None else apply(result, state, node.domain.expression_context, source=node.source)
