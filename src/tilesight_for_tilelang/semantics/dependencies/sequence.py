"""Recursive logical-tile sequence transfers, with allocation-local frontiers.

No TIR traversal, global writer search, SSA selection, or implicit synchronization
proof. This pre-cutover slice interprets ordinary logical tile values only.
"""

from dataclasses import replace

from ..contracts import (AccessOccurrence, AllocationFrontier, DataDependency,
                         InterpretationGap, Op, RegionFrontier, SequenceState,
                         SequenceTransfer)
from .regions import _allocation, compare, normalize, subtract


def _gap(node, reason, suffix=''):
    return InterpretationGap(node.source.node_id + ':sequence:' + reason + suffix,
        'data_transfer', 'logical_tile_sequence', reason, (node.source,))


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


def _edges(frontiers, accesses, kind, context):
    result = []
    for target in accesses:
        for old in frontiers:
            relation = compare(old.region, target.region, context)
            if relation.kind == 'unresolved' or relation.used_bytes:
                return None, relation.reason or 'byte_partition_not_projected_to_source_view'
            if relation.kind != 'disjoint' and old.occurrence.operation_key != target.operation_key:
                result.append(DataDependency(old.occurrence, target, kind, relation.intersection))
    return tuple(result), ''


def _transaction(bucket, occurrences, context):
    """All tentative results belong to one allocation; failure commits none."""
    reads = tuple(x for x in occurrences if x.region.access.mode == 'read')
    writes = tuple(x for x in occurrences if x.region.access.mode == 'write')
    if bucket.unresolved:
        return None, 'allocation_transfer_already_unresolved'
    for x in occurrences:
        if x.region.bounds is None:
            return None, x.region.reason or 'indexed_region'
        if x.region.access.mode not in ('read', 'write'):
            return None, 'access_mode_not_interpreted'
    dependencies = []
    for frontier, targets, kind in ((bucket.writers, reads, 'RAW'),
                                     (bucket.writers, writes, 'WAW'),
                                     (bucket.readers, writes, 'WAR')):
        edges, reason = _edges(frontier, targets, kind, context)
        if edges is None:
            return None, reason
        dependencies.extend(edges)
    entry, reason = _remaining(tuple(RegionFrontier(x, x.region) for x in reads),
                               bucket.writers, context)
    if entry is None:
        return None, reason
    old_writers, reason = _remaining(bucket.writers, writes, context)
    if old_writers is None:
        return None, reason
    # Reads from this operation are before its writes, not a self WAR edge.
    readers, reason = _remaining(bucket.readers + tuple(RegionFrontier(x, x.region) for x in reads),
                                 writes, context)
    if readers is None:
        return None, reason
    updated = replace(bucket, writers=old_writers + tuple(RegionFrontier(x, x.region) for x in writes),
                      readers=readers)
    return (updated, tuple(dependencies), entry), ''


def _ordinary(op):
    return (isinstance(op, Op) and op.kind in ('elementwise', 'reduce') and
            op.actor is None and op.engine in (None, 'cuda') and
            op.barrier is None and op.ring is None and not op.window and bool(op.accesses))


def _logical_access(access):
    p, s = access.participation, access.storage
    return ((s.synthetic or s.scope == 'register' or s.scope.startswith('local.fragment')) and
            not (p.temporal or p.logical_lanes or p.lane_bindings or p.physical_threads or
                 p.thread_selection or p.physical_binding is not None))


def _operation(node, state):
    # A generated multi-product leaf needs an explicit product-order contract.
    if len(node.products) != 1 or not _ordinary(node.products[0]):
        return SequenceTransfer(replace(state, unknown_effects=True),
            gaps=(_gap(node, 'operation_completion_or_effects_not_interpreted'),))
    op = node.products[0]
    buckets = list(state.allocations)
    grouped = {}
    for operand, access in enumerate(op.accesses):
        region = normalize(access, node.domain)
        if region.empty:
            continue
        occurrence = AccessOccurrence(node.source, 0, operand, region)
        index = next((i for i, bucket in enumerate(buckets) if _allocation(bucket.storage, access.storage)), None)
        if index is None:
            index = len(buckets)
            buckets.append(AllocationFrontier(access.storage))
        grouped.setdefault(index, []).append(occurrence)
    deps, entry, unresolved, gaps = [], [], [], []
    for index, occurrences in grouped.items():
        reason = ('enclosing_effects_not_interpreted' if state.unknown_effects else
                  'participation_or_storage_not_interpreted' if
                  any(not _logical_access(x.region.access) for x in occurrences) else '')
        result = None
        if not reason:
            result, reason = _transaction(buckets[index], occurrences, node.domain.expression_context)
        if result is None:
            bucket = buckets[index]
            buckets[index] = replace(bucket, unresolved=bucket.unresolved + tuple(occurrences))
            unresolved.extend(x for x in occurrences if x.region.access.mode == 'read')
            gaps.append(_gap(node, reason, ':' + str(index)))
        else:
            buckets[index], relations, requirements = result
            deps.extend(relations)
            entry.extend(requirements)
    return SequenceTransfer(SequenceState(tuple(buckets), state.unknown_effects),
        tuple(deps), tuple(entry), tuple(unresolved), tuple(gaps))


def transfer(node, state=None):
    """Compose one structured subtree; state and source tree are not mutated.

    Unknown structures preserve partial results and taint subsequent transfer;
    they are not flattened, skipped, or reported as kernel errors.
    """
    current = state if state is not None else SequenceState()
    if node.domain.empty:
        return SequenceTransfer(current)
    if node.gaps or node.domain.gaps or node.domain.axes:
        return SequenceTransfer(replace(current, unknown_effects=True),
            gaps=(_gap(node, 'execution_context_transfer_not_interpreted'),))
    if node.products:
        return _operation(node, current)
    if node.kind == 'branch':
        live = tuple(child for _, child in node.children if not child.domain.empty)
        if len(live) == 1:
            return transfer(live[0], current)
    elif node.kind in ('sequence', 'binding'):
        deps, entry, unresolved, gaps = [], [], [], []
        for _, child in node.children:
            result = transfer(child, current)
            current = result.state
            deps.extend(result.dependencies)
            entry.extend(result.entry_reads)
            unresolved.extend(result.unresolved_reads)
            gaps.extend(result.gaps)
        return SequenceTransfer(current, tuple(deps), tuple(entry), tuple(unresolved), tuple(gaps))
    elif node.kind == 'identity':
        return SequenceTransfer(current)
    return SequenceTransfer(replace(current, unknown_effects=True),
        gaps=(_gap(node, 'structure_transfer_not_interpreted:' + node.kind),))
