"""Recursive WGMMA commit/wait ordinals, not completion or owner joining."""
from dataclasses import replace

from ..contracts import (AsyncQueueIdentity, QueueChannel, QueueCursor,
                         QueueEndpoint, QueueStreamSummary, QueueStreams,
                         OrdinalImage)
from .domains import constant, domain_gaps
from .ordinal_arithmetic import LIMIT, count_occurrences, invert_ordinal
from .occurrence_fold import fold_occurrences
from .participants import _bounds, select_participants
from .sequence import _gap


COMMIT = QueueChannel('commit')


def _wait_channel(effect, limit):
    return QueueChannel('wait', effect.source, effect.effect_index, limit)


def _limit(effect):
    # Use original operands, not a pre-simplified value that may hide overflow.
    index = 15 if effect.origin == 'tile_implicit' else 0
    if len(effect.operands) <= index:
        return None, ('queue_wait_operand_not_interpreted',)
    value = constant(effect.operands[index], effect.domain)
    if value is None:
        return None, ('queue_wait_limit_not_constant',)
    if not 0 <= value <= 7:
        return None, ('queue_wait_limit_out_of_range',)
    return value, ()


def lookup_queue_cursor(streams, summary, row, channel):
    """A missing/unknown prefix is not an implicit zero."""
    if (not any(s is summary for s in streams.summaries) or
            not any(e is row for e in summary.endpoints)):
        return None, ('queue_cursor_occurrence_not_owned',)
    reasons = tuple(dict.fromkeys(g.reason for g in streams.gaps + summary.gaps))
    if reasons:
        return None, reasons
    if not any(c.channel == channel for c in summary.totals):
        return None, ('queue_cursor_channel_unknown',)
    cursor = next((c for c in row.cursors if c.channel == channel), None)
    if cursor is None:
        return None, ('queue_cursor_prefix_missing',)
    return cursor, ()


def build_queue_ordinal_map(streams, summary, row):
    """Validate original family ownership before using the common inverse."""
    from tilelang import tvm
    t = tvm.tirx
    q = t.Var('queue_ordinal', 'int64')
    absent = OrdinalImage(row.domain, q, image=t.const(False, 'bool'))
    if row.advances is None:
        return replace(absent, gaps=('queue_endpoint_not_advancing',))
    cursor, reasons = lookup_queue_cursor(streams, summary, row, row.advances)
    if reasons:
        return replace(absent, gaps=reasons)
    # This slice has no slot visit/epoch axes. Blocks/loops never reset queues.
    return invert_ordinal(row.domain, cursor.value, ordinal=q)


def rank_queue_streams(inventory, participants):
    """Keep source-qualified prefixes for every effect and operation boundary.

    Reuses the addressed-stream fold and arithmetic. Unknown input facts remain
    attached; no kernel refusal or zero-count completion fallback is introduced.
    """
    if inventory.root is not participants.root:
        raise ValueError('queue inventory and participant tree must share identity')
    events, owners = {}, {}
    gaps = list(inventory.gaps)
    seen = set()
    for effect in inventory.effects:
        if id(effect) in seen:
            continue
        seen.add(id(effect))
        events.setdefault((effect.source, id(effect.domain)), []).append(effect)
    for items in events.values():
        items.sort(key=lambda e: e.effect_index)
        if len({e.effect_index for e in items}) != len(items):
            gaps.append(_gap(items[0].source, 'duplicate_queue_effect_identity'))
    for owner in participants.owners:
        owners.setdefault((owner.source, id(owner.domain)), []).append(owner.owner_id)

    relevant = tuple(e for e in inventory.effects if e.mechanism == 'wgmma')
    if relevant and not participants.cells:
        gaps.append(_gap(inventory.root.source, 'queue_participant_cells_unavailable'))
    summaries = []
    visited = set()
    for cell in participants.cells:
        box = cell.participants
        active = tuple(e for e in relevant
                       if not select_participants(e.domain, box).empty)
        if not active:
            continue
        physical = box.axes
        if not physical or any(not all(any(a is p for a in e.domain.axes)
                                        for p in physical) for e in active):
            gaps.append(_gap(active[0].source, 'queue_physical_scope_not_interpreted'))
            continue
        scope = min(physical, key=lambda a: len(a.source.path)).source
        identity = AsyncQueueIdentity(scope, box, 'wgmma')
        local_gaps = []

        def gap(source, reason):
            local_gaps.append(_gap(source, reason))

        def supported(domain, source):
            reasons = domain_gaps(domain)
            for reason in reasons:
                gap(source, reason)
            if reasons:
                return False
            for axis in domain.axes:
                bounds = _bounds(domain, axis)
                if (axis.execution not in ('thread', 'temporal', 'coherent_parameter') or
                        bounds is None or
                        not -LIMIT <= axis.start <= axis.start+axis.extent <= LIMIT or
                        not -LIMIT <= bounds[0] <= bounds[1] <= LIMIT or
                        bounds[1]-bounds[0] > LIMIT):
                    gap(source, 'queue_coordinate_not_interpreted')
                    return False
            return True

        def counts(terms, fixed, prefix=None):
            grouped = {}
            for term in terms:
                grouped.setdefault(term.advances, []).append(term)
            result = {}
            for channel, items in grouped.items():
                value, bound = count_occurrences(items, fixed, prefix)
                result[channel] = QueueCursor(channel, value, bound)
            return result

        def offset(rows, additions):
            output = []
            for row in rows:
                cursors = {c.channel: c for c in row.cursors}
                for key, value in additions.items():
                    previous = cursors.get(key)
                    if previous is not None:
                        bound = previous.upper_bound + value.upper_bound
                        if bound > LIMIT:
                            raise OverflowError('queue_cursor_exceeds_int64')
                        value = replace(value, value=previous.value+value.value,
                                        upper_bound=bound)
                    cursors[key] = value
                output.append(replace(row, cursors=tuple(cursors.values())))
            return output

        def local(node, domain):
            key = (node.source, id(node.domain))
            attached = tuple(owners.get(key, ()))
            source_effects = events.get(key, ())
            if not attached and not source_effects:
                return [], []
            advancing = any(e.mechanism == identity.mechanism and
                            e.kind in ('commit', 'group_wait') for e in source_effects)
            # A non-advancing tile/element boundary does not create a queue
            # occurrence. Its original domain remains attached to the snapshot.
            valid = supported(domain, node.source) if advancing else True
            rows, terms = [], []
            if attached:
                rows.append(QueueEndpoint(node.source, domain, 'issue_before',
                                          owner_ids=attached))
            for effect in source_effects:
                channel, limit, reasons = None, None, ()
                if effect.mechanism == identity.mechanism:
                    visited.add(id(effect))
                    if effect.kind == 'commit':
                        channel = COMMIT
                    elif effect.kind == 'group_wait':
                        limit, reasons = _limit(effect)
                        channel = _wait_channel(effect, limit)
                row = QueueEndpoint(node.source, domain, 'effect', effect,
                    effect.owner_ids, channel if valid else None, limit, gaps=reasons)
                rows.extend(offset([row], counts(terms, domain.axes)))
                if row.advances is not None:
                    terms.append(row)
            if attached:
                rows.extend(offset([QueueEndpoint(node.source, domain, 'issue_after',
                    owner_ids=attached)], counts(terms, domain.axes)))
            return rows, terms

        try:
            rows, terms = fold_occurrences(inventory.root,
                qualify=lambda d: select_participants(d, box),
                local=local, counts=counts, offset=offset,
                loop_gap=lambda source: gap(source, 'queue_loop_axis_not_identified'))
            totals = counts(terms, inventory.root.domain.axes)
            # Every known channel has an explicit zero before its first event.
            totals.setdefault(COMMIT, QueueCursor(COMMIT, 0, 0))
            rows = offset(rows, {k: replace(c, value=0, upper_bound=0)
                                 for k, c in totals.items()})
        except OverflowError as error:
            gap(inventory.root.source, str(error))
            rows, totals = [], {}
        summaries.append(QueueStreamSummary(identity, tuple(rows),
            tuple(totals.values()), tuple(dict.fromkeys(local_gaps))))
    for effect in relevant:
        if not effect.domain.empty and id(effect) not in visited:
            gaps.append(_gap(effect.source, 'queue_event_not_ranked'))
    return QueueStreams(inventory, participants, tuple(summaries),
                        tuple(dict.fromkeys(gaps)))
