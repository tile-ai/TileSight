"""Factored completion requirements of original tiles, without new work.

Cell alternatives refer to wait-return endpoints and retain exact coordinate
relations. No iteration enumeration, inverse wait search or universal progress
proof is performed. Program projection remains a separate consumer.
"""
from itertools import combinations
from math import prod

from ..contracts import (ParticipantBox, QueueObserverAlternative,
                         QueueCellRequirement, QueueOwnerRequirement,
                         QueueOwnerRequirements)
from .participants import _bounds
from .queue_completion import _domain_guard, _Unknown, _tir, _int
from .queue_streams import COMMIT
from .sequence import _gap


def _same_box(left, right):
    return (len(left.axes) == len(right.axes) and
            all(a is b for a, b in zip(left.axes, right.axes)) and
            left.intervals == right.intervals)


def _physical_box(domain):
    axes = tuple(sorted((a for a in domain.axes if a.execution == 'thread'),
                        key=lambda a: a.physical_tag))
    intervals = tuple(_bounds(domain, a) for a in axes)
    if not axes or any(r is None or r[0] >= r[1] for r in intervals):
        raise _Unknown('owner_participant_domain_not_interpreted')
    return ParticipantBox(axes, intervals)


def _required_cells(owner, partition):
    """Use the full partition, never only cells with observers."""
    target, selected, reasons = _physical_box(owner.domain), [], []
    for cell in partition:
        box = cell.participants
        if len(box.axes) != len(target.axes) or any(
                a is not b for a, b in zip(box.axes, target.axes)):
            reasons.append('owner_participant_axis_mismatch')
            continue
        intervals = tuple((max(a, c), min(b, d)) for (a, b), (c, d)
                          in zip(target.intervals, box.intervals))
        if any(a >= b for a, b in intervals):
            continue
        selected.append((cell, ParticipantBox(target.axes, intervals)))
        if owner.owner_id not in cell.owners:
            reasons.append('owner_participant_reference_missing')
    boxes = [b for _, b in selected]
    if any(all(max(a, c) < min(b, d) for (a, b), (c, d) in
               zip(left.intervals, right.intervals))
           for left, right in combinations(boxes, 2)):
        reasons.append('owner_participant_partition_overlaps')
    volume = lambda b: prod(hi-lo for lo, hi in b.intervals)
    if sum(volume(b) for b in boxes) != volume(target):
        reasons.append('owner_participant_partition_incomplete')
    return target, selected, tuple(dict.fromkeys(reasons))


def _coordinates(domain, prefix):
    _, t = _tir()
    return tuple((a, t.Var('%s_%d' % (prefix, i), a.variable.dtype))
                 for i, a in enumerate(domain.axes) if a.execution == 'temporal')


def _observer(owner, coordinates, relation, summary, prefix):
    """Freshen target variables before identifying the original source tuple."""
    _, t = _tir()
    source = relation.source_coordinates
    if len(source) != len(coordinates) or any(
            sum(a is b for b, _ in source) != 1 for a, _ in coordinates):
        raise _Unknown('owner_completion_source_axes_missing')
    parameters = tuple(a for a in owner.domain.axes
                       if a.execution == 'coherent_parameter')
    wait = relation.cut.wait
    if any(a.execution == 'coherent_parameter' and not any(a is b for b in parameters)
           for a in wait.domain.axes):
        raise _Unknown('owner_completion_parameter_not_shared')
    wait_coordinates = _coordinates(wait.domain, prefix + '_wait')
    mapping = {a.variable: v for a, v in wait_coordinates}
    group, bound = None, 0
    if isinstance(relation.group, t.Var) and not any(
            relation.group.same_as(a.variable) for a in wait.domain.axes):
        group = t.Var(prefix + '_group', relation.group.dtype)
        bound = next(c.upper_bound for c in summary.totals if c.channel == COMMIT)
        mapping[relation.group] = group
    condition = t.And(t.stmt_functor.substitute(
        _domain_guard(owner.domain), {a.variable: v for a, v in coordinates}),
        t.stmt_functor.substitute(relation.condition, mapping))
    for axis, value in coordinates:
        original = next(v for a, v in source if a is axis)
        condition = t.And(condition, value == t.stmt_functor.substitute(original, mapping))
    if group is not None:
        condition = t.And(condition, t.And(group >= _int(0), group < _int(bound)))
    allowed = ([v for _, v in coordinates + wait_coordinates] +
               [a.variable for a in parameters] + ([] if group is None else [group]))
    variables = []
    t.stmt_functor.post_order_visit(condition,
        lambda v: variables.append(v) if isinstance(v, t.Var) else None)
    if any(not any(v.same_as(a) for a in allowed) for v in variables):
        raise _Unknown('owner_completion_free_coordinate')
    return QueueObserverAlternative(relation, wait, wait_coordinates,
                                    group, bound, condition)


def join_queue_owners(completions):
    """AND physical requirements, OR guarded wait-return alternatives per cell."""
    streams = completions.streams
    participants = streams.participants
    effects = {}
    for effect in streams.inventory.effects:
        if (effect.kind == 'commit' and effect.mechanism == 'wgmma'
                and effect.origin == 'tile_implicit'):
            for owner_id in effect.owner_ids:
                effects.setdefault(owner_id, []).append(effect)
    requirements, gaps = [], list(completions.gaps)
    for owner in participants.owners:
        original = effects.get(owner.owner_id, ())
        if not original:
            continue
        coordinates = _coordinates(owner.domain, 'owner_%d_source' % owner.owner_id)
        try:
            target, selected, reasons = _required_cells(owner, participants.cells)
        except _Unknown as error:
            gaps.append(_gap(owner.source, str(error)))
            continue
        owner_gaps = [_gap(owner.source, r) for r in reasons]
        cells = []
        for cell_index, (cell, box) in enumerate(selected):
            local, commits, observers = [], [], []
            summaries = [s for s in streams.summaries if s.identity.mechanism == 'wgmma'
                         and _same_box(s.identity.participants, cell.participants)]
            if len(summaries) != 1:
                local.append('owner_queue_cell_not_identified')
            else:
                summary = summaries[0]
                commits = [row for row in summary.endpoints if row.advances == COMMIT
                           and any(row.effect is e for e in original)]
                if (len(original) != 1 or len(commits) != 1 or
                        original[0].source != owner.source or
                        original[0].domain is not owner.domain or
                        original[0].owner_ids != (owner.owner_id,)):
                    local.append('owner_commit_not_identified')
                elif not _same_box(_physical_box(commits[0].domain), box):
                    local.append('owner_commit_participants_mismatch')
                else:
                    for index, relation in enumerate(completions.relations):
                        if relation.commit is not commits[0]:
                            continue
                        if (relation.cut.queue is not summary.identity or
                                not any(relation.cut is cut for cut in completions.cuts) or
                                not any(relation.cut.wait is row for row in summary.endpoints)
                                or relation.cut.gaps):
                            local.append('owner_observer_not_identified')
                            continue
                        try:
                            observers.append(_observer(owner, coordinates, relation, summary,
                                'owner_%d_cell_%d_observer_%d' %
                                (owner.owner_id, cell_index, index)))
                        except _Unknown as error:
                            local.append(str(error))
            if not observers:
                local.append('owner_cell_without_completion_observer')
            local = tuple(dict.fromkeys(local))
            cells.append(QueueCellRequirement(box, tuple(commits), tuple(observers), local))
            owner_gaps.extend(_gap(owner.source, r) for r in local)
        owner_gaps = tuple(dict.fromkeys(owner_gaps))
        requirements.append(QueueOwnerRequirement(owner, target, coordinates,
                                                  tuple(cells), reasons, owner_gaps))
        gaps.extend(owner_gaps)
    return QueueOwnerRequirements(completions, tuple(requirements),
                                  tuple(dict.fromkeys(gaps)))
