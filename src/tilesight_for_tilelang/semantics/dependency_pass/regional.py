"""Qualified access frontiers and conflict candidates, never scheduling edges."""
from dataclasses import dataclass, replace

from .geometry import Box, Conditions, intersection, subtract


@dataclass(frozen=True)
class Participants:
    """Complete joint issuer domain in a named frame; incomplete domains use None.

    A known box includes every participant axis, including unit axes. Omitting
    an unresolved thread axis is not a valid way to produce a singleton box.
    """
    frame: str
    box: Box | None


@dataclass(frozen=True)
class AccessEvent:
    endpoint: str
    access_ref: str
    storage: str | None
    view: str | None
    mode: str
    box: Box | None
    participants: Participants
    conditions: Conditions = Conditions()
    private: bool = False
    envelope: Box | None = None  # May-touch bound; never used as a must-write box.
    logical_value: bool = False  # Definition instances, not reusable storage slots.
    may_read: bool = False  # Possible read, not asserted execution or traffic.

    def __post_init__(self):
        if self.mode not in ('read', 'write'):
            raise ValueError('regional events require explicit read or write effects')
        if self.may_read and self.mode != 'read':
            raise ValueError('may-read policy cannot describe a write')


@dataclass(frozen=True)
class FrontierItem:
    event: AccessEvent
    box: Box | None
    participants: Participants
    conditions: Conditions
    optional: bool = False  # May execute; never a mandatory overwrite witness.

    @classmethod
    def initial(cls, event):
        return cls(event, event.box, event.participants, event.conditions)


@dataclass(frozen=True)
class OrderingBasis:
    applicability: str  # common_participants | all_participants
    reason: str
    synchronization: str | None = None  # Pair-qualified explicit rendezvous endpoint.

    def __post_init__(self):
        if self.applicability not in ('common_participants', 'all_participants') or not self.reason:
            raise ValueError('ordering requires explicit applicability and provenance')


@dataclass(frozen=True)
class Overlap:
    certainty: str  # exact | possible
    box: Box | None
    conditions: Conditions


@dataclass(frozen=True)
class QualifiedConflict:
    source: FrontierItem
    target: FrontierItem
    kind: str
    overlap: Overlap
    ordering: OrderingBasis | None


def participant_intersection(left, right):
    if left.frame != right.frame or left.box is None or right.box is None:
        return 'unknown', None
    if len(left.box.bounds) != len(right.box.bounds):
        return 'unknown', None
    common = intersection(left.box, right.box)
    return ('overlap', common) if common is not None else ('disjoint', None)


def overlap(left, right):
    condition = left.conditions.intersect(right.conditions)
    if condition is None:
        return None
    if left.box is not None and left.box.empty or right.box is not None and right.box.empty:
        return None
    if (left.participants.box is not None and left.participants.box.empty or
            right.participants.box is not None and right.participants.box.empty):
        return None
    a, b = left.event, right.event
    if a.storage is not None and b.storage is not None and a.storage != b.storage:
        return None
    participation, _ = participant_intersection(left.participants, right.participants)
    if a.private and b.private and participation == 'disjoint':
        return None
    exact_frame = (a.storage is not None and a.storage == b.storage and a.view is not None and
                   a.view == b.view and a.private == b.private)
    if not exact_frame:
        return Overlap('possible', None, condition)
    left_bound, right_bound = left.box or a.envelope, right.box or b.envelope
    if left_bound is not None and right_bound is not None and len(left_bound.bounds) == len(right_bound.bounds):
        common = intersection(left_bound, right_bound)
        if common is None:
            return None
        if left.box is None or right.box is None:
            from .ranges import contains
            # An exact full region contains every access represented by the other
            # envelope. Do not claim its envelope is the exact intersection.
            covered = contains(left.box, right_bound) or contains(right.box, left_bound)
            return Overlap('contained' if covered and participation != 'unknown' else 'possible', None, condition)
    if left.box is None or right.box is None or len(left.box.bounds) != len(right.box.bounds):
        return Overlap('possible', None, condition)
    common = intersection(left.box, right.box)
    if common is None:
        return None
    return Overlap('possible' if a.private and participation == 'unknown' else 'exact', common, condition)


def applicable_order(source, target, relation, ordering):
    basis = ordering(source, target, relation)
    if basis is not None and basis.applicability == 'common_participants':
        status, _ = participant_intersection(source.participants, target.participants)
        if status != 'overlap':
            return None
    return basis


def covers_alias_pairs(source, target, basis):
    """Whether order covers all aliasing pairs needed for version elimination.

    Same-thread order covers private instances separately. For shared storage,
    equal multi-thread domains still contain cross-thread aliasing pairs. Keep
    those candidates unless a full handoff (or the same singleton) orders them.
    This does not discard the weaker order facts carried on a conflict.
    """
    if basis is None or source.event.private != target.event.private:
        return False
    if source.event.private or basis.applicability == 'all_participants':
        return True
    a, b = source.participants, target.participants
    return (bool(a.frame) and a.frame == b.frame and a.box is not None and
            a.box == b.box and bool(a.box.bounds) and
            all(hi - lo == 1 for lo, hi in a.box.bounds))


def conflict(source, target, kind, ordering):
    if kind != 'RAW' and (source.event.logical_value or target.event.logical_value):
        return None
    relation = overlap(source, target)
    if relation is None or source.event.endpoint == target.event.endpoint:
        return None
    return QualifiedConflict(source, target, kind, relation, applicable_order(source, target, relation, ordering))


def remainder(item, cover, ordering, *, cover_before=False):
    """Remove only exactly covered AND ordered address/participant/choice pieces."""
    if cover.optional:
        return (item,)
    relation = overlap(item, cover)
    if relation is not None and relation.certainty == 'contained' and item.box is None:
        from .ranges import contains
        source, target = (cover, item) if cover_before else (item, cover)
        basis = applicable_order(source, target, relation, ordering)
        if (contains(cover.box, item.event.envelope) and covers_alias_pairs(source, target, basis)
                and item.participants == cover.participants):
            return tuple(replace(item, conditions=c) for c in item.conditions.subtract(cover.conditions))
    if relation is None or relation.certainty != 'exact':
        return (item,)
    source, target = (cover, item) if cover_before else (item, cover)
    basis = applicable_order(source, target, relation, ordering)
    if not covers_alias_pairs(source, target, basis):
        return (item,)
    participants = basis.applicability == 'common_participants' or item.event.private
    if participants:
        status, common = participant_intersection(item.participants, cover.participants)
        if status != 'overlap':
            return (item,)
        left = Box(item.box.bounds + item.participants.box.bounds)
        removed = Box(relation.box.bounds + common.bounds)
    else:
        left, removed = item.box, relation.box
    kept = [replace(item, conditions=condition) for condition in item.conditions.subtract(cover.conditions)]
    rank = len(item.box.bounds)
    for piece in subtract(left, removed):
        kept.append(replace(item, box=Box(piece.bounds[:rank]), conditions=relation.conditions,
            participants=Participants(item.participants.frame, Box(piece.bounds[rank:])) if participants else item.participants))
    return tuple(kept)
