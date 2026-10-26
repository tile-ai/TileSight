"""Qualified loop carries from boundary state, without iteration expansion.

This is a version-selection helper, not a scheduler or an outer-loop footprint
summary. Conditional/partial/unordered alternatives remain explicit candidates.
"""
from dataclasses import dataclass, replace

from .geometry import Conditions
from .regional import FrontierItem, OrderingBasis, participant_intersection, covers_alias_pairs
from .relative import Affine, Modulo, IntervalMap, SymbolicRegion, DistanceFamily, relative_overlap


@dataclass(frozen=True)
class BoundaryPiece:
    key: str
    frontier: FrontierItem
    region: SymbolicRegion


@dataclass(frozen=True)
class LoopBoundary:
    entry_reads: tuple = ()
    first_writes: tuple = ()
    writers: tuple = ()
    readers: tuple = ()
    local_conflicts: tuple = ()

    def __post_init__(self):
        identities = []
        for name, mode in (('entry_reads', 'read'), ('first_writes', 'write'), ('writers', 'write'), ('readers', 'read')):
            for piece in getattr(self, name):
                identities.append(piece.key)
                if piece.frontier.event.mode != mode:
                    raise ValueError('loop boundary mode does not match its frontier role')
        if len(identities) != len(set(identities)):
            raise ValueError('loop boundary piece identities must be unique')


@dataclass(frozen=True)
class IterationOrderQuery:
    axis: str
    distances: DistanceFamily
    purpose: str  # carry | overwrite; never a claim of completion ordering.


@dataclass(frozen=True)
class LoopCarry:
    source: BoundaryPiece
    target: BoundaryPiece
    kind: str
    family: DistanceFamily
    geometry: str
    ordering: OrderingBasis | None
    selection: str = 'candidate'
    reasons: tuple = ()


@dataclass(frozen=True)
class IncomingRead:
    """Ordinal interval intersected with the actual loop domain, even if unknown."""
    piece: BoundaryPiece
    first: int
    stop: int | None
    reason: str


@dataclass(frozen=True)
class LoopClosure:
    boundary: LoopBoundary  # Repeated transfer retained; NOT merely the last body.
    axis: str
    trip_count: int | None
    carries: tuple
    incoming_reads: tuple


def invariant_boundary(summary):
    """Lift residual numeric rectangles, not the pre-subtraction event boxes."""
    def pieces(name):
        output = []
        for i, item in enumerate(getattr(summary, name)):
            event = item.event
            if item.box is None:
                region = SymbolicRegion(event.storage, event.view, (), ('frontier_geometry_unresolved',))
            else:
                region = SymbolicRegion(event.storage, event.view,
                    tuple(IntervalMap(Affine(constant=lo), hi-lo) for lo, hi in item.box.bounds),
                    frame_basis='regional_core_integer_coordinates')
            output.append(BoundaryPiece(f'{name}:{i}', item, region))
        return tuple(output)
    return LoopBoundary(*(pieces(name) for name in ('entry_reads', 'first_writes', 'writers', 'readers')),
                        summary.conflicts)


def _same_participants(left, right):
    a, b = left.frontier, right.frontier
    return (a.event.private == b.event.private and a.participants.frame == b.participants.frame and
            a.participants.box is not None and a.participants.box == b.participants.box)


def _order(source, target, axis, family, purpose, ordering):
    a, b = source.frontier, target.frontier
    result = ordering(a, b, IterationOrderQuery(axis, family, purpose))
    if result is not None and result.applicability == 'common_participants':
        status, _ = participant_intersection(a.participants, b.participants)
        if status != 'overlap':
            return None
    return result


def _unconstrained_order(source, target, query):
    return None


def _contains(container, contained, axis, distance, equal_symbols):
    """container(i) contains contained(i+distance), with a checked common frame."""
    if (container.reasons or contained.reasons or not container.frame_basis or not contained.frame_basis or
            container.storage is None or container.storage != contained.storage or
            container.view is None or container.view != contained.view or
            len(container.dimensions) != len(contained.dimensions)):
        return False
    for left, right in zip(container.dimensions, contained.dimensions):
        if (left.reasons or right.reasons or left.extent is None or right.extent is None or
                left.start is None or right.start is None):
            return False
        modular = isinstance(left.start, Modulo) and isinstance(right.start, Modulo)
        if modular:
            if left.start.modulus != right.start.modulus or left.extent != 1 or right.extent != 1:
                return False
            a, b = left.start.value, right.start.value
        elif isinstance(left.start, Affine) and isinstance(right.start, Affine):
            a, b = left.start, right.start
        else:
            return False
        left_terms, right_terms = dict(a.terms), dict(b.terms)
        slope, other = left_terms.pop(axis, 0), right_terms.pop(axis, 0)
        if slope != other or left_terms != right_terms or not set(left_terms) <= set(equal_symbols):
            return False
        offset = b.constant + slope * distance - a.constant
        if modular:
            if offset % left.start.modulus:
                return False
        elif not 0 <= offset <= left.extent - right.extent:
            return False
    return True


def _write(carry):
    return carry.target if carry.kind == 'WAR' else carry.source


def _selection(group, axis, equal_symbols, ordering):
    """A unique mandatory full cover must dominate every farther alternative."""
    first = min(c.family.first for c in group)
    nearest = [c for c in group if c.family.first == first]
    if len(nearest) != 1:
        return None, 'nearest_write_competition'
    winner = nearest[0]
    writer = _write(winner)
    if writer.frontier.optional:
        return None, 'conditional_write_recurrence'
    if winner.geometry != 'exact' or winner.ordering is None or not _same_participants(winner.source, winner.target):
        return None, 'carry_domain_or_order_unresolved'
    if not covers_alias_pairs(winner.source.frontier, winner.target.frontier, winner.ordering):
        return None, 'carry_alias_order_unresolved'
    if writer.frontier.conditions != Conditions():
        return None, 'conditional_write_recurrence'
    covering, covered, shift = ((winner.target.region, winner.source.region, -first)
                               if winner.kind == 'WAR' else (winner.source.region, winner.target.region, first))
    if not _contains(covering, covered, axis, shift, equal_symbols):
        return None, 'partial_cover_recurrence'
    for candidate in group:
        family = candidate.family
        start = family.first + family.step if candidate is winner else family.first
        if family.last is not None and start > family.last:
            continue
        farther = _write(candidate)
        if not _same_participants(farther, writer):
            return None, 'overwrite_participant_domain_unresolved'
        # Relate the farther repeated write to the mandatory nearer write.
        difference = DistanceFamily(start-first, None if family.last is None else family.last-first,
                                    family.step, family.trip_count)
        source, target = (writer, farther) if winner.kind == 'WAR' else (farther, writer)
        basis = _order(source, target, axis, difference, 'overwrite', ordering)
        if basis is None:
            return None, 'overwrite_order_unresolved'
        if not covers_alias_pairs(source.frontier, target.frontier, basis):
            return None, 'overwrite_alias_order_unresolved'
    return replace(winner, family=DistanceFamily(first, first, trip_count=winner.family.trip_count),
                   selection='nearest', reasons=()), ''


def close_loop(boundary, axis, *, trip_count=None, equal_symbols=(), ordering=_unconstrained_order):
    """No incoming producer is fabricated; unknown families remain conditional."""
    if trip_count is not None and (type(trip_count) is not int or trip_count < 0):
        raise ValueError('trip count must be nonnegative or unknown')
    if trip_count == 0:
        return LoopClosure(boundary, axis, trip_count, (), ())
    groups = {}
    for sources, targets, kind in ((boundary.writers, boundary.entry_reads, 'RAW'),
                                    (boundary.writers, boundary.first_writes, 'WAW'),
                                    (boundary.readers, boundary.first_writes, 'WAR')):
        for source in sources:
            for target in targets:
                a, b = source.frontier, target.frontier
                participation, _ = participant_intersection(a.participants, b.participants)
                if (a.participants.box is not None and a.participants.box.empty or
                        b.participants.box is not None and b.participants.box.empty or
                        a.event.private and b.event.private and participation == 'disjoint'):
                    continue
                relation = relative_overlap(source.region, target.region, axis,
                                            trip_count=trip_count, equal_symbols=equal_symbols)
                if relation.status == 'empty':
                    continue
                basis = _order(source, target, axis, relation.family, 'carry', ordering)
                candidate = LoopCarry(source, target, kind, relation.family, relation.status, basis,
                                      reasons=relation.reasons)
                key = (kind, source.key if kind == 'WAR' else target.key)
                groups.setdefault(key, []).append(candidate)
    carries, solved_reads = [], {}
    for group in groups.values():
        selected, reason = _selection(group, axis, equal_symbols, ordering)
        if selected is None:
            carries.extend(replace(c, reasons=tuple(dict.fromkeys((*c.reasons, reason)))) for c in group)
        else:
            carries.append(selected)
            if selected.kind == 'RAW':
                solved_reads[selected.target.key] = selected.family.first
    incoming = tuple(IncomingRead(piece, 0, solved_reads.get(piece.key, trip_count),
                                 'initial_iterations' if piece.key in solved_reads else 'incoming_version_unresolved')
                     for piece in boundary.entry_reads)
    return LoopClosure(boundary, axis, trip_count, tuple(carries), incoming)
