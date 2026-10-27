"""Relative-round memory closure over single-round frontiers, without graph walks.

This is a pure geometry/state component. It does not close scalar definitions,
async queues or issuer order, and its remainders are not whole-loop boundaries.
"""
from dataclasses import dataclass, replace

from ..dependency_pass.relative import Affine, Modulo
from .access_regions.geometry import intersect_regions, subtract_region, relative_candidates
from .pipeline_state import EventEdges
from .conservative.contracts import MemoryRelation, PositiveDistance
from .conservative.policy import decide_dependency, validate_distance_policy
from .conservative.reporting import recurrence_assumption


@dataclass(frozen=True)
class RecurrenceFinding:
    kind: str
    anchor: str
    other: str
    reason: str
    family: object = None
    region: object = None


@dataclass(frozen=True)
class RecurrenceRemainder:
    kind: str
    endpoint: str
    region: object


@dataclass(frozen=True)
class MemoryRecurrence:
    relations: tuple
    findings: tuple
    remainders: tuple
    axis: str
    trip_count: int | None
    # Each edge applies only for source ordinals 0 <= i < trip_count - d.
    iteration_domain: str = '0 <= i and i + distance < trip_count'
    assumptions: tuple = ()

    @property
    def coverage_status(self):
        return 'limited' if self.findings or self.assumptions else 'complete'


def shift_region(region, axis, offset):
    """Substitute axis -> axis + offset without concretizing its coordinate."""
    def shifted(value):
        if isinstance(value, Affine):
            return replace(value, constant=value.constant + dict(value.terms).get(axis, 0) * offset)
        if isinstance(value, Modulo):
            return replace(value, value=shifted(value.value))
        return value
    return replace(region, dimensions=tuple(replace(d, start=shifted(d.start)) for d in region.dimensions))


class _StorageIndex:
    def __init__(self, records):
        self.records, self.by_storage = records, {}
        for record in records:
            self.by_storage.setdefault(record.use.region.storage, []).append(record)

    def related(self, region):
        if region.storage is None:
            return self.records
        return (*self.by_storage.get(region.storage, ()), *self.by_storage.get(None, ()))


def close_memory_recurrence(frontier, axis, *, trip_count=None, equal_symbols=(), piece_budget=4096, unknown_distance_policy='diagnose'):
    """Close RAW/WAW backwards to a writer and WAR forwards to a first write.

    The supplied frontier must have been built with the same equal-symbol facts.
    The explicit 'one' policy substitutes distance 1 for established positive
    candidates only. Substitutions are assumptions and never remove state.
    """
    if not isinstance(axis, str) or not axis:
        raise ValueError('a stable axis symbol identity is required')
    if trip_count is not None and (type(trip_count) is not int or trip_count < 0):
        raise ValueError('trip count must be a nonnegative integer or unknown')
    if type(piece_budget) is not int or piece_budget < 1:
        raise ValueError('piece budget must be positive')
    validate_distance_policy(unknown_distance_policy)
    edges, findings, remainders = EventEdges(), [], []
    assumptions = {}
    if trip_count is not None and trip_count < 2:
        return MemoryRecurrence((), (), (), axis, trip_count)
    equal = frozenset((*equal_symbols, axis))
    budget = piece_budget

    def unresolved(anchor, other, kind, reason, family, region, future):
        decision = decide_dependency(PositiveDistance(reason, unknown_distance_policy))
        if decision.disposition == 'unresolved':
            findings.append(RecurrenceFinding(kind, anchor.endpoint, other.endpoint, reason, family, region))
            return
        source, target = (anchor, other) if future else (other, anchor)
        key = (kind, source.endpoint, target.endpoint, source.use.access_ref, target.use.access_ref, reason)
        assumptions[key] = recurrence_assumption(decision, kind=kind,
            source=source.endpoint, target=target.endpoint,
            source_access=source.use.access_ref, target_access=target.use.access_ref)
        edges.add(source.endpoint, target.endpoint, kind=kind, distance=decision.distance,
            decision=decision, evidence='distance_one_assumption: ' + reason + ': ' +
            source.use.access_ref + ' -> ' + target.use.access_ref)

    def resolve(anchor, index, kind, future=False):
        nonlocal budget
        pending = [anchor.use.region]
        while pending:
            piece = pending.pop()
            candidates = []
            for other in index.related(piece):
                source, target = (piece, other.use.region) if future else (other.use.region, piece)
                overlap = relative_candidates(source, target, axis, trip_count=trip_count, equal_symbols=equal)
                if overlap.status == 'empty':
                    continue
                if overlap.status not in ('exact', 'bounded'):
                    unresolved(anchor, other, kind, ';'.join(overlap.reasons), overlap.family, piece, future)
                    continue
                candidates.append((overlap.family.first, other, overlap.family, overlap.status))
            candidates.sort(key=lambda item: item[0])
            remaining = (piece,)
            # Equal-distance alternatives all observe the same remaining pieces.
            distances = dict.fromkeys(c[0] for c in candidates)
            for distance in distances:
                before, covers = remaining, []
                if not before:
                    break
                for _, other, family, candidate_kind in (c for c in candidates if c[0] == distance):
                    shifted = shift_region(other.use.region, axis, distance if future else -distance)
                    for part in before:
                        overlap = intersect_regions(part, shifted, equal_symbols=equal)
                        if overlap.status == 'empty':
                            if candidate_kind == 'bounded' and family.last != family.first:
                                unresolved(anchor, other, kind, 'bounded_distance_family_unclosed', family, part, future)
                            continue
                        if overlap.status not in ('exact', 'contained'):
                            unresolved(anchor, other, kind,
                                'bounded_distance_family_unclosed' if candidate_kind == 'bounded' else overlap.reason, family, part, future)
                            continue
                        if budget == 0:
                            findings.append(RecurrenceFinding(kind, anchor.endpoint, other.endpoint,
                                'recurrence_piece_budget_exhausted', family, part))
                            remainders.extend(RecurrenceRemainder(kind, anchor.endpoint, p)
                                              for p in (*before, *pending))
                            return
                        budget -= 1
                        source, target = (anchor, other) if future else (other, anchor)
                        edges.add(source.endpoint, target.endpoint, kind=kind, distance=distance,
                            evidence=source.use.access_ref + ' -> ' + target.use.access_ref,
                            decision=decide_dependency(MemoryRelation(overlap.status == 'exact',
                                source.use.definite, target.use.definite, 'relative memory coverage and source certainty')))
                        if other.use.occurs and (overlap.status == 'exact' or overlap.left_covered):
                            covers.append(overlap.left if overlap.status == 'exact' else shifted)
                        elif family.last != family.first:
                            unresolved(anchor, other, kind,
                                'conditional_recurrence_family_unclosed' if not other.use.occurs else
                                'partial_symbolic_coverage_unclosed', family, part, future)
                for cover in covers:
                    remaining = tuple(p for old in remaining for p in subtract_region(old, cover, equal_symbols=equal))
                if covers and remaining != before:
                    # Requery the residual geometry: a broad region can meet the
                    # same access at another distance. Never enumerate all rounds.
                    pending.extend(remaining)
                    remaining = ()
                    break
            remainders.extend(RecurrenceRemainder(kind, anchor.endpoint, p) for p in remaining)

    writers, first_writes = _StorageIndex(frontier.outgoing_writes), _StorageIndex(frontier.first_writes)
    for anchor in frontier.incoming_reads:
        resolve(anchor, writers, 'RAW')
    for anchor in frontier.first_writes:
        resolve(anchor, writers, 'WAW')
    for anchor in frontier.outstanding_reads:
        resolve(anchor, first_writes, 'WAR', future=True)
    return MemoryRecurrence(edges.snapshot(), tuple(dict.fromkeys(findings)),
        tuple(dict.fromkeys(remainders)), axis, trip_count, assumptions=tuple(assumptions.values()))
