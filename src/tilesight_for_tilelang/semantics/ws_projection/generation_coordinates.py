"""Classify P2 barrier-generation axes before PipelinePlan projection.

This module consumes only published P2 coordinate facts.  It does not inspect
source IR, infer barriers, or use workload averages as dependency evidence.
"""
from dataclasses import dataclass
from fractions import Fraction

from .coordinates import (CoordinateMap, FiniteCoordinateMap,
                          OneTimeCoordinateMap, PhasedCoordinateMap)


@dataclass(frozen=True)
class GenerationCoordinateResolution:
    axis_ref: str
    classification: str
    mapping: object | None
    relation_refs: tuple
    affected_relation_count: int
    issue: str | None = None


@dataclass(frozen=True)
class GenerationCoordinateResult:
    maps: tuple
    resolutions: tuple

    @property
    def issues(self):
        return tuple((r.axis_ref, r.issue) for r in self.resolutions if r.issue)


def _contains(series, value):
    if not series.count:
        return False
    if series.count == 1 or series.step == 0:
        return value == series.first
    return series.first <= value <= series.last and (value - series.first) % series.step == 0


def _resolved_once(event_ref, axis, values, domains):
    domain = domains.get(event_ref)
    return (axis is None and values.count == 1 and values.first == 0
            and domain is not None and domain.loop_ref is None
            and domain.status == 'resolved' and bool(domain.coordinates)
            and all(s.count == 1 and s.first == 0 for s in domain.coordinates))


def _resolved_loop_singleton(event_ref, axis, values, domains, loop_maps):
    domain = domains.get(event_ref)
    return (axis in loop_maps and values.count == 1 and domain is not None
            and domain.loop_ref == axis and domain.status == 'resolved'
            and any(_contains(s, values.first) for s in domain.coordinates))


def _closed_generation(plan, flip_ref):
    generations = {g.plan_id: g for g in
        getattr(getattr(plan, 'barrier_result', None), 'generations', ())}
    generation = generations.get(flip_ref)
    if generation is None or generation.requirements:
        return None
    return generation.closed_generations


def _touching(axis, relations):
    result = []
    for index, relation in enumerate(relations):
        if relation.source_loop == axis:
            result.append((index, relation, relation.source_coordinates,
                           relation.target, relation.target_loop,
                           relation.target_coordinates, 'source'))
        if relation.target_loop == axis:
            result.append((index, relation, relation.target_coordinates,
                           relation.source, relation.source_loop,
                           relation.source_coordinates, 'target'))
    return tuple(result)


def _closed_coordinates(records, closed):
    def subset(values):
        if not values.count or not _contains(closed, values.first):
            return False
        if values.count == 1:
            return True
        return (_contains(closed, values.last)
                and (closed.step == 0 or values.step % closed.step == 0))
    return (bool(records) and closed is not None
            and all(subset(values) for _, _, values, _, _, _, _ in records))


def _one_time_mapping(plan, axis, records, closed, domains, loop_maps):
    """Recognize a closed single generation as a finite boundary seed.

    Contribution sites must be resolved one-time events.  A wait may be a
    resolved one-time site or a single occurrence in an already mapped loop;
    the latter is precisely the legal ``initialise -> generation 0 -> first
    loop wait`` shape that the previous all-peers-once rule rejected.
    """
    if closed is None or closed.count != 1 or not _closed_coordinates(records, closed):
        return None
    contributions = []
    mapped_wait = False
    for _, relation, _, peer, peer_axis, peer_values, side in records:
        if (side == 'target' and relation.reason in
                ('arrival_contribution', 'transaction_completion')):
            contributions.append((peer, peer_axis, peer_values))
            if not _resolved_once(peer, peer_axis, peer_values, domains):
                return None
        elif (side == 'source' and relation.reason == 'barrier_wait_completion'
              and _resolved_loop_singleton(peer, peer_axis, peer_values,
                                           domains, loop_maps)):
            mapped_wait = True
        elif not _resolved_once(peer, peer_axis, peer_values, domains):
            return None
    if not contributions:
        return None
    return ('entry_seed' if mapped_wait else 'one_time',
            OneTimeCoordinateMap(axis, closed.first))


def _finite_boundary_mapping(plan, axis, records, closed, domains):
    """Recognize a finite protocol with no recurring execution axis."""
    if closed is None or closed.count <= 1 or not _closed_coordinates(records, closed):
        return None
    if not all(_resolved_once(peer, peer_axis, peer_values, domains)
               for _, _, _, peer, peer_axis, peer_values, _ in records):
        return None
    normalization = getattr(plan, 'persistent_normalization', None)
    if normalization is None:
        classification = 'finite_boundary'
    elif _persistent_single_task_boundary(plan, records, normalization):
        classification = 'persistent_finite_boundary'
    else:
        return None
    return classification, FiniteCoordinateMap(
        axis, 'finite:' + plan.scope_id, unit='finite_generation')


def _integer(value):
    if type(value) is int:
        return value
    if type(getattr(value, 'value', None)) is int:
        return value.value
    return None


def _persistent_single_task_boundary(plan, records, normalization):
    """Prove that a task-local finite protocol has no task recurrence.

    Persistent normalization publishes exact task provenance.  When every
    task axis has extent one and every touching peer belongs to one of those
    exact task-operation instances, the protocol is finite within the sole
    task; no workload-average fact participates in this proof.
    """
    if normalization.status != 'prepared' or not normalization.task_axes:
        return False
    if any(len(row) < 5 or _integer(row[4]) != 1
           for row in normalization.task_axes):
        return False
    operation_coordinates = {row[0]: row[3] for row in normalization.operation_instances
                             if len(row) >= 4}
    event_endpoints = {event.event_id: event.endpoint_ref for event in plan.events}
    peers = tuple(peer for _, _, _, peer, _, _, _ in records)
    return bool(peers) and all(event_endpoints.get(peer) in operation_coordinates
                               for peer in peers)


def _recurrent_candidate(relation, unknown_axis, known_axis, maps):
    if unknown_axis == relation.target_loop:
        if relation.reason not in ('arrival_contribution', 'transaction_completion'):
            return None
        known_values, unknown_values = (relation.source_coordinates,
                                        relation.target_coordinates)
    else:
        if relation.reason != 'barrier_wait_completion':
            return None
        known_values, unknown_values = (relation.target_coordinates,
                                        relation.source_coordinates)
    known = maps.get(known_axis)
    if known is None or isinstance(known, (OneTimeCoordinateMap, FiniteCoordinateMap)):
        return None
    if (known_values.count != unknown_values.count or known_values.count < 2
            or known_values.step <= 0 or unknown_values.step <= 0):
        return None
    scale = known.scale * Fraction(known_values.step, unknown_values.step)
    offset = (known.scale * known_values.first + known.offset
              - scale * unknown_values.first)
    return PhasedCoordinateMap(unknown_axis, known.coordinate_system_id,
                               scale, offset, known.unit)


def _singleton_recurrent_candidates(records, unknown_axis, maps):
    """Recover affine axes from repeated singleton protocol observations.

    P2 may publish one relation row per observed generation instead of one
    multi-point Series.  Only rows from the same peer event and mapped peer
    axis form one observation stream.  Combining unrelated peers would turn
    dependency offsets into a false definition of the barrier axis.
    """
    groups = {}
    for index, relation, unknown_values, peer, known_axis, known_values, side in records:
        if side == 'target':
            allowed = relation.reason in ('arrival_contribution',
                                          'transaction_completion')
        else:
            allowed = relation.reason == 'barrier_wait_completion'
        known = maps.get(known_axis)
        if (not allowed or known is None
                or isinstance(known, (OneTimeCoordinateMap, FiniteCoordinateMap))
                or known_values.count != 1 or unknown_values.count != 1):
            continue
        key = (side, peer, known_axis, known.coordinate_system_id, known.unit)
        logical = known.scale * known_values.first + known.offset
        groups.setdefault(key, []).append((index, unknown_values.first, logical, known))

    result = []
    for observations in groups.values():
        # Repeated rows for the same point are protocol multiplicity, not
        # additional coordinate evidence.  Conflicting values at one
        # generation cannot define an affine map.
        points = {}
        conflict = False
        for _, generation, logical, _ in observations:
            if generation in points and points[generation] != logical:
                conflict = True
                break
            points[generation] = logical
        if conflict or len(points) < 2:
            continue
        ordered = sorted(points.items())
        (u0, y0), (u1, y1) = ordered[:2]
        scale = Fraction(y1 - y0, u1 - u0)
        if scale <= 0:
            continue
        offset = y0 - scale * u0
        if any(scale * generation + offset != logical
               for generation, logical in ordered):
            continue
        known = observations[0][3]
        mapping = PhasedCoordinateMap(
            unknown_axis, known.coordinate_system_id, scale, offset, known.unit)
        result.append((tuple(index for index, *_ in observations), mapping))
    return tuple(result)


def resolve_generation_coordinates(plan, loop_maps, domains):
    """Resolve every barrier-generation axis once, with an axis-level audit."""
    relations = tuple(plan.protocol_relations)
    maps = dict(loop_maps)
    axes = tuple('barrier:' + flip.event_id for flip in plan.flips)
    records = {axis: _touching(axis, relations) for axis in axes}
    resolutions = {}

    # Finite boundary facts do not require an affine recurring axis.
    for axis, flip in zip(axes, plan.flips):
        closed = _closed_generation(plan, flip.event_id)
        once = _one_time_mapping(plan, axis, records[axis], closed, domains, loop_maps)
        if once is not None:
            classification, mapping = once
            maps[axis] = mapping
            resolutions[axis] = GenerationCoordinateResolution(
                axis, classification, mapping,
                tuple('mapped:' + str(i) for i, *_ in records[axis]), len(records[axis]))
            continue
        finite = _finite_boundary_mapping(plan, axis, records[axis], closed, domains)
        if finite is not None:
            classification, mapping = finite
            maps[axis] = mapping
            resolutions[axis] = GenerationCoordinateResolution(
                axis, classification, mapping,
                tuple('mapped:' + str(i) for i, *_ in records[axis]), len(records[axis]))

    # Propagate affine maps in either direction.  Contribution coordinates
    # define the flip's canonical generation origin.  Wait relations encode a
    # dependency distance from that origin, so they are only reverse anchors
    # when no contribution-side recurring anchor exists.
    while True:
        progress = False
        for axis in axes:
            if axis in maps:
                continue
            contributions, waits = [], []
            for index, relation, *_ in records[axis]:
                peer_axis = (relation.target_loop if relation.source_loop == axis
                             else relation.source_loop)
                candidate = _recurrent_candidate(relation, axis, peer_axis, maps)
                if candidate is not None:
                    target = (contributions if relation.target_loop == axis else waits)
                    target.append(((index,), candidate))
            for indices, candidate in _singleton_recurrent_candidates(
                    records[axis], axis, maps):
                relation = relations[indices[0]]
                target = (contributions if relation.target_loop == axis else waits)
                target.append((indices, candidate))
            candidates = contributions or waits
            if not candidates:
                continue
            # Different contributing operations may reach the same generation
            # at different logical-round offsets.  Those offsets are relation
            # distances, not conflicting definitions of the generation axis.
            # Preserve the P2 protocol order as the canonical anchor, matching
            # the existing projection contract.
            candidates.sort(key=lambda item: item[0][0])
            mapping = candidates[0][1]
            maps[axis] = mapping
            resolutions[axis] = GenerationCoordinateResolution(
                axis, 'recurrent_affine', mapping,
                tuple('mapped:' + str(i) for indices, _ in candidates for i in indices),
                len(records[axis]))
            progress = True
        if not progress:
            break

    for axis in axes:
        if axis in resolutions:
            continue
        undersampled = False
        evidence = []
        for index, relation, *_ in records[axis]:
            peer_axis = (relation.target_loop if relation.source_loop == axis
                         else relation.source_loop)
            if peer_axis not in maps:
                continue
            if axis == relation.target_loop:
                known, unknown = relation.source_coordinates, relation.target_coordinates
                allowed = relation.reason in ('arrival_contribution', 'transaction_completion')
            else:
                known, unknown = relation.target_coordinates, relation.source_coordinates
                allowed = relation.reason == 'barrier_wait_completion'
            # A singleton's stored step has no semantic weight.  A zero step
            # still means one observation, not the absence of a recurrent
            # candidate.
            if allowed and known.count == unknown.count == 1:
                undersampled = True
                evidence.append('mapped:' + str(index))
        issue = ('periodic_model_minimum_observations_not_met' if undersampled
                 else 'recurrent_generation_anchor_unavailable')
        resolutions[axis] = GenerationCoordinateResolution(
            axis, 'undersampled_recurrent' if undersampled else 'unresolved', None,
            tuple(evidence), len(records[axis]), issue)

    return GenerationCoordinateResult(tuple(maps.values()),
        tuple(resolutions[axis] for axis in axes))
