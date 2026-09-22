"""Fold a proved finite source pipeline, using barrier-linked loop coordinates.

This module assigns no time and recognizes no application family. The finite
graph remains authoritative at startup and shutdown; a repeated interior is a
separate object, not a replacement for those actual instances.
"""

from tilesight_for_tilelang.contracts.source.periodic import (PipelineCoordinate, FoldedPipelineNode, FoldedPipelineEdge, SourcePeriodicPipeline)
from collections import Counter, defaultdict
from dataclasses import dataclass
from enum import Enum
from math import lcm

from tilesight_for_tilelang.contracts import content_digest


class PeriodicFoldingGapReason(Enum):
    NESTED_ASYNC_TIME_AXES = "nested_async_time_axes_not_aligned"
    NESTED_INSTANCE_TIME_COORDINATES = "nested_instance_time_coordinates_not_supported"
    UNALIGNED_INSTANCE_TIME_AXIS = "finite_instance_has_unaligned_time_axis"
    NO_UNIQUE_REPEATED_ASYNC_AXIS = "one_repeated_async_time_axis_per_actor_required"
    INSUFFICIENT_PERIODIC_WINDOWS = "insufficient_complete_periodic_windows"


class PeriodicFoldingCapabilityGap(ValueError):
    """A supported finite pipeline whose coordinates cannot yet be folded."""

    def __init__(self, reason: PeriodicFoldingGapReason):
        self.reason = reason
        super().__init__(reason.value)










def _proved_alignments(synchronization, events, required, streams):
    """Validate every actual iteration; grouping never creates a handoff."""
    contracts = {c.barrier_buffer_id: c for c in synchronization.contracts}
    valid = []
    for identity, groups in streams:
        # Identity includes CTA ownership; resolve it through source annotations.
        contract = next(
            (
                c
                for bid, c in contracts.items()
                if identity.endswith(":" + bid) or identity == bid
            ),
            None,
        )
        if contract is None:
            continue
        # Allocation extent is not the period of a synchronization stream: a
        # compiler may pack data-ready and reuse-ready rings into one array.
        # Only generations linking asynchronous completion to a waiter belong
        # to this candidate stream. Infer an ordinal over its actual slots,
        # then retain the exhaustive per-actor offset/coverage proof below.
        active_slots = sorted({group.slot for group in groups})
        if any(slot < 0 or slot >= len(contract.expected_arrivals_by_slot)
               for slot in active_slots):
            continue
        slot_ordinals = {slot: ordinal for ordinal, slot in enumerate(active_slots)}
        slots = len(active_slots)
        observations = defaultdict(list)
        for group in groups:
            q = slot_ordinals[group.slot] + slots * group.generation_number
            for eid in (*group.async_completion_event_ids, *group.waiting_event_ids):
                event = events[eid]
                if len(event.iteration_coordinates) != 1:
                    continue
                axis, value = event.iteration_coordinates[0]
                key = (event.actor_id, axis)
                if key in required:
                    observations[key].append((q - value, group.generation_id, value))
        if set(observations) != required:
            continue
        mappings = []
        for (actor, axis), rows in sorted(observations.items()):
            # Each actor's entire repeated axis must be linked, not two samples.
            actual_values = {
                dict(a.iteration_coordinates)[axis]
                for a in synchronization.actions
                if a.actor_id == actor and axis in dict(a.iteration_coordinates)
            }
            if len({r[0] for r in rows}) != 1 or {r[2] for r in rows} != actual_values:
                break
            mappings.append(
                PipelineCoordinate(
                    actor,
                    axis,
                    rows[0][0],
                    identity,
                    tuple(sorted({r[1] for r in rows})),
                )
            )
        else:
            valid.append((identity, tuple(mappings)))
    return valid


def _source_channels(synchronization, events):
    """Candidate channels in a packed array, keyed by real endpoint origins.

    Slot and generation numbers remain untouched. Different source identities
    cannot donate missing generations to each other just by sharing an array.
    """
    def origins(ids):
        return tuple(sorted({
            (events[e].source_fact_id, events[e].actor_id,
             tuple(a for a, _ in events[e].iteration_coordinates))
            for e in ids
        }))

    channels = defaultdict(list)
    for g in synchronization.generations:
        key = (g.barrier_identity, origins(g.arrival_event_ids),
               origins(g.async_completion_event_ids), origins(g.waiting_event_ids))
        channels[key].append(g)
    return channels


def _coordinate_alignment(synchronization):
    events = {e.event_id: e for e in synchronization.events}
    candidates = defaultdict(set)
    for action in synchronization.actions:
        # A consumer can wait for asynchronous data and then perform ordinary
        # synchronous work. Its loop is still part of the same pipeline.
        if action.kind not in {"tma_submit", "wgmma_submit_group", "mbarrier_wait"}:
            continue
        if len(action.iteration_coordinates) > 1:
            raise PeriodicFoldingCapabilityGap(PeriodicFoldingGapReason.NESTED_ASYNC_TIME_AXES)
        if action.iteration_coordinates:
            candidates[action.actor_id].add(action.iteration_coordinates[0][0])
    if not candidates or any(len(axes) != 1 for axes in candidates.values()):
        raise PeriodicFoldingCapabilityGap(PeriodicFoldingGapReason.NO_UNIQUE_REPEATED_ASYNC_AXIS)
    required = {(actor, next(iter(axes))) for actor, axes in candidates.items()}
    generations = defaultdict(list)
    for g in synchronization.generations:
        if g.async_completion_event_ids and g.waiting_event_ids:
            generations[g.barrier_identity].append(g)
    valid = _proved_alignments(synchronization, events, required, sorted(generations.items()))
    if valid:
        return (*valid[0], None)

    channels = _source_channels(synchronization, events)
    valid = _proved_alignments(synchronization, events, required, (
        (key[0], groups) for key, groups in sorted(channels.items())
        if all(g.async_completion_event_ids and g.waiting_event_ids for g in groups)
    ))
    if not valid:
        raise ValueError("no_barrier_links_all_repeated_actor_axes")
    # Include both data-ready and reuse-ready channels in the candidate period.
    # The exhaustive finite interior node/edge test below remains decisive.
    period = lcm(*(len({g.slot for g in groups}) for groups in channels.values()
                   if any(g.generation_number > 0 for g in groups)))
    # Alternatives may align another data stream (e.g. a one-step lag). Identity
    # is merely a deterministic choice among independently proved coordinates.
    return (*valid[0], period)


def _align_coordinates(synchronization):
    """Compatibility view of the proved coordinates, without period selection."""
    identity, coordinates, _ = _coordinate_alignment(synchronization)
    return identity, coordinates


def fold_source_pipeline(synchronization, projection, data_proof):
    """Verify the entire bounded interior before emitting a periodic template."""
    if data_proof.status != "complete" or data_proof.unresolved:
        raise ValueError("periodic folding requires complete access-version proof")
    if data_proof.projection_digest != content_digest(
        projection
    ) or projection.synchronization_digest != content_digest(synchronization):
        raise ValueError("pipeline proof input identity mismatch")
    anchor, coordinates, channel_period = _coordinate_alignment(synchronization)
    by_axis = {c.axis_id: c for c in coordinates}
    if len(by_axis) != len(coordinates):
        raise ValueError("shared_axis_identity_across_actor_domains")
    generation_by_event = {
        g.release_event_id: g for g in synchronization.generations if g.release_event_id
    }
    repeated_barriers = {
        g.barrier_identity
        for g in synchronization.generations
        if g.generation_number > 0
    }
    period = lcm(
        *(
            len(c.expected_arrivals_by_slot)
            for c in synchronization.contracts
            if any(
                identity.endswith(":" + c.barrier_buffer_id)
                or identity == c.barrier_buffer_id
                for identity in repeated_barriers
            )
        )
    )
    if channel_period is not None:
        period = channel_period
    normalized = {}
    windows = defaultdict(list)
    axis_values = defaultdict(set)
    keys = {}
    for node in projection.instances:
        if not node.iteration_coordinates:
            continue
        if len(node.iteration_coordinates) != 1:
            raise PeriodicFoldingCapabilityGap(PeriodicFoldingGapReason.NESTED_INSTANCE_TIME_COORDINATES)
        axis, value = node.iteration_coordinates[0]
        coordinate = by_axis.get(axis)
        if coordinate is None:
            raise PeriodicFoldingCapabilityGap(PeriodicFoldingGapReason.UNALIGNED_INSTANCE_TIME_AXIS)
        q = value + coordinate.offset
        if node.actor_id != "cta.join":
            if node.actor_id != coordinate.actor_id:
                raise ValueError("instance_axis_actor_mismatch")
            axis_values[axis].add(q)
        group = generation_by_event.get(node.id)
        key = (
            ("join", group.barrier_identity, group.slot, q % period)
            if group
            else (node.source_phase_id, node.actor_id, node.kind, q % period)
        )
        normalized[node.id] = (key, q // period)
        keys[key] = node
        windows[q // period].append(key)
    if set(axis_values) != set(by_axis):
        raise ValueError("missing_aligned_axis_instances")
    # Full node windows shared by all actor loops; then remove only the finite
    # predecessor/successor fringe implied by the observed edge distances.
    first = max((min(values) + period - 1) // period for values in axis_values.values())
    last = min((max(values) + 1) // period - 1 for values in axis_values.values())
    edge_windows = defaultdict(list)
    edge_records = defaultdict(list)
    distances = []
    for edge in projection.edges:
        a, b = normalized.get(edge.source_id), normalized.get(edge.target_id)
        if a is None or b is None:
            continue
        distance = b[1] - a[1]
        key = (a[0], edge.source_endpoint, b[0], distance, edge.reason)
        edge_windows[b[1]].append(key)
        edge_records[(b[1], key)].append(edge)
        distances.append(distance)
    first += max(0, max(distances, default=0))
    last -= max(0, -min(distances, default=0))
    verified = tuple(range(first, last + 1))
    if len(verified) < 2:
        raise PeriodicFoldingCapabilityGap(PeriodicFoldingGapReason.INSUFFICIENT_PERIODIC_WINDOWS)
    reference = verified[0]
    nodes_pattern = Counter(windows[reference])
    edges_pattern = Counter(edge_windows[reference])
    if any(count != 1 for count in nodes_pattern.values()):
        raise ValueError("duplicate_normalized_instance_identity")
    if any(
        Counter(windows[w]) != nodes_pattern
        or Counter(edge_windows[w]) != edges_pattern
        for w in verified
    ):
        raise ValueError("finite_interior_is_not_translation_invariant")
    node_ids = {key: f"periodic:{i:04d}" for i, key in enumerate(sorted(nodes_pattern))}
    reference_instances = {
        key: node
        for node in projection.instances
        if (entry := normalized.get(node.id)) is not None
        and (key := entry[0]) in node_ids
        and entry[1] == reference
    }
    nodes = tuple(
        FoldedPipelineNode(
            node_ids[key],
            n.source_phase_id,
            n.actor_id,
            n.kind,
            key[-1],
            n.workload_owner,
            n.id,
        )
        for key, n in sorted(reference_instances.items())
    )
    edges = []
    for key, count in sorted(edges_pattern.items()):
        a, endpoint, b, distance, reason = key
        if a not in node_ids or b not in node_ids:
            raise ValueError("periodic_edge_endpoint_missing_from_template")
        evidence = tuple(
            sorted(
                {eid for e in edge_records[(reference, key)] for eid in e.evidence_ids}
            )
        )
        # Equal constraints need only one backend edge; preserve all evidence.
        edges.append(
            FoldedPipelineEdge(
                node_ids[a], endpoint, node_ids[b], distance, reason, evidence
            )
        )
    mapping = tuple(
        (node.id, node_ids[key], window)
        for node in projection.instances
        if (entry := normalized.get(node.id)) is not None
        and (key := entry[0]) in node_ids
        and (window := entry[1]) is not None
    )
    mapped_ids = {row[0] for row in mapping}
    return SourcePeriodicPipeline(
        coordinates,
        anchor,
        period,
        verified,
        nodes,
        tuple(edges),
        mapping,
        tuple(n.id for n in projection.instances if n.id not in mapped_ids),
        content_digest(projection),
    )
