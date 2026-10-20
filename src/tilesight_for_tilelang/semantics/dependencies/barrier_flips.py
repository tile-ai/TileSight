"""Preserve finite-domain conjunctions using existing zero-work Program nodes."""
from dataclasses import replace

from ..contracts import (BarrierFlipMigration, RelationEndpoint, BarrierHandoffContext,
                         BarrierHandoffLeg, BarrierHandoff)
from .barrier_handoffs import contract_handoff
from .barrier_occurrences import arrival_conjunctions
from .sync_occurrences import _tir, _int, _project


def project_flip(p, family):
    """Incoming: complete source domain. Outgoing: actual wait domain only."""
    from ..protocols import next_work
    from .barrier_projection import _need, _expr
    _, t = _tir()
    cohort = family.cohort
    owner_bindings = {}
    for contribution in cohort.contributions:
        for source in contribution.families:
            arrival = p.source_event(source.effect)
            owners, _ = p.queue_before(arrival)
            for owner in owners:
                p.mapping(owner)
                owner_bindings[owner.last.op.op_id] = owner
    _need(owner_bindings, "barrier_flip_completion_owners_missing")
    first = next(iter(owner_bindings.values()))
    loop = p.mapping(first).target_loop
    scope, launch = first.last.chain, first.last.launch
    _need(all(b.last.chain == scope and b.last.launch == launch and
              p.mapping(b).target_loop == loop for b in owner_bindings.values()),
          "barrier_flip_owner_scope_mismatch")
    pipeline = p.index.pipeline[(launch, scope)]
    matches = []
    for slot in pipeline.buffer_slots:
        site = next(s for s in p.index.emitted.program.op_sites()
                    if s.launch == launch and s.op.op_id == slot.release.op_id)
        readers = {op.op_id for op in pipeline.ops if slot.buffer in op.reads}
        if not isinstance(site.op, p.index.sight.Sync) or readers != set(owner_bindings):
            continue
        incoming = tuple(d for d in pipeline.dependencies if d.target.op_id == site.op.op_id)
        _need(incoming and {d.source.op_id for d in incoming} == readers and
              all(d.source.kind == "done" and d.target.kind == "start" and d.distance == 0
                  and d.lag_s in (None, 0) for d in incoming),
              "barrier_flip_old_edges_not_lifetime")
        _need(not any(d.source.op_id == site.op.op_id for d in pipeline.dependencies) and
              not any(site.op.op_id in (d.source.op_id, d.target.op_id) for d in pipeline.carries)
              and not any(op_id == site.op.op_id
                          for order in pipeline.resource_orders for op_id, _ in order.sequence),
              "barrier_flip_has_unowned_reference")
        origin = next(s for s in p.index.emitted.sources
                      if s.launch == launch and s.operation == site.op.op_id)
        actor = next(a for a in pipeline.actors if a.name == site.op.actor)
        _need(all(s == slot for s in pipeline.buffer_slots
                  if site.op.op_id in (s.acquire.op_id, s.release.op_id)) and
              all(a.name == actor.name for a in pipeline.actors
                  if any(op_id == site.op.op_id for op_id, _ in a.sequence)),
              "barrier_flip_has_unowned_reference")
        _need(origin.origin == "derived_buffer_release" and len(actor.ops) == 1
              and actor.ops[0].op_id == site.op.op_id and actor.resource is None
              and not site.op.reads and not site.op.writes and site.op.timing is None
              and site.op.latency_extra_s in (None, 0) and slot.release.kind == "done",
              "barrier_flip_node_not_zero_work_owned")
        writers = [b for b in p.index.bindings.values()
                   if b.first.op.op_id == slot.acquire.op_id]
        _need(len(writers) == 1 and slot.acquire.kind == "start",
              "barrier_flip_writer_not_unique")
        writer = writers[0]
        for assignment in family.waits:
            _, target = next_work(p.index, p.source_event(assignment.family.effect))
            _need(target.first.launch == launch and target.first.chain == scope and
                  p.mapping(target).target_loop == loop and
                  (target.first.op.op_id == writer.first.op.op_id or
                   p.index.actor_issue_covers(target, writer, 0)),
                  "barrier_flip_wait_does_not_release_writer")
        matches.append((slot, site, incoming, actor))
    _need(len(matches) == 1, "barrier_flip_storage_not_unique")
    slot, site, old_edges, actor = matches[0]
    flip_start = RelationEndpoint(site.op.op_id, "start")
    flip_done = RelationEndpoint(site.op.op_id, "done")
    sources = []

    def legs(query, members, lo, hi):
        values, anchors = [], []
        for contribution, piece in members:
            arrival = p.source_event(piece[0].family.effect)
            sources.append(arrival.source)
            for binding, endpoint in p.incoming(family, contribution, piece[0], arrival):
                mapping = p.mapping(binding)
                _need(mapping.target_loop == loop and binding.last.launch == launch
                      and binding.last.chain == scope, "barrier_flip_leg_scope_mismatch")
                coordinate = _project(piece, mapping.iteration)
                values.append((binding, endpoint, coordinate, arrival.source))
                if endpoint == "done":
                    anchors.append(coordinate)
            p.coverage[arrival.event_id] = "arrival"
        _need(anchors and all(query.proves(a == anchors[0],
              t.And(query.q >= lo, query.q <= hi)) for a in anchors),
              "barrier_flip_completion_coordinates_disagree")
        return anchors[0], values

    # Start from every original arrival family. Repeated queries contribute
    # applicability union, never extra weights or byte obligations.
    for contribution in cohort.contributions:
        for source in contribution.families:
            query = p.frame(source)
            for guard, members in arrival_conjunctions(p.lookup, query, cohort, query.q, query.view.image):
                lo, hi = p.interval(query, query.q, guard, members)
                anchor, values = legs(query, members, lo, hi)
                context = BarrierHandoffContext(launch, scope, loop, (source.visit, lo, hi))
                inputs = []
                for binding, endpoint, coordinate, origin in values:
                    relation = p.record(RelationEndpoint(binding.last.op.op_id, endpoint), flip_start,
                        query, coordinate, anchor, lo, hi, loop, site, (origin,))
                    inputs.append(BarrierHandoffLeg(relation.source, relation.distance, context, (origin,)))
                p.handoffs.append(contract_handoff(BarrierHandoff(
                    cohort.identity, cohort.slot, cohort.epoch_axes, query.q, context, tuple(inputs),
                    (BarrierHandoffLeg(flip_start, 0, context),))))
    for assignment in family.waits:
        waiter = p.source_event(assignment.family.effect)
        _, target = next_work(p.index, waiter)
        mapping = p.mapping(target)
        query = p.frame(assignment.family)
        generation = _expr(query, assignment.generation, "barrier_flip_wait_generation")
        initial = query.proves(generation == query.q-1)
        lower, upper = query.view.bounds
        active_lower = max(lower, 1 if initial else 0)
        if active_lower > lower:
            context = BarrierHandoffContext(launch, scope, loop,
                                           (assignment.family.visit, lower, active_lower-1))
            p.handoffs.append(contract_handoff(BarrierHandoff(
                cohort.identity, cohort.slot, cohort.epoch_axes, _int(-1), context,
                outgoing=(BarrierHandoffLeg(RelationEndpoint(target.first.op.op_id, "start"), 0,
                                            context, (waiter.source,)),), initially_satisfied=True)))
        active = t.And(query.q >= active_lower, query.q <= upper)
        for guard, members in arrival_conjunctions(p.lookup, query, cohort, generation, active):
            lo, hi = p.interval(query, generation, guard, members)
            anchor, _ = legs(query, members, lo, hi)
            target_coordinate = _expr(query, mapping.iteration, "barrier_flip_target")
            relation = p.record(flip_done, RelationEndpoint(target.first.op.op_id, "start"),
                query, anchor, target_coordinate, lo, hi, loop, site, (waiter.source,))
            _need(relation.distance == slot.capacity, "barrier_flip_capacity_mismatch")
            context = BarrierHandoffContext(launch, scope, loop,
                                           (assignment.family.visit, lo, hi))
            p.handoffs.append(contract_handoff(BarrierHandoff(
                cohort.identity, cohort.slot, cohort.epoch_axes, generation, context,
                (BarrierHandoffLeg(flip_done, 0, context),),
                (BarrierHandoffLeg(relation.target, relation.distance, context,
                                   (waiter.source,)),))))
        p.coverage[waiter.event_id] = "initial_and_wait" if initial else "wait"
    key = launch, scope, site.op.op_id
    migration = BarrierFlipMigration(launch, scope, slot.buffer, site.op.op_id, actor.name,
                                    old_edges, tuple(dict.fromkeys(sources)))
    if key in p.flips:
        previous = p.flips[key]
        _need(previous.buffer == migration.buffer, "barrier_flip_multiple_storage_owners")
        migration = replace(migration, sources=tuple(dict.fromkeys(previous.sources+migration.sources)))
    p.flips[key] = migration
    p.slots.add((launch, scope, slot.buffer))
