"""Addressed handoffs for uniform single-loop WS actors.

Generation/transaction facts come from the recursive ledger. No kernel names,
new source walk, barrier counter simulation, or backend scheduling is used.
"""
from dataclasses import replace

from ...errors import Refusal
from ..contracts import (BarrierArrivalWitness, BarrierProjection, BarrierHandoff,
                         BarrierHandoffContext, BarrierHandoffLeg, RelationEndpoint,
                         CopyTransaction, EffectCoverage, TypedRelation, BarrierFlipMigration)
from .barrier_input import interpret_barriers, memory_handoff_families
from .barrier_handoffs import contract_handoff
from .barrier_occurrences import arrival_conjunctions, progression_union_covers
from .queue_coordinates import occurrence_mapping
from .queue_projection import _plan as queue_plan
from .sync_occurrences import _Index, _Unknown, _tir, _int, _or, _project
from .ordinal_arithmetic import safe_rank, affine_coefficients


def _need(condition, reason):
    if not condition:
        raise _Unknown(reason)


def _expr(frame, value, label):
    try:
        return frame.expr(value)
    except _Unknown as error:
        raise _Unknown("%s: %s (%s)" % (label, error, value)) from error


def _predicate(frame, value):
    """Project generated boolean cases, checking each integer operand."""
    _, t = _tir()
    if isinstance(value, (t.And, t.Or)):
        return type(value)(_predicate(frame, value.a), _predicate(frame, value.b))
    if isinstance(value, t.Not):
        return t.Not(_predicate(frame, value.a))
    if isinstance(value, (t.EQ, t.NE, t.LT, t.LE, t.GT, t.GE)):
        return type(value)(_expr(frame, value.a, "barrier_case_operand"),
                           _expr(frame, value.b, "barrier_case_operand"))
    return _expr(frame, value, "barrier_case_predicate")


def _queue_before(index, event, cache):
    """Reuse actual completion cuts in the arrival's source actor/epoch."""
    from ..protocols import _stream
    stream = _stream(index, event)
    key = tuple(e.event_id for e in stream)
    if key not in cache:
        mapping, reason = queue_plan(index, stream)
        _need(mapping is not None, reason or "barrier_queue_observer_missing")
        cache[key] = mapping
    mapping = cache[key]
    waits = [e for e in stream[:stream.index(event)] if e.event_id in mapping]
    _need(bool(waits), "barrier_free_arrival_without_queue_observer")
    wait = waits[-1]
    owners = tuple(mapping[wait.event_id])
    _need(bool(owners), "barrier_free_arrival_empty_completion_cut")
    return owners, (wait.event_id,)


def _arrival_witness(index, event, owners, waits):
    from ..protocols import temporal_loop, domain
    occurrences = tuple(occurrence_mapping(index, b) for b in owners)
    _need(all(m is not None for m in occurrences), "barrier_arrival_product_mapping_missing")
    return BarrierArrivalWitness(
        event.event_id, temporal_loop(event),
        tuple((b.event_id, b.product_index) for b in owners), waits,
        occurrences, event.source, domain(event))


def _selected(index):
    """Explicit WS publications with at most one temporal loop per role."""
    queue = index.neutral.queue_interpretation
    if queue is None or not index.neutral.warp_specialized:
        return False
    inventory = queue.requirements.completions.streams.inventory
    if not any(d.identity.kind == "mbarrier" for d in inventory.declarations):
        return False
    from ..protocols import temporal_loop, domain, WAIT, ARRIVE
    events = [e for e in index.events.values() if e.effects]
    memory = [e for e in events if any(f.call in WAIT | ARRIVE for f in e.effects)]
    actors = {domain(e) for e in memory}
    if len(actors) < 2:
        return False
    # Every participating role has an explicit publication frontier.
    # Compiler-generated implicit emit_arrive has a different source boundary
    # and remains on its existing consumer until that boundary is migrated.
    if {domain(e) for e in events if any(e.effects[i].call in ARRIVE
                                       for i in e.root_effect_indices)} != actors:
        return False
    loops = {actor: {temporal_loop(e).source for e in memory
                    if domain(e) == actor and temporal_loop(e) is not None}
             for actor in actors}
    return bool(memory) and all(len(v) <= 1 for v in loops.values()) and any(loops.values())


class _Projector:
    def __init__(self, index, ledger):
        self.index, self.ledger = index, ledger
        self.lookup = _Index(ledger.memory.candidates, kinds=("mbarrier",))
        self.sources = {}
        for event in index.events.values():
            self.sources.setdefault(event.source, []).append(event)
        self.owners = {owner: index.bindings.get((event, product))
                       for owner, event, product in ledger.queue.bindings}
        self.arrivals, self.coverage, self.relations = {}, {}, {}
        self.slots = set()
        self.queue_maps = {}
        self.handoffs = []
        self.flips, self.relation_loops = {}, {}
        self.structural_coverage = {}

    def source_event(self, effect):
        values = self.sources.get(effect.source, ())
        _need(len(values) == 1, "barrier_original_event_not_unique")
        return values[0]

    def event(self, effect):
        from ..protocols import temporal_loop
        event = self.source_event(effect)
        loop = temporal_loop(event)
        _need(loop is not None and type(loop.start) is int and type(loop.extent) is int,
              "barrier_uniform_loop_not_resolved")
        return event

    def mapping(self, binding):
        _need(binding is not None and len(binding.sites) == 1, "barrier_product_not_unique")
        mapping = occurrence_mapping(self.index, binding)
        _need(mapping is not None, "barrier_occurrence_mapping_pending")
        return mapping

    def interval(self, query, generation, guard, members):
        """Intersect existing ordinal alternatives; never narrow source demand."""
        _, t = _tir()
        initial = query.proves(generation == query.q - 1)
        _need(initial or query.proves(generation == query.q), "barrier_generation_offset_pending")
        lo, hi = query.view.bounds
        for _, piece in members:
            a, b = piece[0].view.bounds
            lo, hi = max(lo, a+int(initial)), min(hi, b+int(initial))
        predicate = t.And(query.q >= _int(lo), query.q <= _int(hi))
        _need(lo <= hi and query.proves(guard, predicate) and query.proves(predicate, guard),
              "barrier_arrival_piece_interval_pending")
        return lo, hi

    def coordinates(self, query, source, target, lo, hi):
        """Constant relative distance and exact finite target progression."""
        tvm, t = _tir()
        source = _int(source) if type(source) is int else source
        target = _int(target) if type(target) is int else target
        _need(safe_rank(source, query.context) and safe_rank(target, query.context),
              "barrier_coordinate_width_pending")
        if lo == hi:
            source = query.context.analyzer.simplify(t.stmt_functor.substitute(source, {query.q: _int(lo)}))
            target = query.context.analyzer.simplify(t.stmt_functor.substitute(target, {query.q: _int(lo)}))
        a, b = (affine_coefficients(x, (query.q,)) for x in (source, target))
        _need(a is not None and b is not None and a[1] == b[1] and b[1][0] >= 0,
              "barrier_iteration_distance_not_constant")
        step = b[1][0]
        return b[0]-a[0], (step or 1, b[0]+step*lo, b[0]+step*hi,
                           hi-lo+1 if step else 1)

    def record(self, source, target, query, source_iteration, target_iteration,
               lo, hi, loop, site, sources=()):
        distance, points = self.coordinates(query, source_iteration, target_iteration, lo, hi)
        relation = TypedRelation(source, target, site.chain, distance,
                                 rule="barrier_generation_handoff", sources=sources, launch=site.launch)
        key = (source, target, site.chain, site.launch, distance)
        previous = self.relations.setdefault(key, [relation, []])
        previous[0] = replace(previous[0], sources=tuple(dict.fromkeys(previous[0].sources+sources)))
        previous[1].append(points)
        self.relation_loops[key] = loop
        return relation

    def frame(self, family):
        summary = next(s for s in self.lookup.streams.summaries
                       if any(f is family for f in s.families))
        frame = self.lookup.frame(summary, family)
        # Counting interval lengths below is valid only for a dense ordinal
        # image, not for an arbitrary sparse predicate over those bounds.
        _need(frame.context.analyzer.can_prove(frame.view.image),
              "barrier_sparse_ordinal_image_pending")
        return frame

    def collect_arrival_witnesses(self):
        """Queue completion is independent of memory-generation closure."""
        from ..protocols import ARRIVE
        for event in self.index.events.values():
            if not any(event.effects[i].call in ARRIVE for i in event.root_effect_indices):
                continue
            try:
                owners, waits = self.queue_before(event)
                witness = _arrival_witness(self.index, event, owners, waits)
            except (_Unknown, Refusal):
                continue
            self.arrivals[event.event_id] = witness

    def queue_before(self, event):
        return _queue_before(self.index, event, self.queue_maps)

    def structural_publication(self, family):
        """Candidate coverage for one-shot publication completed by prologue.

        Pure with respect to the emitted Program and protocol coverage. The
        caller commits these records only with the whole memory projection.
        Arrival count, byte amounts and generation assignment stay upstream.
        """
        from ..protocols import WAIT, ARRIVE, next_work, previous_work, temporal_loop, domain
        _, t = _tir()
        cohort = family.cohort
        expected_waits = tuple(a for a in self.ledger.memory.assignments if a.cohort is cohort)
        _need(bool(expected_waits) and len(expected_waits) == len(family.waits) and
              all(a is b for a, b in zip(expected_waits, family.waits)),
              "barrier_publication_wait_inventory_mismatch")
        expected_cases = tuple((a, c) for a in self.ledger.transactions.associations
                               for c in a.cases if c.cohort is cohort)
        _need(len(expected_cases) == len(family.transaction_cases) and
              all(a is x and c is y for (a, c), (x, y) in
                  zip(expected_cases, family.transaction_cases)),
              "barrier_publication_transaction_inventory_mismatch")
        records = []
        facts = self.ledger.transactions.generations.facts
        for record in facts.copies + facts.expectations:
            effect = record.effect
            if effect.identity is not cohort.identity:
                continue
            analyzer = effect.domain.expression_context.analyzer
            if analyzer.can_prove(t.NE(effect.slot, cohort.slot)):
                continue
            _need(analyzer.can_prove(t.EQ(effect.slot, cohort.slot)),
                  "barrier_publication_address_not_fixed")
            _need(isinstance(record, CopyTransaction),
                  "barrier_publication_extra_expectation")
            records.append(record)
        associations = tuple({id(a): a for a, _ in expected_cases}.values())
        _need(records and {id(a.transaction) for a in associations} == {id(r) for r in records},
              "barrier_publication_copy_inventory_mismatch")
        writers = []
        for association in associations:
            record = association.transaction
            _need(not association.gaps and not record.gaps and not record.amount.gaps and
                  record.amount.aggregate_bytes is not None and
                  record.expectation is not None and record.completion is not None,
                  "barrier_publication_transaction_unresolved")
            _need(temporal_loop(self.source_event(record.effect)) is None,
                  "barrier_publication_copy_is_repeated")
            owner = self.owners.get(record.owner.owner_id) if record.owner is not None else None
            _need(owner is not None and len(owner.sites) == 1 and owner.first.chain and
                  owner.first.chain[-1][1] == "prologue",
                  "barrier_publication_owner_not_prologue")
            writers.append(owner)
        evidence, events = [], {}
        for assignment in family.waits:
            waiter = self.source_event(assignment.family.effect)
            _need(temporal_loop(waiter) is None, "barrier_publication_wait_is_repeated")
            _, target = next_work(self.index, waiter)
            target_map = occurrence_mapping(self.index, target)
            _need(target_map is not None and target_map.kind == "fixed_boundary",
                  "barrier_publication_successor_not_fixed")
            query = self.frame(assignment.family)
            generation = _expr(query, assignment.generation, "barrier_publication_generation")
            _need(query.proves(generation == 0), "barrier_publication_generation_not_zero")
            joined = arrival_conjunctions(self.lookup, query, cohort, generation,
                                          t.const(True, "bool"))
            _need(bool(joined), "barrier_publication_arrival_missing")
            for _, members in joined:
                for _, piece in members:
                    source = piece[0]
                    arrival = self.source_event(source.family.effect)
                    _need(temporal_loop(arrival) is None, "barrier_publication_arrival_is_repeated")
                    # _stream omits other temporal epochs. Check placement in
                    # the original role order before asking it for a frontier.
                    ordered = list(self.index.events.values())
                    lo, hi = domain(arrival)
                    earlier = ordered[:ordered.index(arrival)]
                    _need(not any(temporal_loop(e) is not None and
                                  max(lo, domain(e)[0]) < min(hi, domain(e)[1]) for e in earlier),
                          "barrier_publication_arrival_after_loop")
                    _, frontier = previous_work(self.index, arrival)
                    _need(frontier.first.chain and frontier.first.chain[-1][1] == "prologue" and
                          self.index.completion_covers(frontier, target, 0),
                          "barrier_publication_arrival_frontier_not_structural")
                    evidence.append("publication:%s:%s.start->%s.start@%d" % (
                        arrival.source.node_id, frontier.last.op.op_id,
                        target.first.op.op_id, target_map.offset))
                    for association in associations:
                        cases = [c for a, c in expected_cases if a is association]
                        _need(source.proves(_or(t.And(_predicate(source, c.condition),
                            _expr(source, c.generation, "barrier_publication_copy_generation") == 0)
                            for c in cases)), "barrier_publication_copy_generation_incomplete")
                    events[arrival.event_id] = arrival
            for writer in writers:
                _need(self.index.completion_covers(writer, target, 0),
                      "barrier_publication_completion_not_structural")
                evidence.append("%s.done->%s.start@%d:%s" % (
                    writer.last.op.op_id, target.first.op.op_id,
                    target_map.offset, target_map.provenance))
            events[waiter.event_id] = waiter
        return tuple(EffectCoverage(
            event.event_id, ordinal, "represented_by_official_inference",
            "recursive_barrier_prologue_publication",
            evidence=tuple(evidence), source_node=event.source.node_id,
            call=event.effects[ordinal].call)
            for event in events.values() for ordinal in event.root_effect_indices
            if event.effects[ordinal].call in WAIT | ARRIVE)

    def incoming(self, family, contribution, aframe, arrival):
        from ..protocols import previous_work
        _, frontier = previous_work(self.index, arrival)
        legs = [(frontier, "start")]
        associated = []
        for association in self.ledger.transactions.associations:
            cases = [c for c in association.cases if c.cohort is family.cohort]
            if not cases:
                continue
            record = association.transaction
            if record.effect.domain is not aframe.family.domain:
                # Domains are distinct statement objects. Physical participant
                # identity, not object equality of statement domains, qualifies.
                if not any(c.participants is contribution.participants
                           for c in family.cohort.contributions
                           if any(r.family is not None and
                                  r.family.participants is c.participants
                                  for r in association.references)):
                    continue
            _need(isinstance(record, CopyTransaction), "barrier_extra_expected_bytes_unresolved")
            _need(not association.gaps and not record.gaps and
                  record.amount.aggregate_bytes is not None and not record.amount.gaps and
                  record.expectation is not None and record.completion is not None,
                  "barrier_transaction_completion_unresolved")
            _, t = _tir()
            predicates = [t.And(_predicate(aframe, c.condition),
                                _expr(aframe, c.generation, "barrier_transaction_generation") == aframe.q)
                          for c in cases]
            _need(aframe.proves(_or(predicates)), "barrier_transaction_generation_coverage_pending")
            owner = self.owners.get(record.owner.owner_id) if record.owner is not None else None
            _need(owner is not None, "barrier_transaction_owner_missing")
            associated.append(owner)
            legs.append((owner, "done"))
        if not associated:
            owners, waits = self.queue_before(arrival)
            legs.extend((owner, "done") for owner in owners)
            self.arrivals[arrival.event_id] = _arrival_witness(self.index, arrival, owners, waits)
        else:
            for owner in associated:
                site = owner.first
                self.slots.update((site.launch, site.chain, name) for name in site.op.writes)
        return legs

    def run(self):
        from ..protocols import next_work, temporal_loop
        _, t = _tir()
        _need(not self.ledger.queue.gaps and not self.ledger.transactions.gaps,
              "barrier_source_ledger_unresolved")
        families = memory_handoff_families(self.ledger)
        _need(families and not self.ledger.memory.unassociated, "barrier_wait_generation_unresolved")
        for family in families:
            cohort = family.cohort
            if family.transaction_cases and all(temporal_loop(self.source_event(a.transaction.effect)) is None
                                                for a, _ in family.transaction_cases):
                for record in self.structural_publication(family):
                    self.structural_coverage[record.event_id, record.effect_index] = record
                continue
            if not family.transaction_cases and len(cohort.contributions) > 1:
                from .barrier_flips import project_flip
                project_flip(self, family)
                continue
            for assignment in family.waits:
                waiter = self.source_event(assignment.family.effect)
                _, target = next_work(self.index, waiter)
                target_map = self.mapping(target)
                wframe = self.frame(assignment.family)
                generation = _expr(wframe, assignment.generation, "barrier_wait_generation")
                # Exact single residue visit; no iteration enumeration.
                visit = assignment.family.visit
                _need(visit is None or not visit.empty, "barrier_wait_slot_visit_missing")
                lower, upper = wframe.view.bounds
                initial = wframe.proves(generation == wframe.q - 1)
                direct = wframe.proves(generation == wframe.q)
                _need(initial or direct, "barrier_generation_offset_pending")
                active_lower = max(lower, 1 if initial else 0)
                guard = t.And(wframe.q >= _int(active_lower), wframe.q <= _int(upper))
                context = BarrierHandoffContext(target.first.launch, target.first.chain,
                                                target_map.target_loop, (visit, active_lower, upper))
                target_iteration = _expr(wframe, target_map.iteration, "barrier_target_iteration")
                _need(safe_rank(target_iteration, wframe.context),
                      "barrier_target_coordinate_width_pending")
                if active_lower > lower:
                    initial_context = replace(context, applicability=(visit, lower, active_lower-1))
                    initial_handoff = BarrierHandoff(cohort.identity, cohort.slot, cohort.epoch_axes,
                        _int(-1), initial_context, (),
                        (BarrierHandoffLeg(RelationEndpoint(target.first.op.op_id, "start"), 0,
                                           initial_context, (waiter.source,)),),
                        initially_satisfied=True)
                    self.handoffs.append(contract_handoff(initial_handoff))
                joined = arrival_conjunctions(self.lookup, wframe, cohort, generation, guard)
                for joined_guard, members in joined:
                    # This installer handles dense source images with g=q or
                    # q-1. Source alternatives may split a residue into several
                    # intervals; they must not become simultaneous arrivals.
                    lo, hi = self.interval(wframe, generation, joined_guard, members)
                    piece_context = replace(context, applicability=(visit, lo, hi))
                    incoming_legs = []
                    for contribution, piece in members:
                        aframe = piece[0]
                        arrival = self.source_event(aframe.family.effect)
                        incoming = self.incoming(family, contribution, aframe, arrival)
                        for source, endpoint in incoming:
                            source_map = self.mapping(source)
                            _need(source_map.target_loop == target_map.target_loop and
                                  source.last.chain == target.first.chain and
                                  source.last.launch == target.first.launch,
                                  "barrier_endpoint_scope_mismatch")
                            source_iteration = _project(piece, source_map.iteration)
                            relation = self.record(RelationEndpoint(source.last.op.op_id, endpoint),
                                RelationEndpoint(target.first.op.op_id, "start"), wframe,
                                source_iteration, target_iteration, lo, hi, target_map.target_loop,
                                target.first, (arrival.source, waiter.source))
                            incoming_legs.append(BarrierHandoffLeg(
                                relation.source, relation.distance,
                                piece_context, (arrival.source,)))
                        self.coverage[arrival.event_id] = "arrival"
                    handoff = BarrierHandoff(cohort.identity, cohort.slot, cohort.epoch_axes,
                        generation, piece_context, tuple(incoming_legs),
                        (BarrierHandoffLeg(RelationEndpoint(target.first.op.op_id, "start"), 0,
                                           piece_context, (waiter.source,)),))
                    result = contract_handoff(handoff)
                    self.handoffs.append(result)
                    _need(not result.gaps, "barrier_handoff_contraction_unresolved")
                self.coverage[waiter.event_id] = "initial_and_wait" if initial else "wait"
        # A nonblocking arrival without an observing successor is still an
        # interpreted source effect, not missing input and not an initial token.
        # No completion edge is needed solely to model such a terminal signal.
        for family in families:
            for contribution in family.cohort.contributions:
                for source in contribution.families:
                    event = self.source_event(source.effect)
                    if not any(key[0] == event.event_id for key in self.structural_coverage):
                        self.coverage.setdefault(event.event_id, "arrival_without_wait_successor")
        # Uniform residue classes must cover every finite target occurrence.
        output = []
        full, partial = [], []
        for key, (relation, pieces) in self.relations.items():
            count = self.index.nodes[self.relation_loops[key]].trips
            begin, end = max(0, relation.distance), min(count, count+relation.distance)
            (full if progression_union_covers(pieces, begin, end) else partial).append(relation)
        for relation in partial:
            _need(relation.source.event == "start" and any(
                r.source == replace(relation.source, event="done") and r.target == relation.target
                and r.distance == relation.distance and r.scope == relation.scope and r.launch == relation.launch
                for r in full), "barrier_finite_relation_coverage_pending:%s:%s:%d" % (
                    relation.source.operation, relation.target.operation, relation.distance))
        for relation in full:
            output.append(replace(relation, name="source:barrier:%s:%s:%s:%d" % (
                relation.source.operation, relation.source.event,
                relation.target.operation, relation.distance)))
        self.validate_slot_retirement(output)
        return BarrierProjection("recursive_consumed", tuple(output),
                                 tuple(sorted(self.slots)), families=len(families),
                                 handoffs=tuple(self.handoffs), flips=tuple(self.flips.values()),
                                 structural_coverage=tuple(self.structural_coverage.values()))

    def validate_slot_retirement(self, relations):
        """Retire only the exact lifetime whose users our handoffs cover."""
        from ..emission import pipelines
        found = set()
        for launch, scope, pipeline in pipelines(self.index.emitted.program, self.index.sight):
            for slot in pipeline.buffer_slots:
                key = launch, scope, slot.buffer
                if key not in self.slots:
                    continue
                sites = [s for s in self.index.emitted.program.op_sites()
                         if s.launch == launch and s.chain == scope]
                writers = {s.op.op_id for s in sites if slot.buffer in s.op.writes}
                readers = {s.op.op_id for s in sites if slot.buffer in s.op.reads}
                flip = self.flips.get((launch, scope, slot.release.op_id))
                if flip is not None:
                    _need(writers == {slot.acquire.op_id} and flip.buffer == slot.buffer,
                          "barrier_flip_slot_writer_mismatch")
                    edges = {(r.source.operation, r.source.event, r.target.operation, r.distance)
                             for r in relations if r.launch == launch and r.scope == scope}
                    # No producer wait reuses a slot when the finite loop fits
                    # entirely in the initially free storage capacity.
                    owner = next(b for b in self.index.bindings.values()
                                 if b.first.op.op_id == slot.acquire.op_id
                                 and b.first.launch == launch and b.first.chain == scope)
                    count = self.index.nodes[self.mapping(owner).target_loop].trips
                    _need(all((slot.acquire.op_id, "done", reader, 0) in edges and
                              (reader, "done", flip.operation, 0) in edges for reader in readers)
                          and (count <= slot.capacity or any(
                              a == flip.operation and b == "done" and d == slot.capacity
                              for a, b, c, d in edges)), "barrier_flip_lifetime_not_replaced")
                    found.add(key)
                    continue
                _need(writers == {slot.acquire.op_id} and readers == {slot.release.op_id},
                      "barrier_slot_lifetime_users_not_owned")
                _need(slot.acquire.kind == "start" and slot.release.kind == "done",
                      "barrier_slot_lifetime_events_not_owned")
                edges = {(r.source.operation, r.source.event, r.target.operation,
                          r.target.event, r.distance) for r in relations
                         if r.launch == launch and r.scope == scope}
                writer, reader = slot.acquire.op_id, slot.release.op_id
                bindings = {b.first.op.op_id: b for b in self.index.bindings.values()
                            if len(b.sites) == 1 and b.first.launch == launch and b.first.chain == scope}
                def reaches_writer(target):
                    if target == writer:
                        return True
                    return (target in bindings and writer in bindings and
                            self.index.actor_issue_covers(bindings[target], bindings[writer], 0))
                # A free wait may precede A then B on the same public actor.
                # Its completion edge plus that explicit issue order covers
                # both writers; no second handoff or new scheduling edge.
                released = any(src == reader and event == "done" and end == "start" and
                               distance == slot.capacity and reaches_writer(target)
                               for src, event, target, end, distance in edges)
                _need((writer, "done", reader, "start", 0) in edges and
                      released,
                      "barrier_slot_lifetime_relations_not_owned")
                _need(key not in found, "barrier_duplicate_slot_lifetime")
                found.add(key)
        _need(found == self.slots, "barrier_slot_lifetime_not_found")


def project_barriers(index):
    try:
        if not _selected(index):
            return BarrierProjection("not_selected"), {}
    except Refusal as error:
        # The structural selector has not claimed ownership. Existing handling
        # remains responsible for participation/nested-loop shapes outside this
        # bounded migration, rather than retrying them as a selected handoff.
        return BarrierProjection("not_selected", gaps=(str(error),)), {}
    ledger = interpret_barriers(index.neutral.queue_interpretation)
    projector = _Projector(index, ledger)
    projector.collect_arrival_witnesses()
    try:
        result = projector.run()
    except (_Unknown, Refusal) as error:
        result = BarrierProjection("unresolved", gaps=(str(error),),
                                   handoffs=tuple(projector.handoffs))
    from ..protocols import WAIT, ARRIVE
    arrivals = {(event.event_id, ordinal): projector.arrivals[event.event_id]
                for event in index.events.values() if event.event_id in projector.arrivals
                for ordinal in event.root_effect_indices
                if event.effects[ordinal].call in ARRIVE}
    if result.status == "unresolved":
        return result, arrivals
    for record in result.structural_coverage:
        index.mark(index.events[record.event_id], record.effect_index,
                   record.treatment, record.rule, relations=record.relations,
                   storage_ids=record.storage_ids, evidence=record.evidence)
    for event in index.events.values():
        if event.event_id not in projector.coverage:
            continue
        for ordinal in event.root_effect_indices:
            if event.effects[ordinal].call in WAIT | ARRIVE:
                unused = projector.coverage[event.event_id] == "arrival_without_wait_successor"
                index.mark(event, ordinal,
                           "recorded_no_successor" if unused else "represented_by_explicit_relation",
                           "recursive_barrier_unobserved_arrival" if unused else "recursive_barrier_handoff",
                           relations=() if unused else result.relations,
                           evidence=(projector.coverage[event.event_id],))
                if event.event_id in projector.arrivals:
                    arrivals[event.event_id, ordinal] = projector.arrivals[event.event_id]
    index.relations.extend(result.relations)
    return result, arrivals


def arrival_covers(witness, index, event, pending):
    """Replay original observer identity and compare actual finite mappings.

    A wait has no Builder product. Its identity comes from the existing queue
    cut; only completed products carry source-to-template occurrence mappings.
    """
    from ..protocols import temporal_loop, domain
    def same_axis(a, b):
        return (a is None and b is None) or (
            a is not None and b is not None and a.source == b.source
            and a.variable.same_as(b.variable))
    def same_mapping(a, b):
        return (a == b and same_axis(a.source_axis, b.source_axis) and
                _tir()[0].ir.structural_equal(a.iteration, b.iteration))
    try:
        if (event.event_id != witness.event_id or event.source != witness.source or
                domain(event) != witness.participants or
                not same_axis(temporal_loop(event), witness.source_axis)):
            return False
        owners, waits = _queue_before(index, event, {})
        actual = _arrival_witness(index, event, owners, waits)
        if (actual.products != witness.products or actual.waits != witness.waits or
                len(actual.occurrences) != len(witness.occurrences)):
            return False
        for a, b in zip(actual.occurrences, witness.occurrences):
            if not same_mapping(a, b):
                return False
        for binding in pending:
            key = binding.event_id, binding.product_index
            if key not in actual.products:
                return False
            mapping = occurrence_mapping(index, binding)
            position = actual.products.index(key)
            saved = actual.occurrences[position]
            owner = owners[position]
            if (mapping is None or not same_mapping(mapping, saved) or
                    tuple((s.launch, s.chain, s.op.op_id) for s in binding.sites) !=
                    tuple((s.launch, s.chain, s.op.op_id) for s in owner.sites)):
                return False
            if temporal_loop(event) is None:
                if mapping.kind != "fixed_boundary":
                    return False
            elif mapping.kind != "retained_body" or not same_axis(mapping.source_axis, temporal_loop(event)):
                return False
        return True
    except (_Unknown, Refusal):
        return False
