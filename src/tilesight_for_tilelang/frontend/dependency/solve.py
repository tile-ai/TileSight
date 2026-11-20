"""S6-B forward within-iteration analysis over immutable operation facts."""
from .contracts import Edges
from .protocols import Queues
from .synchronization import storage_rendezvous, conflicting_generations, compressed_cta_rendezvous
from .participation import Ordering, local_order, rendezvous_order, conditional_domain_order


def _integer(value):
    return int(value) if isinstance(value, int) or type(value).__name__ == 'IntImm' else None


def require(region, code, owner, **evidence):
    row = dict(code=code, owner=owner, **evidence)
    if row not in region.requirements:
        region.requirements.append(row)


class Memory:
    def __init__(self, facts, region, edges):
        self.f, self.r, self.edges = facts, region, edges
        self.writes, self.reads, self.incoming, self.first_writes = [], [], [], []
        self.published = {}

    def ordered(self, a, b, distance=0):
        return self.ordering(a, b, distance).disposition == 'emit'

    def ordering(self, a, b, distance=0):
        source, target = self.r.events[a.event_ref], self.r.events[b.event_ref]
        if self.f.actor_overlap(source, target) is True or self.publication_order(a, b, distance) or self.protocol_order(a, b, distance):
            return Ordering('emit')
        if a.scope.startswith('local') and b.scope.startswith('local'):
            return local_order(self.f, source, target)
        if a.scope.startswith(('shared', 'global')) and b.scope.startswith(('shared', 'global')):
            return conditional_domain_order(source, target)
        return Ordering('unresolved')

    def publication_order(self, a, b, distance):
        return (distance == 0 and a.event_ref in self.published
                and self.f.actor_covers(self.r.events[self.published[a.event_ref]], self.r.events[b.event_ref]))

    def protocol_order(self, a, b, distance, *, visibility=False):
        extent = _integer(self.r.axis['extent'].value) if self.r.axis else 1
        if extent is None:
            return False
        return any(proof.source == a.event_ref and proof.target == b.event_ref
                   and proof.distance == distance and proof.source_iteration_range[0] <= 0
                   and proof.source_iteration_range[1] >= extent-distance
                   and (not visibility or proof.shared_visible) for proof in self.r.order_evidence)

    def can_cover(self, cover, covered, source, target, distance=0):
        """Geometry never supplies execution order or occurrence certainty."""
        owner, other = self.r.events[cover.event_ref], self.r.events[covered.event_ref]
        order = self.ordering(source, target, distance)
        return (order.disposition == 'emit'
                and 'conditional_issuer_domain_order' not in order.assumptions
                and self.f.executes_when_participating(owner)
                and (self.f.actor_covers(owner, other)
                     or (cover.scope.startswith('shared') and (
                         self.publication_order(source, target, distance)
                         or self.protocol_order(source, target, distance, visibility=True)))))

    def remaining(self, access, covers, *, earlier):
        pieces = (access,)
        for cover in covers:
            source, target = (cover, access) if earlier else (access, cover)
            if self.can_cover(cover, access, source, target):
                pieces = tuple(part for piece in pieces for part in self.f.regions.subtract(piece, cover, self.r.events))
        return pieces

    def relate(self, a, b, reason, distance=0):
        if a.event_ref == b.event_ref and distance == 0:
            return False
        relation, covers = self.f.compare(a, b, self.r.events, axis=self.r.axis, distance=distance)
        if relation == 'disjoint':
            return False
        ordering = self.ordering(a, b, distance)
        if ordering.disposition == 'absent':
            return False
        if ordering.disposition != 'emit':
            require(self.r, 'cross_actor_order_unresolved', b.event_ref,
                    source_access=a.access_id, target_access=b.access_id,
                    source_event=a.event_ref, target_event=b.event_ref,
                    relation=reason, distance=distance, address_relation=relation,
                    missing_evidence='actor_or_protocol_order')
            return False
        self.edges.add(a.event_ref, b.event_ref, reason, distance=distance,
                       assumptions=ordering.assumptions + (() if relation == 'overlap' else ('possible_address_overlap',)))
        return covers and self.can_cover(b, a, a, b, distance)

    def consumes(self, access):
        self.consume_event((access,))

    def consume_event(self, accesses):
        """All effects see the pre-operation state; no internal scheduling edge."""
        reads = [a for a in accesses if a.mode == 'read']
        writes = [a for a in accesses if a.mode == 'write']
        if len(reads) + len(writes) != len(accesses):
            raise ValueError('S6 requires separate read and write access identities')
        for access in reads:
            for previous in self.writes:
                self.relate(previous, access, 'RAW')
            self.incoming.extend(self.remaining(access, self.writes, earlier=True))
        for access in writes:
            self.first_writes.extend(self.remaining(access, self.writes, earlier=True))
            for previous in self.reads:
                self.relate(previous, access, 'WAR')
            for previous in self.writes:
                self.relate(previous, access, 'WAW')
        self.reads = [part for p in self.reads for part in self.remaining(p, writes, earlier=False)]
        self.writes = [part for p in self.writes for part in self.remaining(p, writes, earlier=False)]
        self.reads.extend(reads)
        self.writes.extend(writes)


def solve_round(facts, region):
    from .election import split_events, phase as election_phase
    region.events, _, unresolved_elections = split_events(facts, region.events)
    for ref in unresolved_elections:
        require(region, 'election_participants_unresolved', ref)
    edges = Edges()
    memory = Memory(facts, region, edges)
    last, produced, external_values = {}, {}, set()
    barriers = []
    elections = []
    proxy_fences = []
    from .proxy_fence import phase as proxy_phase
    seen = []
    queues = Queues(facts, region, edges, require)
    wgmma = Queues(facts, region, edges, require, 'wgmma_group')
    implicit = {}
    conflicting_barriers = conflicting_generations(facts, region)
    from .named_fallback import prepare as prepare_named, install as install_named
    named_fallback,named_ledgers=prepare_named(facts,region,conflicting_barriers)
    install_named(facts,region,edges,named_fallback,named_ledgers)
    tma_inputs = []
    from .scoped_sync import ScopedSynchronization
    scoped_sync = ScopedSynchronization(facts, region, edges, require)
    for eid, event in region.events.items():
        if event.work_allocation.get('internal_named_arrival'):
            continue
        op = facts.m.operations[event.operation_ref]
        state = op.semantics.get('implicit_state')
        if state:
            if state.get('resource') != 'curand_state' or not (event.participants.value or {}).get('exact_membership_when_active'):
                require(region, 'implicit_state_not_lowered', eid)
            else:
                for previous in implicit.values():
                    overlap = facts.actor_overlap(region.events[previous], event)
                    if overlap is True:
                        edges.add(previous, eid, 'implicit_state')
                    elif overlap is None:
                        require(region, 'implicit_state_participation_unresolved', eid)
                implicit[facts.actor_key(event)] = eid
        for previous in last.values():
            if facts.actor_overlap(region.events[previous], event) is True:
                edges.add(previous, eid, 'issue_order', event='start')
        last[facts.actor_key(event)] = eid
        for election in elections:
            phase = election_phase(facts, region.events[election], event, before=False)
            if phase is not None:
                edges.add(election, eid, 'election_release', event=phase)
        if op.semantics.get('thread_election') and eid not in unresolved_elections:
            for prior in seen:
                phase = election_phase(facts, event, region.events[prior], before=True)
                if phase is not None:
                    edges.add(prior, eid, 'election_arrival', event=phase)
            elections.append(eid)
        for barrier in barriers:
            order = rendezvous_order(facts, event, region.events[barrier])
            if order.disposition == 'emit':
                edges.add(barrier, eid, 'barrier_release', assumptions=order.assumptions)
            elif order.disposition == 'unresolved':
                require(region, 'barrier_release_participation_unresolved', eid)
        for producer in facts.value_sources(op, event.guards):
            if producer in produced:
                for source in produced[producer]:
                    source_op = facts.m.operations[region.events[source].operation_ref]
                    if (not source_op.semantics.get('thread_election')
                            or facts.actor_overlap(region.events[source], event) is not False):
                        edges.add(source, eid, 'value_or_control')
            else:
                external_values.add((producer, eid))
        if op.semantics.get('thread_election'):
            produced.setdefault(op.instance_id, []).append(eid)
        else:
            produced[op.instance_id] = [eid]
        for fence in proxy_fences:
            phase = proxy_phase(facts, region.events[fence], event, before=False)
            if phase is not None:
                edges.add(fence, eid, 'proxy_fence_order', event=phase)
        handled = queues.visit(event, op)
        handled = wgmma.visit(event, op) or handled
        if eid in named_fallback:
            ledger=named_fallback[eid]
            if ledger['status']!='closed':
                require(region,ledger['reason'],eid,barrier_identity=ledger['identity'],
                        frontier=ledger.get('frontier',()))
            event.completion='synchronous'
            handled=True
        if op.semantics['opcode'] == 'tl.fence_proxy_async':
            handled = True
            if op.operands:
                require(region, 'proxy_fence_arguments_unresolved', eid)
            else:
                for prior in seen:
                    phase = proxy_phase(facts, event, region.events[prior], before=True)
                    if phase is not None:
                        edges.add(prior, eid, 'proxy_fence_order', event=phase)
                # Completion of the fence itself is not completion of a copy,
                # a queue group, or work issued by another physical actor.
                event.completion = 'synchronous'
                proxy_fences.append(eid)
        if event.completion_contract.get('action') == 'submit' and event.completion_contract.get('mechanism') in ('mbarrier', 'tma_store_group', 'tma_unknown'):
            contract = event.completion_contract
            tma_inputs.append(dict(event_ref=eid, context_ref=event.context_ref,
                                   participants=event.participants, guards=event.guards, contract=contract))
            missing = contract.get('missing_fields', ())
            require(region, 'tma_completion_binding_unresolved' if missing else 'tma_completion_generation_unresolved',
                    eid, mechanism=contract.get('mechanism'), missing_fields=missing,
                    obligation='establish_transaction_completion_before_release')
            handled = True
        if op.semantics['kind'] == 'synchronization' and not handled:
            scoped = scoped_sync.visit(event, op, seen)
            sync_assumptions = ()
            if scoped is None:
                supported, reason = storage_rendezvous(facts, event, op)
                if supported and compressed_cta_rendezvous(event, op):
                    sync_assumptions = ('inner_serial_cap16_rendezvous',)
            else:
                supported, reason, sync_assumptions = scoped
            if supported == 'arrive':
                seen.append(eid)
                continue
            if eid in conflicting_barriers:
                supported, reason = False, 'named_barrier_generation_unresolved'
            if supported:
                for prior in seen:
                    p = region.events[prior]
                    order = rendezvous_order(facts, p, event)
                    if order.disposition == 'absent':
                        continue
                    if order.disposition == 'unresolved':
                        require(region, 'barrier_arrival_participation_unresolved', prior)
                        continue
                    if p.completion in ('synchronous', 'immediate') or prior in queues.completed | wgmma.completed:
                        edges.add(prior, eid, 'scoped_barrier' if scoped else 'cta_barrier',
                                  assumptions=order.assumptions + sync_assumptions)
                        if facts.actor_covers(event, p):
                            memory.published[prior] = eid
                    else:
                        require(region, 'async_completion_before_barrier_unresolved', prior)
                barriers.append(eid)
                event.completion = 'synchronous'
            else:
                require(region, reason, eid)
        elif not handled and event.completion not in ('synchronous', 'immediate'):
            require(region, 'completion_not_lowered', eid)
        memory.consume_event(event.accesses)
        seen.append(eid)
    scoped_sync.close()
    region.boundary = dict(incoming_reads=tuple(memory.incoming), first_writes=tuple(memory.first_writes), outgoing_writes=tuple(memory.writes),
                           outstanding_reads=tuple(memory.reads), external_values=tuple(sorted(external_values)),
                           actor_issue_exits=tuple(last.values()), completion_policy='outer_sequence_drains_region')
    cp_summary, wg_summary = queues.close(), wgmma.close()
    region.boundary['async_protocol'] = {k: cp_summary[k] + wg_summary[k] for k in cp_summary}
    region.boundary['tma_protocol_inputs'] = tuple(tma_inputs)
    region.boundary['implicit_state_exits'] = tuple(implicit.values())
    region.boundary['barrier_releases'] = tuple(barriers)
    region.boundary['named_barrier_ledgers'] = tuple(named_ledgers)
    region.boundary['proxy_fences'] = tuple(dict(event_ref=eid,memory_scope='shared::cta',
        async_completion=False,rendezvous=False) for eid in proxy_fences)
    return edges, memory, last


def finish(region, edges):
    region.constraints = edges.snapshot()
    targets = {e.target for e in region.constraints if e.distance == 0}
    region.boundary['entry_events'] = tuple(e for e in region.events if e not in targets)
    # A conditional/subset consumer does not replace its producer's completion
    # obligation. Keep the explicit drain set until S7 can prove reductions.
    region.boundary['exit_events'] = tuple(region.events)
    region.assumptions = sorted({a for edge in region.constraints for a in edge.assumptions})
    for event in region.events.values():
        contract = event.completion_contract
        if contract.get('projection') == 'single_cta':
            region.assumptions = sorted(set(region.assumptions) | {
                contract['scope'] + '_sync_single_cta_projection',
                'remote_cta_wait_and_sync_cost_not_modeled'})
    if any(x['actual_value'] is None for e in region.events.values() for x in e.inner_iterations):
        region.assumptions = sorted(set(region.assumptions) | {'inner_serial_cap16', 'inner_serial_may_access_domain'})
    if any(x.get('variable_count') for e in region.events.values() for x in e.inner_iterations):
        region.assumptions = sorted(set(region.assumptions) | {'inner_serial_variable_count_mean'})
    region.status = 'completed_with_requirements' if region.requirements else 'completed'


def solve_segment(facts, region):
    edges, _, _ = solve_round(facts, region)
    finish(region, edges)
