"""Grid/cluster synchronization projected onto the analyzed CTA.

Remote waiting and synchronization costs are not modeled. An arrive alone
never releases subsequent work. Source protocol scope is retained explicitly.
"""


class ScopedSynchronization:
    def __init__(self, facts, region, edges, require):
        self.facts, self.region, self.edges, self.require = facts, region, edges, require
        self.pending = None

    def visit(self, event, op, seen):
        name = op.semantics['opcode']
        if name not in ('tl.sync_grid', 'tl.cluster_sync', 'tl.cluster_arrive',
                        'tl.cluster_arrive_relaxed', 'tl.cluster_wait'):
            return None
        domain = event.participants.value or {}
        if not self.facts.executes_when_participating(event) or not domain.get('full_cta_when_active'):
            return False, 'scoped_sync_participants_unresolved', ()
        scope = 'grid' if name == 'tl.sync_grid' else 'cluster'
        assumptions = (scope + '_sync_single_cta_projection', 'remote_cta_wait_and_sync_cost_not_modeled')
        event.completion_contract = dict(event.completion_contract, scope=scope,
            projection='single_cta', source_opcode=name,
            unmodeled=('remote_wait', 'synchronization_cost'))
        if name in ('tl.cluster_arrive', 'tl.cluster_arrive_relaxed'):
            if self.pending is not None:
                return False, 'cluster_arrive_without_wait', assumptions
            self.pending = event.event_id
            event.completion = 'synchronous'
            for prior in seen:
                if self.region.events[prior].completion in ('synchronous', 'immediate'):
                    self.edges.add(prior, event.event_id, 'cluster_arrival', assumptions=assumptions)
            return 'arrive', '', assumptions
        if name == 'tl.cluster_wait':
            if self.pending is None:
                return False, 'cluster_wait_without_arrive', assumptions
            self.edges.add(self.pending, event.event_id, 'cluster_arrive_wait', assumptions=assumptions)
            self.pending = None
        elif name == 'tl.cluster_sync' and self.pending is not None:
            return False, 'cluster_arrive_without_wait', assumptions
        return True, '', assumptions

    def close(self):
        if self.pending is not None:
            self.require(self.region, 'cluster_arrive_without_wait', self.pending)
