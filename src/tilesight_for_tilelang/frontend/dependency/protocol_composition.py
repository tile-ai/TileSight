"""Compose validated actor-owned queue actions across S6 regions.

Only protocol summaries and the prepared structure are consumed. Operations,
work and local dependency graphs are unchanged. Loop occurrences are ordinal
coordinates; repeated transfer states produce parameterized links, not cloned
operations. A failed composition never discharges a local obligation.

Link endpoint iterations use ordinal points or half-open ranges. A named
parameter shared by both endpoints pairs their iterations (including offsets);
it is not a Cartesian product of source and target occurrences. Other ranges
denote all participating occurrences, e.g. eight copy iterations to one commit.
"""
from copy import deepcopy
import json
from .facts import integer
from .participation import rendezvous_order


PENDING = {'async_uncommitted_at_region_exit', 'async_group_crosses_region_boundary',
           'async_queue_entry_unresolved'}


class Unresolved(Exception):
    pass


class Transfer:
    def __init__(self, facts, plan, actor, event_regions, actions):
        self.f, self.plan, self.actor = facts, plan, actor
        self.locations, self.actions = event_regions, actions
        self.open, self.groups, self.release = [], [], None
        self.seen_commit, self.seen_wait = False, False
        self.links, self.entry_waits, self.loops = [], [], []
        self.committed, self.waited, self.observed_waits = set(), set(), set()

    def queue_key(self, action, event):
        return (action.get('mechanism', 'cp_async_group'), self.f.actor_key(event))

    def event(self, ref):
        return self.plan.regions[ref['region']].events[ref['event']]

    def ref(self, eid, iterations):
        return dict(region=self.locations[eid], event=eid, iterations=deepcopy(iterations))

    def link(self, source, target, reason, event='done', assumptions=()):
        if source == target:
            return
        self.links.append(dict(source=source, target=target, reason=reason,
            source_event=event, target_event='start', parameters={}, assumptions=tuple(assumptions),
            mechanism=self.actor[0]))

    def tree(self, node):
        if node['kind'] == 'region':
            region = self.plan.regions[node['region_ref']]
            leaves = []
            for eid in region.events:
                action = self.actions.get(eid)
                if action is not None:
                    if self.queue_key(action, region.events[eid]) == self.actor:
                        leaves.append(dict(kind='action', **action))
                else:
                    leaves.append(dict(kind='event', event=eid))
            result = dict(kind='sequence', items=leaves)
            if region.kind == 'pipeline':
                result = dict(kind='repeat', axis=region.axis, items=[result])
            return result
        items = [self.tree(c) for c in node.get('items', ())]
        return dict(kind='repeat' if node['kind'] == 'serial_loop' else 'sequence',
                    axis=node.get('axis'), items=items)

    def kinds(self, tree):
        if tree['kind'] == 'action':
            return {tree['action']}
        return set().union(*(self.kinds(c) for c in tree.get('items', ())))

    def run(self, tree, iterations=None):
        iterations = iterations or {}
        kind = tree['kind']
        if kind in ('action', 'event'):
            ref = self.ref(tree['event'], iterations)
            if self.release and ref['region'] != self.release['region']:
                order = rendezvous_order(self.f, self.event(ref), self.event(self.release))
                if order.disposition == 'emit':
                    self.link(self.release, ref, 'async_wait_release', assumptions=order.assumptions)
                # This composer only resolves protocol obligations. Unknown
                # ordinary-event participation is not a queue ownership proof.
            if kind == 'action':
                self.apply(tree, ref)
            return
        if kind == 'repeat':
            return self.repeat(tree, iterations)
        for child in tree.get('items', ()):
            self.run(child, iterations)

    def apply(self, action, ref):
        kind = action['action']
        if kind == 'submit':
            self.open.append(ref)
            if action.get('implicit_commit'):
                self.commit(ref)
        elif kind == 'commit':
            self.commit(ref)
        else:
            self.observed_waits.add(ref['event'])
            if not self.seen_commit:
                self.entry_waits.append(ref)
            retained = action['retained_groups']
            # A compressed run still denotes N separately committed groups.
            # Retaining one means the newest group, not the entire run.
            drain = max(0, sum(g.get('repeat_count', 1) for g in self.groups)-retained)
            completed = []
            while drain and self.groups:
                group = self.groups.pop(0)
                count = group.get('repeat_count', 1)
                take = min(drain, count)
                if take < count:
                    completed.append(self.group_slice(group, 0, take))
                    self.groups.insert(0, self.group_slice(group, take, count))
                else:
                    completed.append(group)
                drain -= take
            for group in completed:
                self.link(group['commit'], ref, 'async_wait_commit', event='start')
                self.waited.add(group['commit']['event'])
                for copy in group['copies']:
                    self.link(copy, ref, 'async_wait_complete')
            self.release, self.seen_wait = ref, True

    def commit(self, ref):
        for copy in self.open:
            self.link(copy, ref, 'async_commit', event='start')
            self.committed.add(copy['event'])
        self.groups.append(dict(commit=ref, copies=self.open))
        self.open = []
        self.seen_commit = True

    @staticmethod
    def group_slice(group, start, stop):
        result = deepcopy(group)
        axis = group['repeat_axis']
        lower = group['commit']['iterations'][axis]['start']
        for ref in [result['commit'], *result['copies']]:
            ref['iterations'][axis] = dict(start=lower+start, stop=lower+stop, step=1)
        result['repeat_count'] = stop-start
        return result

    def single_implicit_submit(self, tree):
        if tree['kind'] == 'repeat':
            return False
        if tree['kind'] == 'action':
            return tree['action'] == 'submit' and tree.get('implicit_commit', False)
        actions = []
        def walk(node):
            if node['kind'] in ('repeat', 'action'):
                actions.append(node)
            else:
                for child in node.get('items', ()):
                    walk(child)
        walk(tree)
        return len(actions) == 1 and self.single_implicit_submit(actions[0])

    def state(self):
        return dict(open=self.open, groups=self.groups, release=self.release,
                    seen_commit=self.seen_commit, seen_wait=self.seen_wait)

    @staticmethod
    def shifted(value, axis, offset):
        if isinstance(value, dict):
            result = {k: Transfer.shifted(v, axis, offset) for k,v in value.items()}
            if 'iterations' in result and isinstance(result['iterations'].get(axis), int):
                result['iterations'][axis] += offset
            return result
        if isinstance(value, list):
            return [Transfer.shifted(v, axis, offset) for v in value]
        return value

    def repeat(self, tree, iterations):
        kinds = self.kinds(tree)
        axis = tree.get('axis')
        count = integer(axis['extent'].value) if axis else None
        if count == 0:
            return
        if count is None or count < 0:
            if kinds:
                raise Unresolved('protocol_loop_extent_unresolved')
            return
        aid = axis['axis_id']
        body = dict(kind='sequence', items=tree.get('items', ()))
        if not self.open and self.single_implicit_submit(body):
            # One tile operation commits once per round. Export an ordered
            # run of committed occurrences without cloning main-loop events.
            self.run(body, dict(iterations, **{aid:dict(start=0, stop=count, step=1)}))
            self.groups[-1].update(repeat_axis=aid, repeat_count=count)
            self.loops.append(dict(axis=aid, extent=count, transfer_steps=1,
                                   method='committed_group_run'))
            return
        if not kinds or kinds == {'submit'} and not self.has_implicit(tree):
            # All iterations contribute to the same open group. Preserve the
            # full occurrence range, including nonzero source lower bounds in
            # the unchanged region axis; never turn N copies into N groups.
            for child in tree.get('items', ()):
                self.run(child, dict(iterations, **{aid: dict(start=0, stop=count, step=1)}))
            return
        previous = None
        for i in range(min(count, 32)):
            begin = len(self.links)
            for child in tree.get('items', ()):
                self.run(child, dict(iterations, **{aid:i}))
            state = self.state()
            normalized = self.shifted(state, aid, -i)
            if normalized == previous:
                if i+1 < count:
                    for link in self.links[begin:]:
                        generalized = deepcopy(link)
                        generalized['parameters'][aid] = dict(start=i+1, stop=count, step=1)
                        for endpoint in ('source','target'):
                            pos = generalized[endpoint]['iterations'].get(aid)
                            if isinstance(pos, int):
                                generalized[endpoint]['iterations'][aid] = dict(parameter=aid, offset=pos-i)
                        self.links.append(generalized)
                    state = self.shifted(state, aid, count-1-i)
                    self.open, self.groups, self.release = state['open'], state['groups'], state['release']
                self.loops.append(dict(axis=aid, extent=count, transfer_steps=i+1,
                                       method='stationary_protocol_transfer'))
                return
            previous = normalized
        if count > 32:
            raise Unresolved('protocol_transfer_summary_unresolved')
        self.loops.append(dict(axis=aid, extent=count, transfer_steps=count,
                               method='finite_protocol_transfer'))

    def has_implicit(self, tree):
        return bool(tree.get('implicit_commit')) or any(self.has_implicit(c) for c in tree.get('items', ()))


def compose_protocols(facts, plan):
    locations = {eid:rid for rid,r in plan.regions.items() for eid in r.events}
    actions, by_actor, representatives = {}, {}, {}
    for rid, region in plan.regions.items():
        for action in region.boundary['async_protocol'].get('actions', ()):
            row = dict(action)
            row['action'] = row.pop('kind')
            actions[row['event']] = row
            actor = (row.get('mechanism', 'cp_async_group'), facts.actor_key(region.events[row['event']]))
            by_actor.setdefault(actor, set()).add(rid)
            representatives.setdefault(actor, region.events[row['event']])
    result = dict(schema='frontend-async-composition/v1', links=[], resolutions=[],
                  finite_tail_obligations=[], unresolved=[], loop_summaries=[])
    for actor, regions in by_actor.items():
        pending = [(r,row) for r in plan.regions.values() for row in r.requirements
                   if row['code'] in PENDING and row['owner'] in r.events
                   and (row.get('mechanism', 'cp_async_group'), facts.actor_key(r.events[row['owner']])) == actor]
        if len(regions) < 2 or not pending:
            continue
        # Queue ownership must already be established locally. Incompatible
        # overlapping actor domains cannot be repaired by this composition.
        own = representatives[actor]
        mismatch = any(key[0] == actor[0] and key != actor and facts.actor_overlap(own,e) is not False
                       for key,e in representatives.items())
        invalid = any(row['code'].startswith(('async_', 'wgmma_')) and row['code'] not in PENDING
                      and row.get('mechanism', 'cp_async_group') == actor[0]
                      and row['owner'] in r.events and facts.actor_overlap(own,r.events[row['owner']]) is not False
                      for r in plan.regions.values() for row in r.requirements)
        if mismatch or invalid:
            result['unresolved'].append(dict(owners=[row['owner'] for _,row in pending],
                reason='protocol_queue_domain_or_activation_unresolved'))
            continue
        transfer = Transfer(facts, plan, actor, locations, actions)
        try:
            transfer.run(transfer.tree(plan.structure))
        except Unresolved as error:
            result['unresolved'].append(dict(owners=[row['owner'] for _,row in pending], reason=str(error)))
            continue
        open_ids = {ref['event'] for ref in transfer.open}
        unresolved_waits = {ref['event'] for ref in transfer.entry_waits}
        tail_commits = set()
        if transfer.seen_wait:
            for group in transfer.groups:
                tail_commits.add(group['commit']['event'])
                for ref in group['copies']:
                    result['finite_tail_obligations'].append(dict(source=ref, source_event='done',
                        policy='outer_sequence_drains_committed_groups'))
        for region,row in pending:
            owner, code = row['owner'], row['code']
            resolved = ((code == 'async_uncommitted_at_region_exit' and owner in transfer.committed and owner not in open_ids)
                or (code == 'async_group_crosses_region_boundary' and owner in transfer.waited | tail_commits)
                or (code == 'async_queue_entry_unresolved' and owner in transfer.observed_waits and owner not in unresolved_waits))
            if resolved:
                region.requirements.remove(row)
                evidence = dict(region=region.region_id, obligation=row, resolution='composed_protocol')
                result['resolutions'].append(evidence)
                region.boundary['async_protocol']['composition_ref'] = 'dependency_plan.async_protocol'
                if code == 'async_uncommitted_at_region_exit':
                    region.boundary['completion_policy'] = 'async_protocol_obligations_exported'
        result['links'].extend(transfer.links)
        result['loop_summaries'].extend(transfer.loops)
    # Duplicate evidence can arise at structural wrappers; deterministic keys
    # keep reports stable without merging occurrence coordinates.
    result['links'] = list({json.dumps(row, sort_keys=True):row for row in result['links']}.values())
    plan.async_protocol = result
