"""Actor-owned cp.async and WGMMA queues, over S1 signatures and S3 operands.

No assumed empty incoming queue: waits only discharge groups recorded here.
Validated actions and local obligations are exported for structural composition;
only obligations still open after that composition become final diagnostics.
Mechanisms have separate state even when their issuing actors are identical.
"""
from .facts import integer
from .participation import rendezvous_order


class Queues:
    def __init__(self, facts, region, edges, require, mechanism='cp_async_group'):
        self.f, self.r, self.edges = facts, region, edges
        self.mechanism = mechanism
        self.require = lambda r, code, owner: require(r, code, owner, mechanism=mechanism)
        self.open, self.groups, self.releases = {}, {}, {}
        self.completed = set()
        self.records = []
        self.actions = []
        self.history, self.waits, self.entry_waits = {}, {}, []
        representatives = {}
        for event in region.events.values():
            semantic = facts.m.operations[event.operation_ref].semantics
            if self.accepts(semantic):
                representatives.setdefault(facts.actor_key(event), event)
        self.incompatible = set()
        items = list(representatives.items())
        for i, (a, left) in enumerate(items):
            for b, right in items[i+1:]:
                if facts.actor_overlap(left, right) is not False:
                    self.incompatible.update((a, b))

    def accepts(self, semantic):
        if self.mechanism == 'wgmma_group':
            return ((semantic.get('matrix_instruction') or {}).get('completion_protocol') == 'wgmma_group'
                    or semantic['opcode'] in ('tl.tileop.wgmma_gemm', 'tl.warpgroup_commit_batch',
                                           'tl.warpgroup_wait', 'tl.wait_wgmma'))
        return ((semantic.get('transfer') or {}).get('completion_protocol') == 'cp_async_group'
                or semantic['opcode'] in ('tl.tileop.async_copy', 'tirx.ptx_commit_group',
                                          'tl.cp_async_commit', 'tirx.ptx_wait_group', 'tl.cp_async_wait'))

    def visit(self, event, op):
        actor = self.f.actor_key(event)
        for key, release in self.releases.items():
            order = rendezvous_order(self.f, event, self.r.events[release])
            if order.disposition == 'emit':
                self.edges.add(release, event.event_id, 'async_wait_release', assumptions=order.assumptions)
            elif order.disposition == 'unresolved':
                self.require(self.r, 'async_wait_release_participation_unresolved', event.event_id)
        transfer = op.semantics.get('transfer') or {}
        name = op.semantics['opcode']
        if not self.accepts(op.semantics):
            return False
        submit = transfer.get('completion_protocol') == 'cp_async_group'
        implicit = False
        if name == 'tl.tileop.async_copy':
            flag = (op.semantics.get('annotations') or {}).get('no_implicit_async_commit_wait', 0)
            if integer(flag) != 0:
                self.require(self.r, 'async_copy_mechanism_unresolved', event.event_id)
                return True
            submit, implicit = True, True
        commit = name in ('tirx.ptx_commit_group', 'tl.cp_async_commit')
        wait = name in ('tirx.ptx_wait_group', 'tl.cp_async_wait')
        if self.mechanism == 'wgmma_group':
            submit = event.completion_contract.get('action') == 'submit'
            implicit = bool(event.completion_contract.get('implicit_commit'))
            commit = name == 'tl.warpgroup_commit_batch'
            wait = name in ('tl.warpgroup_wait', 'tl.wait_wgmma')
            if submit and implicit:
                wg_wait = next((p.resolved_value for p in op.operands if p.operand_id.endswith('/arg:15')), None)
                if wg_wait is None or wg_wait.state != 'known' or integer(wg_wait.value) != -1:
                    self.require(self.r, 'wgmma_implicit_wait_unresolved', event.event_id)
                    return True
            from .synchronization import complete_warps
            if not complete_warps(self.f, event, group_size=128):
                self.require(self.r, 'wgmma_group_participants_unresolved', event.event_id)
                return True
        if not (submit or commit or wait):
            return False
        if actor in self.incompatible:
            self.require(self.r, 'async_queue_domain_mismatch', event.event_id)
            return True
        if not self.f.executes_when_participating(event):
            self.require(self.r, 'async_queue_participation_unresolved', event.event_id)
            return True
        opened = self.open.setdefault(actor, [])
        groups = self.groups.setdefault(actor, [])
        history = self.history.setdefault(actor, [])
        if submit:
            self.actions.append(dict(kind='submit', mechanism=self.mechanism, event=event.event_id, implicit_commit=implicit))
            opened.append(event.event_id)
            event.completion = 'asynchronous'
            if implicit:
                group = (event.event_id, tuple(opened))
                groups.append(group)
                history.append(group)
                opened.clear()
        elif commit:
            if op.operands:
                self.require(self.r, 'async_commit_arguments_unresolved', event.event_id)
                return True
            self.actions.append(dict(kind='commit', mechanism=self.mechanism, event=event.event_id))
            for copy in opened:
                self.edges.add(copy, event.event_id, 'async_commit', event='start')
            groups.append((event.event_id, tuple(opened)))
            history.append((event.event_id, tuple(opened)))
            opened.clear()
            event.completion = 'immediate'
        else:
            args = [p.resolved_value for p in op.operands]
            count = integer(args[0].value) if len(args) == 1 and args[0].state == 'known' else None
            if count is None or count < 0:
                self.require(self.r, 'async_wait_limit_unresolved', event.event_id)
                return True
            if self.mechanism == 'wgmma_group' and count > 7:
                self.require(self.r, 'async_wait_limit_unresolved', event.event_id)
                return True
            self.actions.append(dict(kind='wait', mechanism=self.mechanism, event=event.event_id, retained_groups=count))
            if not groups:
                self.entry_waits.append((actor, event.event_id))
            self.waits.setdefault(actor, []).append((event.event_id, len(history), count))
            drain = max(0, len(groups) - count)
            discharged = groups[:drain]
            del groups[:drain]
            for committed, copies in discharged:
                self.edges.add(committed, event.event_id, 'async_wait_commit', event='start')
                for copy in copies:
                    self.edges.add(copy, event.event_id, 'async_wait_complete')
                    self.completed.add(copy)
            self.releases[actor] = event.event_id
            self.records.append(dict(wait=event.event_id, retained_groups=count,
                                     completed_copies=tuple(c for _, cs in discharged for c in cs)))
            event.completion = 'synchronous'
        return True

    def close(self):
        pending = []
        periodic = {}
        tail_obligations = []
        extent = integer(self.r.axis['extent'].value) if self.r.axis else None
        positions = {eid:i for i,eid in enumerate(self.r.events)}
        if self.r.kind == 'pipeline' and extent is not None and extent > 0:
            for actor, groups in self.history.items():
                q = len(groups)
                if not q or self.open.get(actor):
                    continue
                for g, (commit, copies) in enumerate(groups, 1):
                    candidates = []
                    for wait, before, retained in self.waits.get(actor, ()):
                        distance = max(0, (g + retained - before + q - 1)//q)
                        if distance == 0 and positions[wait] <= positions[commit]:
                            distance = 1
                        candidates.append((distance, positions[wait], wait))
                    if not candidates:
                        continue
                    distance, _, wait = min(candidates)
                    periodic[(actor, commit)] = (distance, wait)
                    for copy in copies:
                        if distance < extent:
                            self.edges.add(copy, wait, 'async_wait_complete', distance=distance)
                        if distance:
                            # Relative to the last executed iteration. A range
                            # preserves every outstanding occurrence without
                            # expanding the main loop or assuming FIFO completion.
                            tail_obligations.append(dict(source=copy, source_event='done',
                                relative_iteration_offsets=dict(start=1-min(distance, extent), stop=1, step=1)))
                    self.records.append(dict(commit=commit, wait=wait, distance=distance,
                        group_in_iteration=g, groups_per_iteration=q,
                        finite_tail='explicit_occurrence_obligations', first_iteration='external_entry_if_needed'))
        for actor, wait in self.entry_waits:
            if not (self.r.kind == 'pipeline' and any(key[0] == actor for key in periodic)):
                self.require(self.r, 'async_queue_entry_unresolved', wait)
        for actor, opened in self.open.items():
            for event in opened:
                self.require(self.r, 'async_uncommitted_at_region_exit', event)
                pending.append(event)
        for actor, groups in self.groups.items():
            for commit, copies in groups:
                if (actor, commit) not in periodic:
                    self.require(self.r, 'async_group_crosses_region_boundary', commit)
                pending.extend(copies)
        return dict(actions=tuple(self.actions), waits=tuple(self.records), pending_copies=tuple(pending), release_events=tuple(self.releases.values()),
                    finite_tail_obligations=tuple(tail_obligations),
                    entry_waits=tuple(wait for _, wait in self.entry_waits))
