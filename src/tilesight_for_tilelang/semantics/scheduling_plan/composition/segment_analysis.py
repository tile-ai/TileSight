"""Independent P3 single-execution solver over grouped P1 instances."""
from dataclasses import replace

from ...operations import TILE_FAMILIES, _SYNC_CALLS, pure_value_call
from ...call_descriptions import CALL_DESCRIPTIONS
from ..conservative.contracts import IssueRelation
from ..conservative.policy import decide_dependency
from .contracts import OperationEndpoint, SegmentResult
from .segment_state import SegmentState, unique
from .protocols import apply_protocol, protocol


class SegmentAnalyzer:
    def __init__(self, facts):
        self.facts = facts
        self.operations = {item.endpoint_id: item for item in facts.operations}
        self.consumed = set()
        self.protocols = []

    def statement(self, ids, state, *, unordered=False):
        items = [self.operations[i] for i in ids if i in self.operations]
        self.consumed.update(i.endpoint_id for i in items)
        items = [i for i in items if i.active]
        if not items:
            return ()
        paths = {i.operation.site.expression_path: i for i in items}
        children = {i.endpoint_id: [] for i in items}
        parents = {}
        for path, item in paths.items():
            prefix = [p for p in paths if len(p) < len(path) and path[:len(p)] == p]
            parent = paths[max(prefix, key=len)] if prefix else paths.get(('store',)) if path == ('value',) else None
            if parent is not None:
                children[parent.endpoint_id].append(item.endpoint_id)
                parents[item.endpoint_id] = parent.endpoint_id
                state.add(item.endpoint_id, parent.endpoint_id, 'expression_value')
        roots = [i.endpoint_id for i in items if i.endpoint_id not in parents]
        entries = [i for i, c in children.items() if not c]
        state.issue(entries, roots, items[0].domain)
        for release, domain in state.releases:
            for item in items:
                decision = decide_dependency(IssueRelation(domain, item.domain))
                if decision.disposition == 'emit':
                    state.add(release, item.endpoint_id, 'synchronization',
                              conservative=decision.interpretation == 'conservative', reason='rendezvous release')

        def operation(identity, current, parallel):
            item = self.operations[identity]
            site = item.operation.site
            current.memory(item.reads, item.writes)
            current.assumptions.extend(item.assumptions)
            current.diagnostics.extend(item.diagnostics)
            special = apply_protocol(item, current, self.protocols, unordered=parallel)
            known = site.kind != 'call' or site.name in TILE_FAMILIES or site.name in CALL_DESCRIPTIONS or pure_value_call(site.name)
            description = CALL_DESCRIPTIONS.get(site.name)
            if description is not None and description.category == 'external':
                known = False
            if not known and not special:
                current.diagnostics.append((identity, 'operation_effects_uninterpreted'))
                current.unknown.append(identity)
            if site.name in _SYNC_CALLS and not special:
                current.diagnostics.append((identity, 'explicit_synchronization_uninterpreted'))
                current.pending.append((identity, site.name, 'transfer_unresolved'))
            if (item.reads or item.writes) and (site.kind in ('load', 'store') or
                    site.name == 'tl.tileop.fill' or protocol(item)[0] == 'implicit_copy'):
                current.ordinary_memory.append((identity, item.domain))

        def evaluate(identity, current, parallel=False):
            siblings = children[identity]
            if len(siblings) == 1:
                evaluate(siblings[0], current, parallel)
            elif siblings:
                branches = [current.clone() for _ in siblings]
                for child, branch in zip(siblings, branches):
                    evaluate(child, branch, True)
                current.join(branches, reason='expression_operands', base=current.clone())
                self.operand_conflicts(siblings, current, children)
            operation(identity, current, parallel)
        if len(roots) == 1:
            evaluate(roots[0], state, unordered)
        else:
            branches = [state.clone() for _ in roots]
            for identity, branch in zip(roots, branches):
                evaluate(identity, branch, True)
            state.join(branches, reason='expression_roots', base=state.clone())
            self.operand_conflicts(roots, state, children)
        return tuple(roots)

    def roots(self, ids):
        paths = {self.operations[i].operation.site.expression_path: i
                 for i in ids if i in self.operations and self.operations[i].active}
        return tuple(i for path, i in paths.items() if not any(
            len(p) < len(path) and path[:len(p)] == p for p in paths)
            and not (path == ('value',) and ('store',) in paths))

    def subtree_ids(self, node):
        return tuple(i for i in (*node.operations, *(i for _, c in node.children for i in self.subtree_ids(c)))
                     if i in self.operations and self.operations[i].active)

    def control(self, sources, targets, state, kind='control_value'):
        for source in sources:
            for target in targets:
                state.add(source, target, kind, reason='captured expression controls region entry')

    def operand_conflicts(self, roots, state, children):
        from ..access_regions.geometry import intersect_regions
        def effects(identity):
            item = self.operations[identity]
            return (*item.reads, *item.writes, *(e for c in children[identity] for e in effects(c)))
        groups = [effects(r) for r in roots]
        for n, group in enumerate(groups):
            for other in groups[n+1:]:
                for a in group:
                    for b in other:
                        if (a.mode == 'write' or b.mode == 'write') and intersect_regions(
                                a.region, b.region, equal_symbols=state.equal_symbols).status != 'empty':
                            state.diagnostics.append((a.endpoint, b.endpoint, 'unordered_operand_effect_conflict'))

    def visit(self, node, state):
        if node.kind in ('serial_loop', 'pipeline_loop', 'deferred_region', 'excluded'):
            raise ValueError('segment contains a structural boundary')
        local_roots = self.statement(node.operations, state)
        if node.kind in ('participant_group', 'guarded_group'):
            base = state.clone()
            branches = [state.clone() for _ in node.children]
            for (_, child), branch in zip(node.children, branches):
                self.visit(child, branch)
            state.join(branches, reason=node.kind, base=state.clone())
            if node.kind == 'participant_group':
                boundaries = [replace(b.local_effects(),
                    incoming_reads=tuple(e for e in b.incoming if e not in base.incoming),
                    outgoing_writes=tuple(e for e in b.writes if e not in base.writes)) for b in branches]
                state.unordered_boundaries(boundaries, 'participant_branch_effect_direction_unresolved')
            self.control(local_roots, tuple(i for _, child in node.children for i in self.subtree_ids(child)), state)
        else:
            condition_roots = ()
            for _, child in node.children:
                self.visit(child, state)
            for role, child in node.children:
                if role == 'condition':
                    condition_roots = self.roots(self.subtree_ids(child))
                elif role == 'domains':
                    self.control(condition_roots, self.subtree_ids(child), state)

    def analyze(self, segment):
        state = SegmentState(self.facts.equal_symbols)
        for _, node in segment.body:
            self.visit(node, state)
        return self.result(segment.segment_id, 'segment', segment.instance_ids, state)

    def evaluate_local(self, owner, instance_ids, placement):
        state = SegmentState(self.facts.equal_symbols)
        self.statement(instance_ids, state)
        return self.result(owner, 'evaluation', instance_ids, state, placement)

    def result(self, identity, kind, instance_ids, state, placement='segment_body'):
        ids = set(instance_ids)
        state.relations.extend(e for e in self.facts.scalar_relations if e.source in ids and e.target in ids)
        state.diagnostics.extend(d for d in self.facts.diagnostics if d[0] in ids)
        endpoints = []
        for endpoint_id in instance_ids:
            item = self.operations[endpoint_id]
            instance, operation = item.instance, item.operation
            source_id = getattr(instance, 'source_operation_id', endpoint_id)
            issuer = getattr(operation, 'issuer', None)
            endpoints.append(OperationEndpoint(endpoint_id, source_id, getattr(operation.site, 'source', ''),
                operation.site.expression_path, getattr(issuer, 'issuer_ref', None), item.domain,
                item.active, source_id, getattr(instance, 'bindings', ()),
                getattr(instance, 'cost_weight', (1, 1)), getattr(instance, 'aggregation_ref', None)))
        return SegmentResult(identity, kind, instance_ids, tuple(endpoints),
            tuple(unique(state.relations)), tuple(unique(state.diagnostics)), tuple(unique(state.assumptions)),
            tuple(r for r in self.protocols if r[0] in ids), tuple(unique(state.unknown)), placement)


def analyze_segment(segment, facts):
    return SegmentAnalyzer(facts).analyze(segment)
