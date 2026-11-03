"""Independent B driver over A chains; no cycle axis, expansion or C partitioning."""
from types import MappingProxyType

from .contracts import ChainAnalysis, ChainResult, Boundary
from .projection import project_chain_accesses
from .interpreter import OperationInterpreter, _State, _scalar_relations, expression_tree
from .state import EventEdges
from .protocols import analyze_protocols


class ChainAnalyzer(OperationInterpreter):
    def __init__(self, layout, projection):
        self.layout, self.projection = layout, projection
        self.execution = layout.pipeline_output.execution
        self.operations = {i.endpoint.endpoint_id: i for i in projection.operations}
        self.conditions = {f.instance_id: f for f in self.execution.conditional_values}
        self.edges = EventEdges()
        self.diagnostics = {(i.endpoint.endpoint_id, r) for i in projection.operations for r in i.pending_findings}
        self.source_findings = {(i.endpoint.endpoint_id, r) for i in projection.operations for r in i.findings}
        self.sync_records, self.collectives, self.protocols = [], [], []
        self.consumed, self.coverage, self.flows = set(), {}, {}
        self.boundaries, self.groups, self.results, self.frontiers = {}, {}, {}, {}
        self.owner_chain, self.position, self.route, self.component = {}, 0, (), ''
        self.assumptions, self.scalar_references = [], []
        self.local_controls = {}

    def state(self):
        return _State(self.edges, self.projection.equal_symbols)

    def visit(self, node, state, optional=False, conditional=False, allowed=None):
        if node.kind in ('excluded', 'deferred_region'):
            return
        if node.kind in ('serial_loop', 'pipeline_loop'):
            raise ValueError('B operation subtree contains an uncompressed temporal loop')
        ids = tuple(i for i in node.operations if allowed is None or i in allowed)
        if ids:
            from dataclasses import replace
            local = replace(node, operations=ids)
            self.mark(ids)
            self.statement(local, state, optional, conditional)
        initial_ids = set(self.flows)
        if node.kind in ('participant_group', 'guarded_group'):
            branches, owned = [], []
            for ordinal, (_, child) in enumerate(node.children):
                before = set(self.flows)
                branch = state.fork()
                old = self.route; self.route = (*old, (node.node_id, ordinal))
                self.visit(child, branch, True, conditional or node.kind == 'guarded_group', allowed)
                self.route = old; branches.append(branch)
                owned.append(set(self.flows) - before)
            if branches:
                state.join(branches)
            if node.kind == 'guarded_group':
                self.assumptions.append((node.node_id, 'possible_exit_union'))
            else:
                self.participant_conflicts(owned)
            self.control(self.roots(ids), set(self.flows) - initial_ids)
        else:
            conditions = ()
            for role, child in node.children:
                before = set(self.flows)
                self.visit(child, state, optional, conditional, allowed)
                added = set(self.flows) - before
                if role == 'condition':
                    conditions = self.roots(tuple(added))
                elif role == 'domains':
                    self.control(conditions, added)

    def roots(self, ids):
        items = [self.operations[i] for i in ids if i in self.operations and self.operations[i].active]
        if not items:
            return ()
        _, parents = expression_tree(items)
        return tuple(i.endpoint.endpoint_id for i in items if i.endpoint.endpoint_id not in parents)

    def control(self, sources, targets):
        for source in sources:
            for target in targets:
                if source not in self.coverage.get(target, {}):
                    self.edges.add(source, target, kind='control_value', evidence='captured condition controls child execution')

    def participant_conflicts(self, branch_ids):
        from ...access_regions.geometry import intersect_regions
        effects = []
        for identities in branch_ids:
            table = {}
            for identity in identities:
                op = self.operations[identity]
                if op.active and not op.domain.empty:
                    for mode, uses in (('read', op.reads), ('write', op.writes)):
                        for use in uses:
                            table.setdefault(use.region.storage, []).append((identity,mode,use))
            effects.append(table)
        for n, left in enumerate(effects):
            for right in effects[n+1:]:
                for storage, records in left.items():
                    candidates = ([e for values in right.values() for e in values] if storage is None
                                  else [*right.get(storage,()), *right.get(None,())])
                    for a_id, a_mode, a in records:
                        for b_id, b_mode, b in candidates:
                            if 'write' in (a_mode,b_mode) and intersect_regions(a.region,b.region,
                                    equal_symbols=self.projection.equal_symbols).status != 'empty':
                                self.diagnostics.add((a_id,b_id,'participant_effect_direction_unresolved'))

    def mark(self, ids):
        for identity in ids:
            if identity in self.flows:
                raise ValueError('B instance visited twice: ' + identity)
            self.flows[identity] = (self.component, self.position, self.route)
            self.position += 1
            self.consumed.add(identity)

    def flush(self, state, *, closed=False):
        result = analyze_protocols(tuple(state.events), entry_state=state.entry_state, closed=closed)
        self.edges.extend(result.relations)
        self.diagnostics.update(result.diagnostics)
        self.protocols.append(dict(entry=state.entry_state, closed=closed,
            endpoints=tuple(e.endpoint for e in state.events), result=result))
        self.source_findings.update((target, reason) for _, target, reason in state.memory.snapshot().findings)
        return result

    def hard_boundary(self, item, chain_id, state):
        self.flush(state, closed=True)
        identity = item.item_id
        self.coverage[identity] = dict(state.completed)
        incoming = tuple(sorted(state.seen | state.anchors))
        for source in incoming:
            self.edges.add(source, identity, kind='hard_boundary', evidence='P3 completion separator')
        loop = self.layout.loops[item.target_ref]
        self.boundaries[identity] = Boundary(identity, chain_id, item.item_id, item.target_ref,
                                             incoming, state.entry_state, loop.boundary)
        self.assumptions.append((identity, 'P3_loop_completion_separator'))
        new = self.state()
        new.anchors, new.seen = {identity}, {identity}
        new.completed = {k: (*v, identity) for k, v in state.completed.items()}
        new.completed.update({k: (identity,) for k in state.seen if k not in new.completed})
        new.entry_state = 'drained_by_P3_boundary'
        return new

    def chain(self, ref, state, optional=False, conditional=False):
        if ref in self.results:
            raise ValueError('chain analyzed twice: ' + ref)
        chain = self.layout.chains[ref]
        self.results[ref] = None
        ids, barriers = [], []
        for item in chain.items:
            contexts = [self.layout.contexts[c] for c in item.context_refs]
            controls = tuple(i for c in contexts if c.role != 'condition'
                             for i in self.local_controls.get(c.source_node_id, ()))
            if item.kind == 'operations':
                ids.extend(item.instance_ids)
                self.owner_chain.update({i: ref for i in item.instance_ids})
                # Local evaluations/headers are not permission to visit children.
                if item.placement in ('loop_header', 'local_evaluation'):
                    from dataclasses import replace
                    node = replace(item.source_node, kind='sequence', children=(), operations=item.instance_ids)
                else:
                    node = item.source_node
                inherited_optional = optional or any(c.source_kind in ('participant_group','guarded_group') for c in contexts)
                inherited_conditional = conditional or any(c.source_kind == 'guarded_group' for c in contexts)
                self.visit(node, state, inherited_optional, inherited_conditional, allowed=set(item.instance_ids))
                self.control(controls, item.instance_ids)
                if item.placement == 'local_evaluation':
                    self.local_controls[item.source_node_id] = self.roots(item.instance_ids)
                for context in contexts:
                    if context.role == 'condition':
                        self.local_controls[context.source_node_id] = self.roots(item.instance_ids)
            elif item.kind == 'loop_boundary':
                barriers.append(item.item_id); self.owner_chain[item.item_id] = ref
                state = self.hard_boundary(item, ref, state)
                self.control(controls, (item.item_id,))
            elif item.kind == 'group_boundary':
                group = self.layout.groups[item.target_ref]
                branches, owned = [], []
                for variant in group.variants:
                    before = set(self.flows)
                    old = self.route; self.route = (*old, (group.group_id, variant.ordinal))
                    branches.append(self.chain(variant.chain_ref, state.fork(), True,
                        conditional or group.composition == 'guarded_alternatives'))
                    self.route = old
                    owned.append(set(self.flows) - before)
                if branches:
                    state.join(branches)
                if group.composition == 'unordered_participant_variants':
                    self.participant_conflicts(owned)
                self.groups[group.group_id] = dict(parent_chain=ref, item_id=item.item_id,
                    composition=group.composition, variants=group.variants,
                    entry='fork_parent_state', exit='merge_variant_states', hard_boundary=False)
            elif item.kind == 'deferred':
                pass  # A preserves the inventory; report it separately from B findings.
            elif item.kind != 'inactive':
                raise ValueError('unknown A item kind: ' + item.kind)
        self.results[ref] = ChainResult(ref, tuple(i.item_id for i in chain.items), tuple(ids), tuple(barriers))
        self.frontiers[ref] = dict(completion=tuple(sorted(state.seen | state.anchors)),
            anchors=tuple(sorted(state.anchors)), protocol_entry=state.entry_state)
        return state

    def scalar_edges(self):
        edges, inputs, diagnostics = EventEdges(), [], set()
        _scalar_relations(self.execution, None, self.operations, edges, inputs, diagnostics)
        self.scalar_references.extend(inputs); self.diagnostics.update(diagnostics)
        for edge in edges.snapshot():
            source, target = self.flows.get(edge.source), self.flows.get(edge.target)
            owner = dict(source=edge.source, target=edge.target,
                source_chain=self.owner_chain.get(edge.source), target_chain=self.owner_chain.get(edge.target))
            compatible = (source and target and source[0] == target[0] and source[1] < target[1]
                and all(dict(target[2]).get(k, v) == v for k, v in source[2]))
            if not compatible:
                self.scalar_references.append(dict(owner, status='unresolved_structural_order'))
                self.diagnostics.add((edge.target, 'scalar_structural_order_unresolved'))
            elif edge.source in self.coverage.get(edge.target, {}):
                self.scalar_references.append(dict(owner, status='covered_by_hard_boundary',
                    boundaries=self.coverage[edge.target][edge.source]))
            else:
                self.edges.extend((edge,))
                self.scalar_references.append(dict(owner, status='explicit_value_dependency'))

    def run(self):
        self.component = self.layout.root_chain
        final = self.chain(self.layout.root_chain, self.state())
        self.flush(final)
        # Group variants are visited with their parent's state. Outer-loop bodies
        # are independent invocation domains; opaque P2 bodies are never visited.
        for loop in self.layout.loops.values():
            if loop.body_chain:
                self.component, self.route = loop.body_chain, ()
                self.local_controls = {}
                self.flush(self.chain(loop.body_chain, self.state()))
        self.scalar_edges()
        required = {o.instance_id for o in self.layout.ownership if o.placement not in ('p2_body','deferred','inactive')}
        if self.consumed != required or set(self.results) != set(self.layout.chains):
            raise ValueError('B consumption differs from A ownership')
        from dataclasses import replace
        deps = self.edges.snapshot()
        results = {ref: replace(value,
            dependencies=tuple(e for e in deps if self.owner_chain.get(e.target) == ref),
            diagnostics=tuple(sorted(d for d in self.diagnostics if self.owner_chain.get(d[0]) == ref)))
            for ref, value in self.results.items()}
        return ChainAnalysis(self.layout, MappingProxyType(results), tuple(self.operations.values()),
            MappingProxyType(self.boundaries), MappingProxyType(self.groups), deps,
            tuple(sorted(self.consumed)), tuple(sorted(self.diagnostics)), tuple(self.assumptions),
            tuple(sorted(self.source_findings)), tuple(self.protocols), tuple(self.collectives),
            tuple(self.scalar_references), MappingProxyType(self.frontiers), tuple(self.sync_records))


def analyze_chains(layout, *, projection=None):
    from ..reduction_contracts import ReductionPlan
    if not isinstance(layout, ReductionPlan):
        raise TypeError('P3-B requires ReductionPlan from new A')
    return ChainAnalyzer(layout, project_chain_accesses(layout) if projection is None else projection).run()
