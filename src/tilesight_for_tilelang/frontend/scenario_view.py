"""One S4 model view, with scoped structural replay and immutable evidence.

Only structure products are replayed. Queries never survive a graph revision.
Any change inside a loop invalidates that entire loop, including its headers.
"""
from dataclasses import fields, is_dataclass, replace

from .context import ContextBuilder, refresh_axis_facts
from .extraction import key


def clone(value):
    """Copy Python-owned state, retaining immutable native expressions."""
    if is_dataclass(value):
        return replace(value, **{f.name: clone(getattr(value, f.name)) for f in fields(value)})
    if isinstance(value, dict):
        return {k: clone(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(clone(v) for v in value)
    return value


def identity(value):
    """Exact semantic identity; never compare printed expressions."""
    if is_dataclass(value):
        return (type(value).__name__, tuple((f.name, identity(getattr(value, f.name)))
                for f in fields(value) if f.name not in ('revision', 'definition_view_revision')))
    if isinstance(value, dict):
        return tuple(sorted((k, identity(v)) for k, v in value.items()))
    if isinstance(value, (tuple, list)):
        return tuple(identity(v) for v in value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if type(value).__name__ in ('IntImm', 'StringImm'):
        # Builders create fresh literal wrappers (e.g. a thread axis lower=0).
        # Exact typed literal value is identity; no symbolic equivalence search.
        return (type(value).__name__, str(getattr(value, 'dtype', '')), value.value)
    return key(value)


CHOICE_FIELDS = ('model_predicate_ref', 'modeled_condition_terms', 'ignored_condition_terms',
                 'participant_selection_bindings', 'extent_model', 'cluster_dims')


class ScenarioView:
    def __init__(self, module):
        self.m = module
        self.states, self.checkpoints, self.context_slots = {}, {}, {}
        self.archive = dict(contexts={}, definitions={}, expressions={})
        self.stats = dict(refreshes=0, visited_nodes=0, replayed_nodes=0,
                          reused_contexts=0, loop_invalidations=0)

    def snapshot(self):
        # Axis dictionaries and loop headers are mutable during construction.
        # A selection must retain the evidence as it was when selected.
        revision = str(self.m.model_revision)
        if revision not in self.m.selection_snapshots:
            self.m.selection_snapshots[revision] = dict(
                contexts=clone(self.m.contexts), definitions=clone(self.m.definitions))

    def state(self, node):
        return identity((node.selected_edge, node.selection, node.entry_attachments,
                         node.ws_scope, node.children, node.expr_refs,
                         {k: node.attributes.get(k) for k in CHOICE_FIELDS}))

    def refresh(self):
        m = self.m
        states = {r: self.state(n) for r, n in m.nodes.items()}
        changed = {r for r in states if states[r] != self.states.get(r)}
        invalid, loops = set(changed), set()
        for ref in changed:
            node = m.nodes[ref]
            while node is not None:
                invalid.add(node.node_id)
                if node.kind in ('loop', 'while'):
                    loops.add(node.node_id)
                node = m.nodes.get(node.parent_ref)
        loop_nodes = set()
        pending = list(loops)
        while pending:
            ref = pending.pop()
            if ref in loop_nodes:
                continue
            loop_nodes.add(ref)
            pending.extend(c for _, c in m.nodes[ref].children)
        invalid.update(loop_nodes)
        m.model_revision += 1
        m.contexts, m.definitions, m.expression_contexts = {}, {}, {}
        # Protocol witnesses refer to a particular graph revision.
        m.publication_evidence = ()
        for op in m.operations.values():
            op.active = False
        def activate(ref):
            node = m.nodes[ref]
            for oid in node.operation_refs:
                m.operations[oid].active = True
            for edge, child in node.children:
                if node.kind != 'branch' or not node.selected_edge or edge == node.selected_edge:
                    activate(child)
        activate(m.root_ref)
        builder = ScenarioContextBuilder(m, self, invalid, loop_nodes)
        builder.query.session.begin_construction()
        root = builder.context(None, m.root_ref)
        builder.visit(m.root_ref, root)
        builder.query.invalidate(sealed=True)
        builder.participant_cache.clear()
        m.expression_contexts = dict(builder.expression_contexts)
        refresh_axis_facts(m, builder.query)
        # Freeze only after all backedges and axis facts are closed.
        self.archive = dict(contexts=clone(m.contexts), definitions=clone(m.definitions),
                            expressions=dict(m.expression_contexts),
                            nodes={r: (n.entry_context_ref, n.exit_context_ref) for r, n in m.nodes.items()},
                            operations={r: (o.execution_context_ref, tuple(p.definition_refs for p in o.operands))
                                        for r, o in m.operations.items() if o.active})
        self.checkpoints = builder.checkpoints
        self.context_slots = builder.slots
        self.states = states
        self.stats['refreshes'] += 1
        self.stats['loop_invalidations'] += len(loops)
        for name in ('visited_nodes', 'replayed_nodes', 'reused_contexts'):
            self.stats[name] += builder.stats[name]


class ScenarioContextBuilder(ContextBuilder):
    def __init__(self, module, view, invalid, loop_nodes):
        super().__init__(module, materialize_operations=False)
        self.view, self.invalid, self.loop_nodes = view, invalid, loop_nodes
        self.stack = []
        self.slots, self.checkpoints = {}, {}
        self.context_log, self.definition_log, self.expression_log = [], [], []
        self.stats = dict(visited_nodes=0, replayed_nodes=0, reused_contexts=0)

    def rebase_context(self, ctx):
        return replace(clone(ctx), revision=self.m.model_revision,
                       definition_view='model', definition_view_revision=self.m.model_revision)

    def rebase_definition(self, definition):
        result = clone(definition)
        if result.publication is not None:
            result.publication['revision'] = self.m.model_revision
        return result

    def context(self, parent, scope, **updates):
        frame = self.stack[-1] if self.stack else None
        slot = (frame[0], frame[1]) if frame else ('$root', 0)
        if frame:
            frame[1] += 1
        # Include the full incoming state, not just a location or storage name.
        token = identity((parent, scope, updates, self.m.coordinate_bindings))
        old = self.view.context_slots.get(slot)
        ctx = None
        if scope not in self.loop_nodes and old is not None and old[0] == token:
            candidate = self.view.archive['contexts'].get(old[1])
            if candidate is not None:
                # All reaching definitions must already belong to this prefix.
                refs = (*candidate.memory_env.values(), *candidate.lexical_env.values())
                if all(r in self.m.definitions for r in refs):
                    ctx = self.rebase_context(candidate)
                    self.m.contexts[ctx.context_id] = ctx
                    self.stats['reused_contexts'] += 1
        if ctx is None:
            ctx = super().context(parent, scope, **updates)
        self.slots[slot] = (token, ctx.context_id)
        self.context_log.append(ctx.context_id)
        return ctx

    def define(self, symbol, kind, ctx, **kw):
        ref = super().define(symbol, kind, ctx, **kw)
        self.definition_log.append(ref)
        return ref

    def expression(self, ref, ctx):
        super().expression(ref, ctx)
        # Includes all recursively assigned children and Let contexts.
        self.expression_log.append(ref)

    def can_replay(self, cp):
        contexts, definitions = self.view.archive['contexts'], self.view.archive['definitions']
        cids = set(cp['contexts']) | self.m.contexts.keys()
        dids = set(cp['definitions']) | self.m.definitions.keys()
        for ref in cp['contexts']:
            c = contexts[ref]
            if c.parent_ref and c.parent_ref not in cids:
                return False
            if any(d not in dids for d in (*c.memory_env.values(), *c.lexical_env.values())):
                return False
            if any(origin not in cids for _, origin in c.condition_origins):
                return False
            for axis in c.axes:
                for name in ('lower', 'extent', 'source_extent'):
                    fact = axis.get(name)
                    if fact is not None and fact.context_ref and fact.context_ref not in cids:
                        return False
        for ref in cp['definitions']:
            d = definitions[ref]
            if d.context_ref not in cids or any(r and r not in dids for r in (
                    *d.input_refs, *(v for _, v in d.alternatives))):
                return False
            if d.publication and (d.publication.get('source_context_ref') not in cids
                                  or d.publication.get('source_version') not in dids):
                return False
        for ref in cp['nodes']:
            if any(r and r not in cids for r in self.view.archive['nodes'][ref]):
                return False
            for oid in self.m.nodes[ref].operation_refs:
                projection = self.view.archive['operations'].get(oid)
                if projection is None:
                    return False
                context, operands = projection
                if context not in cids or any(r not in dids for refs in operands for r in refs):
                    return False
        return all(self.view.archive['expressions'][r] in cids for r in cp['expressions'])

    def replay(self, ref, cp):
        for cid in cp['contexts']:
            self.m.contexts[cid] = self.rebase_context(self.view.archive['contexts'][cid])
        for did in cp['definitions']:
            self.m.definitions[did] = self.rebase_definition(self.view.archive['definitions'][did])
        for eid in cp['expressions']:
            self.expression_contexts[eid] = self.view.archive['expressions'][eid]
        self.context_log.extend(cp['contexts'])
        self.definition_log.extend(cp['definitions'])
        self.expression_log.extend(cp['expressions'])
        for node_ref in cp['nodes']:
            self.checkpoints[node_ref] = self.view.checkpoints[node_ref]
            node = self.m.nodes[node_ref]
            node.entry_context_ref, node.exit_context_ref = self.view.archive['nodes'][node_ref]
            for oid in node.operation_refs:
                op = self.m.operations[oid]
                op.execution_context_ref, operands = self.view.archive['operations'][oid]
                for operand, refs in zip(op.operands, operands):
                    operand.definition_refs = refs
        for slot in cp['slots']:
            self.slots[slot] = self.view.context_slots[slot]
        self.stats['replayed_nodes'] += len(cp['nodes'])
        # Replaying a closed loop may complete a definition previously queried
        # as pending while its enclosing scope was being constructed.
        self.query.invalidate()
        return self.m.contexts[self.m.nodes[ref].exit_context_ref]

    def visit(self, ref, parent):
        cp = self.view.checkpoints.get(ref)
        token = identity(parent)
        if ref not in self.invalid and cp is not None and cp['input'] == token and self.can_replay(cp):
            return self.replay(ref, cp)
        self.stats['visited_nodes'] += 1
        begin = (len(self.context_log), len(self.definition_log), len(self.expression_log))
        self.stack.append([ref, 0])
        result = super().visit(ref, parent)
        self.stack.pop()
        nodes = [ref]
        pending = [ref]
        while pending:
            n = self.m.nodes[pending.pop()]
            for edge, child in n.children:
                if n.kind != 'branch' or not n.selected_edge or edge == n.selected_edge:
                    nodes.append(child)
                    pending.append(child)
        # Model-only expressions are registered outside expression(). Include
        # their owning context as well as ordinary source expression visits.
        cids = tuple(dict.fromkeys(self.context_log[begin[0]:]))
        owned = set(cids)
        expressions = tuple(e for e, c in self.expression_contexts.items() if c in owned)
        self.checkpoints[ref] = dict(input=token, contexts=cids,
            definitions=tuple(dict.fromkeys(self.definition_log[begin[1]:])),
            expressions=expressions, nodes=tuple(nodes),
            slots=tuple(slot for slot in self.slots if slot[0] in set(nodes)))
        return result
