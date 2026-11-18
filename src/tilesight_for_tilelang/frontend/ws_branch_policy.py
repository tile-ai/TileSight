"""S4 WS eligibility, sharing expression proofs and model choices with S4.

Protect protocol control and transitive address/count uses. Pure numerical
branches use the ordinary first-branch model without representative rounds.
"""
from collections import Counter, defaultdict
from .predicate_roles import PredicateRoles


class WSBranchPolicy:
    def __init__(self, builder):
        self.b, self.m = builder, builder.m
        self.roles = PredicateRoles(builder.q, builder.attribution)
        self.protected = self.control_uses()

    def control_uses(self):
        m = self.m
        graph, seeds = defaultdict(set), set()
        direct = defaultdict(set)
        for ref, e in m.expressions.items():
            graph[ref].update(c for _, c in e.children)
            ctx = m.contexts.get(m.expression_contexts.get(ref))
            if e.symbol_ref and ctx and ctx.lexical_env.get(e.symbol_ref):
                graph[ref].add(ctx.lexical_env[e.symbol_ref])
        for ref, d in m.definitions.items():
            graph[ref].update(x for x in (d.rhs_ref, *d.input_refs) if x)
            for guards, source in d.alternatives:
                if source:
                    graph[ref].add(source)
                graph[ref].update(g for g, _ in guards)
            # A value written under a condition can later control a protocol,
            # even when no explicit merge node is needed by the source query.
            ctx = m.contexts.get(d.context_ref)
            if ctx:
                graph[ref].update(g for g, _ in ctx.effective_model_guards + ctx.local_guards)

        def geometry(ref):
            e = m.expressions[ref]
            if e.opcode == 'BufferLoad':
                # A tile/pointer argument demands its location, not the tensor
                # contents written there by an earlier numerical operation.
                seeds.update(c for _, c in e.children)
            elif str(e.dtype) == 'handle':
                for _, child in e.children:
                    geometry(child)
            else:
                seeds.add(ref)

        for op in m.operations.values():
            if not op.active:
                continue
            s = op.semantics
            protocol = bool(s.get('protocol') or s['kind'] == 'synchronization'
                            or s.get('implicit_state'))
            unknown = s['kind'] == 'unknown' or s.get('memory_effects_unresolved')
            for operand in op.operands:
                if s['opcode'] == 'buffer_load' and operand.role == 'address':
                    graph[operand.expr_ref].update(operand.definition_refs)
                if operand.role in ('address', 'resource'):
                    geometry(operand.expr_ref)
                elif protocol or '/annotation/' in operand.expr_ref:
                    seeds.add(operand.expr_ref)
            if protocol or unknown:
                n = m.nodes[op.owner_node_ref]
                while n:
                    if n.kind == 'branch':
                        direct[n.expr_refs['predicate']].add(op.instance_id)
                    n = m.nodes.get(n.parent_ref)
        for n in m.nodes.values():
            if n.kind in ('loop', 'while'):
                seeds.update(n.expr_refs.values())
        seen, pending = set(seeds), list(seeds)
        while pending:
            for ref in graph.get(pending.pop(), ()):
                if ref not in seen:
                    seen.add(ref); pending.append(ref)
        return {n.node_id: dict(reason='controls_protocol_operation' if direct[n.expr_refs['predicate']]
                               else 'value_used_by_address_or_loop_or_protocol',
                               consumer_refs=tuple(sorted(direct[n.expr_refs['predicate']])))
                for n in m.nodes.values() if n.kind == 'branch' and
                (n.expr_refs['predicate'] in seen or direct[n.expr_refs['predicate']])}

    def note(self, n, policy, **details):
        n.attributes['ws_branch_policy'] = dict(policy=policy,
            condition_ref=n.expr_refs['predicate'], source_node_ref=n.node_id,
            input_context_ref=n.entry_context_ref, input_revision=self.m.model_revision, **details)

    def choose(self, n):
        from .scenarios import literal
        ctx = self.m.contexts[n.entry_context_ref]
        ref = n.expr_refs['predicate']
        if n.attributes.get('model_predicate_ref'):
            return False
        fact = self.b.q.resolve(ref, ctx, 'structure')
        value = literal(fact.value) if fact.state == 'known' else None
        if value is not None:
            self.note(n, 'proved')
            return self.b.record_selection(n, ctx, value, 'proved', {})
        classification = self.b.classify(n, ctx, fact)
        n.attributes.update(branch_classification=classification, s4_reason=None)
        if n.node_id in self.protected:
            n.attributes['branch_classification'] = 'protocol_guard'
            self.note(n, 'preserve_protocol', **self.protected[n.node_id])
            return False
        if self.roles.evidence(ref, ctx):
            n.attributes['predicate_role_evidence'] = self.roles.evidence(ref, ctx)
            self.note(n, 'modeled_first', reason='numerical_value_condition')
            return self.b.record_selection(n, ctx, 1, 'modeled_first', {})
        if self.b.select_conjuncts(n, ctx, ws=True):
            self.note(n, 'modeled_conjuncts', terms=n.attributes['modeled_condition_terms'])
            return True
        policy = {'participant_filter': 'preserve_participants',
                  'logical_mask': 'preserve_logical_domain',
                  'boundary_guard': 'preserve_periodic'}.get(classification, 'unclassified')
        self.note(n, policy, reason='not_a_proved_numerical_selection')
        return False


def statistics(module, reachable):
    rows = []
    for n in module.nodes.values():
        if n.kind != 'branch' or not n.ws_scope:
            continue
        row = dict(n.attributes.get('ws_branch_policy', {}))
        row.update(source_node_ref=n.node_id, condition_ref=n.expr_refs['predicate'],
                   reachable=reachable(n), selected_edge=n.selected_edge)
        row.setdefault('policy', 'proved' if n.selected_edge else 'unclassified')
        rows.append(row)
    return dict(schema='ws-branch-policy/v1', records=rows,
                counts=dict(Counter(r['policy'] for r in rows if r['reachable'])),
                inactive_count=sum(not r['reachable'] for r in rows))
