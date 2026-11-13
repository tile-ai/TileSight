"""S4 representative scenarios. Rebind through S3; never expand source loops."""
from copy import copy
from dataclasses import replace
from itertools import product
from .contracts import Fact, Expression
from .context import build_contexts, bind_attribution, bind_operation_facts
from .attribution import AttributionQuery
from .query import Query
from .input_values import symbols
from .extraction import key


def fork(source):
    m = copy(source)
    m.nodes = {r: replace(n, attributes=dict(n.attributes), children=list(n.children)) for r, n in source.nodes.items()}
    m.operations = {r: replace(o, operands=[replace(p) for p in o.operands]) for r, o in source.operations.items()}
    m.expressions = dict(source.expressions)
    m.stages, m.findings = dict(source.stages), list(source.findings)
    m.source_contexts, m.source_definitions = dict(source.contexts), dict(source.definitions)
    m.selections, m.scenarios, m.work_variations, m.definition_views = {}, {}, {}, {}
    m.coordinate_bindings = {}
    m.selection_snapshots = {}
    return m


def literal(value):
    return int(value) if type(value).__name__ in ('IntImm', 'int', 'bool') else None


class ScenarioBuilder:
    def __init__(self, source, budget=65536):
        self.m, self.budget = fork(source), budget
        self.defer_attribution = not any(n.ws_scope for n in source.nodes.values())
        self.q = Query(self.m)
        self.attribution = AttributionQuery(self.q)

    def rebind(self):
        m = self.m
        m.model_revision += 1
        m.contexts, m.definitions, m.expression_contexts = {}, {}, {}
        for o in m.operations.values():
            o.active = False
        def activate(ref):
            n = m.nodes[ref]
            for oid in n.operation_refs:
                m.operations[oid].active = True
            for edge, child in n.children:
                if n.kind != 'branch' or not n.selected_edge or edge == n.selected_edge:
                    activate(child)
        activate(m.root_ref)
        # S4 queries condition attribution on demand. Re-materializing every
        # operand's provenance after every selected factor is quadratic work;
        # no S4 decision consumes those published operand annotations.
        build_contexts(m, annotate_attribution=not self.defer_attribution,
                       materialize_operations=not self.defer_attribution)
        self.q = Query(m)
        self.attribution = AttributionQuery(self.q)
        def mark_empty(ref, inactive=False):
            n = m.nodes[ref]
            if n.kind == 'while':
                inactive |= bool(n.attributes.get('empty_iteration_domain'))
            if n.kind == 'loop' and n.entry_context_ref in m.contexts:
                extent = self.q.resolve(n.expr_refs['extent'], m.contexts[n.entry_context_ref], 'structure')
                empty = extent.state == 'known' and literal(extent.value) == 0
                n.attributes['empty_iteration_domain'] = empty
                inactive |= empty
            for oid in n.operation_refs:
                if inactive:
                    m.operations[oid].active = False
            for edge, child in n.children:
                mark_empty(child, inactive or (n.kind == 'branch' and n.selected_edge is not None and edge != n.selected_edge))
        mark_empty(m.root_ref)
        # Keep the source view immutable. Correspondences describe definitions
        # that survive; removed source merges must not be used in the model.
        def signature(d, contexts):
            return (d.symbol_ref, d.kind, contexts[d.context_ref].scope_ref, d.rhs_ref, d.address_ref)
        index = {}
        for did, d in m.definitions.items():
            index.setdefault(signature(d, m.contexts), []).append(did)
        mapping = {r: tuple(index.get(signature(d, m.source_contexts), ()))
                   for r, d in m.source_definitions.items()}
        m.definition_views = {'model': dict(revision=m.model_revision, source_to_model=mapping)}

    def substitute(self, fact, bindings, ctx=None):
        if fact.state != 'known' or not hasattr(fact.value, 'dtype'):
            return None
        mapping = {self.m.symbol_objects[s]: self.q.t.const(v, str(self.m.symbol_objects[s].dtype))
                   for s, v in bindings.items()}
        expr = self.q.t.stmt_functor.substitute(fact.value, mapping)
        return self.q.simplify(expr, ctx) if ctx else self.q.tvm.arith.Analyzer().simplify(expr)

    def select_cta(self):
        axes = {}
        for ctx in self.m.contexts.values():
            for a in ctx.axes:
                if a['kind'] == 'CTA':
                    axes[a['axis_id']] = a
        ordered = sorted(axes.values(), key=lambda a: a.get('tag', self.m.symbols[a['axis_id']]['name']), reverse=True)
        domains = []
        for a in ordered:
            lo, n = a['lower'], a['extent']
            if lo.state != 'known' or n.state != 'known' or literal(lo.value) is None or literal(n.value) is None:
                return {}, 'unresolved', 'cta_launch_domain_unresolved', axes
            if int(n.value) < 0:
                return {}, 'unresolved', 'cta_launch_domain_invalid', axes
            domains.append(range(int(lo.value), int(lo.value) + int(n.value)))
        predicates, extents = {}, {}
        for r, n in self.m.nodes.items():
            if n.entry_context_ref not in self.m.contexts:
                continue
            ctx = self.m.contexts[n.entry_context_ref]
            if n.kind == 'branch':
                f = self.q.resolve(n.expr_refs['predicate'], ctx, 'structure')
                predicates[r] = (f, ctx)
            if n.kind == 'loop':
                extents[r] = self.q.resolve(n.expr_refs['extent'], ctx, 'structure')
        def has_payload(ref, binding):
            n = self.m.nodes[ref]
            if n.kind == 'while' and n.attributes.get('empty_iteration_domain'):
                return False
            if n.kind == 'loop':
                extent = self.substitute(extents.get(ref, Fact()), binding)
                if literal(extent) is not None and int(extent) <= 0:
                    return False
            if n.kind == 'branch':
                selected = n.selected_edge
                uncertain = False
                if ref in predicates:
                    f, ctx = predicates[ref]
                    value = self.substitute(f, binding, ctx)
                    attribution = self.attribution.get(n.expr_refs['predicate'], ctx)
                    value_cta = set(attribution['value_axis_ids']) & axes.keys()
                    address_cta = set(attribution['address_axis_ids']) & axes.keys()
                    if literal(value) is None and (value_cta or address_cta):
                        value = self.selection_query(n.expr_refs['predicate'], ctx, binding)
                        # Exact input values can exclude an inactive CTA. An
                        # unknown tensor value indexed by bx is not a launch
                        # restriction; S4 handles that numerical branch later.
                        uncertain = value is None and bool(value_cta)
                    if literal(value) is None and not n.ws_scope:
                        # A false CTA conjunct excludes this arm even when a
                        # sibling data/loop/thread predicate is unknown. Do not
                        # turn an OR into simultaneous restrictions.
                        uncertain = False
                        terms = self.q.condition_terms(n.expr_refs['predicate'], ctx)
                        for term, polarity in terms:
                            tf = self.q.resolve(term, ctx, 'structure')
                            tv = self.selection_query(term, ctx, binding)
                            ta = self.attribution.get(term, ctx)
                            if tv is not None and bool(tv) != polarity:
                                value = self.q.t.const(False, 'bool')
                                uncertain = False
                                break
                            if tv is None and set(ta['value_axis_ids']) & axes.keys():
                                from .predicate_roles import PredicateRoles
                                uncertain |= not bool(PredicateRoles(self.q, self.attribution).evidence(term, ctx))
                    if literal(value) is not None:
                        selected = 'then' if bool(int(value)) else 'else'
                children = [has_payload(child, binding) for edge, child in n.children if not selected or edge == selected]
                if uncertain and any(v is not False for v in children):
                    return None
                return True if any(v is True for v in children) else None if any(v is None for v in children) else False
            if n.kind in ('store', 'evaluate') and any(
                    self.m.operations[o].semantics['kind'] not in ('address', 'control', 'synchronization') for o in n.operation_refs):
                return True
            children = [has_payload(child, binding) for _, child in n.children]
            return True if any(v is True for v in children) else None if any(v is None for v in children) else False
        for index, point in enumerate(product(*domains)):
            if index >= self.budget:
                return {}, 'unresolved', 'cta_selection_budget_exceeded', axes
            binding = {a['axis_id']: v for a, v in zip(ordered, point)}
            feasible = has_payload(self.m.root_ref, binding)
            if feasible is None:
                return {}, 'unresolved', 'cta_path_feasibility_unresolved', axes
            if feasible:
                return binding, 'selected', None, axes
        return {}, 'inactive', 'no_active_cta_in_launch', axes

    def representative(self, ctx, needed):
        """First legal tuple, used only for selection, not actual coordinates."""
        axis_by_id = {a['axis_id']: a for a in ctx.axes}
        keys = {key(self.m.symbol_objects[s]): s for s in axis_by_id}
        def used(expr):
            return {keys[k] for k in symbols(self.q, expr) if k in keys} if hasattr(expr, 'dtype') else set()
        guard_candidates = [(g, used(g)) for g in ctx.condition_facts]
        for ref, polarity in ctx.effective_model_guards:
            origin = self.m.contexts[self.m.expression_contexts.get(ref, ctx.context_id)]
            f = self.q.resolve(ref, origin, 'structure')
            attr = self.attribution.get(ref, origin)
            # The enclosing path is the query's premise, not another numerical
            # kernel to execute. Only established structural constraints bound
            # the representative tuple. Unknown activation stays on the source
            # context; it must not block a separate `round == 3` query.
            if f.state != 'known':
                continue
            relevant = set(attr['value_axis_ids']) & axis_by_id.keys()
            guard_candidates.append((f.value if f.state == 'known' and polarity else
                self.q.t.Not(f.value) if f.state == 'known' else None, relevant))
        # Close over domain dependencies and connected structural guards. An
        # unrelated unknown loop does not prevent choosing this branch's axes.
        needed = set(needed) & axis_by_id.keys()
        while True:
            before = set(needed)
            for s in tuple(needed):
                for field in ('lower', 'extent'):
                    needed.update(used(axis_by_id[s][field].value))
            for _, coordinates in guard_candidates:
                if needed & coordinates:
                    needed.update(coordinates)
            if needed == before:
                break
        guard_values = [g for g, coordinates in guard_candidates
                        if coordinates & needed or (not coordinates and literal(g) == 0)]
        if any(g is None for g in guard_values):
            return None
        axes = [a for a in ctx.axes if a['kind'] == 'temporal_loop' and a['axis_id'] in needed]
        visits = 0
        def search(depth, binding):
            nonlocal visits
            visits += 1
            if visits > self.budget:
                return None
            for guard in guard_values:
                v = self.substitute(Fact.known(guard), binding | self.m.coordinate_bindings)
                if literal(v) == 0:
                    return None
            if depth == len(axes):
                constraints = [self.substitute(Fact.known(g), binding | self.m.coordinate_bindings)
                               for g in guard_values]
                used = set().union(*(symbols(self.q, g) for g in constraints))
                remaining = [a for a in ctx.axes if key(self.m.symbol_objects[a['axis_id']]) in used]
                if used - {key(self.m.symbol_objects[a['axis_id']]) for a in remaining}:
                    return None
                domains = []
                for a in remaining:
                    lo = self.substitute(a['lower'], binding | self.m.coordinate_bindings)
                    n = self.substitute(a['extent'], binding | self.m.coordinate_bindings)
                    if literal(lo) is None or literal(n) is None or int(n) < 0:
                        return None
                    domains.append(range(int(lo), int(lo) + int(n)))
                for point in product(*domains):
                    visits += 1
                    if visits > self.budget:
                        return None
                    extra = {a['axis_id']: v for a, v in zip(remaining, point)}
                    if all(literal(self.substitute(Fact.known(g), extra)) not in (None, 0) for g in constraints):
                        return binding
                return None
            a = axes[depth]
            lo = self.substitute(a['lower'], binding | self.m.coordinate_bindings)
            n = self.substitute(a['extent'], binding | self.m.coordinate_bindings)
            if literal(lo) is None or literal(n) is None or int(n) <= 0:
                return None
            for value in range(int(lo), int(lo) + int(n)):
                result = search(depth + 1, binding | {a['axis_id']: value})
                if result is not None:
                    return result
                if visits > self.budget:
                    break
            return None
        return search(0, {})

    def classify(self, n, ctx, fact):
        attr = self.attribution.get(n.expr_refs['predicate'], ctx)
        used = set(attr['value_axis_ids'])
        kinds = {a['kind'] for a in ctx.axes if a['axis_id'] in used}
        n.attributes['predicate_attribution'] = attr
        n.attributes.pop('potential_periodic_selector', None)
        if not n.ws_scope:
            from .predicate_roles import PredicateRoles
            evidence = PredicateRoles(self.q, self.attribution).evidence(n.expr_refs['predicate'], ctx)
            n.attributes['predicate_role_evidence'] = evidence
            if evidence:
                return 'numerical_candidate'
        if 'physical_thread' in kinds:
            return 'participant_filter'
        if 'logical_element' in kinds:
            return 'logical_mask'
        if n.ws_scope:
            return 'boundary_guard' if 'temporal_loop' in kinds else 'protocol_guard'
        temporal = {a['axis_id'] for a in ctx.axes if a['kind'] == 'temporal_loop'}
        if temporal & set(attr['periodic_value_axis_ids']):
            # Without access-variant evidence a modulo predicate is not a
            # confirmed buffer selector. Preserve it, don't pick one slot.
            n.attributes['potential_periodic_selector'] = True
            return 'unsupported_topology'
        if not attr['complete']:
            return 'unsupported_topology'
        if attr['data_refs']:
            return 'numerical_candidate'
        if 'temporal_loop' in kinds:
            return 'representative_candidate'
        if not kinds:
            return 'numerical_candidate'
        return 'unsupported_topology'

    def selection_query(self, ref, ctx, bindings):
        # Temporary query view, not a mutation of execution coordinates. This
        # also binds definition-time contexts used by input/alias queries.
        view = copy(self.m)
        view.contexts = {r: replace(c, coordinate_bindings=c.coordinate_bindings | bindings)
                         for r, c in self.m.contexts.items()}
        q = Query(view)
        fact = q.resolve(ref, view.contexts[ctx.context_id], 'structure')
        return literal(self.substitute(fact, bindings | self.m.coordinate_bindings))

    def select_conjuncts(self, n, ctx):
        """Choose only ordinary numerical/temporal factors, retain the rest."""
        if n.ws_scope or n.attributes.get('model_predicate_ref'):
            return False
        terms = self.q.condition_terms(n.expr_refs['predicate'], ctx)
        if len(terms) < 2:
            return False
        from .predicate_roles import PredicateRoles
        roles = PredicateRoles(self.q, self.attribution)
        retained, assumptions = [], []
        for ref, polarity in terms:
            attr = self.attribution.get(ref, ctx)
            kinds = {a['kind'] for a in ctx.axes if a['axis_id'] in attr['value_axis_ids']}
            numerical = roles.evidence(ref, ctx)
            temporal = (attr['complete'] and not attr['data_refs'] and
                        kinds == {'temporal_loop'} and not attr['periodic_value_axis_ids'])
            if not numerical and not temporal:
                retained.append((ref, polarity))
                continue
            needed = set(attr['value_axis_ids']) | set(attr['address_axis_ids'])
            bindings = self.representative(ctx, needed)
            value = self.selection_query(ref, ctx, bindings) if bindings is not None else None
            policy = 'representative_round'
            if value is None and numerical:
                value, policy = int(polarity), 'modeled_first'
            if value is None:
                retained.append((ref, polarity))
                continue
            assumptions.append(dict(condition_ref=ref, value=bool(value), polarity=polarity,
                                    policy=policy, selection_bindings=bindings or {}))
            if bool(value) != polarity:
                # Conjunction is false under the explicitly recorded model.
                retained = []
                break
        if not assumptions:
            return False
        base = n.expr_refs['predicate'] + '/s4/model'
        def add(opcode, children, raw):
            ref = base + ':' + str(len(self.m.expressions))
            self.m.expressions[ref] = Expression(ref, opcode, 'bool', tuple(children), raw)
            return ref
        false = any(a['value'] != a['polarity'] for a in assumptions)
        parts = []
        if not false:
            for ref, polarity in retained:
                parts.append(ref if polarity else add('Not', [('value', ref)], self.q.t.Not(self.m.expressions[ref].raw)))
        if false or not parts:
            model_ref = add('IntImm', [], self.q.t.const(not false, 'bool'))
        else:
            model_ref = parts[0]
            for part in parts[1:]:
                model_ref = add('And', [('a', model_ref), ('b', part)],
                    self.q.t.And(self.m.expressions[model_ref].raw, self.m.expressions[part].raw))
        n.attributes.update(model_predicate_ref=model_ref, modeled_condition_terms=assumptions,
                            branch_classification='factored_model', s4_reason=None)
        n.selection = 'modeled_conjuncts'
        if false or not parts:
            n.selected_edge = 'else' if false else 'then'
        self.m.selections[n.node_id] = dict(condition_ref=n.expr_refs['predicate'], edge=n.selected_edge,
            policy='modeled_conjuncts', certainty='modeled', model_predicate_ref=model_ref,
            terms=assumptions, input_context_ref=ctx.context_id, input_revision=self.m.model_revision,
            source_node_ref=n.node_id)
        self.m.selection_snapshots[str(self.m.model_revision)] = dict(
            contexts=dict(self.m.contexts), definitions=dict(self.m.definitions))
        return True

    def choose(self, n):
        ctx = self.m.contexts[n.entry_context_ref]
        f = self.q.resolve(n.expr_refs['predicate'], ctx, 'structure')
        value = literal(f.value) if f.state == 'known' else None
        classification, selection, bindings = None, None, {}
        if value is not None:
            selection = 'proved'
        else:
            classification = self.classify(n, ctx, f)
            if classification in ('representative_candidate', 'numerical_candidate'):
                attr = n.attributes['predicate_attribution']
                needed = set(attr['value_axis_ids'])
                if classification == 'numerical_candidate':
                    needed.update(attr['address_axis_ids'])
                bindings = self.representative(ctx, needed)
                if bindings is not None:
                    value = self.selection_query(n.expr_refs['predicate'], ctx, bindings)
                    if value is not None:
                        selection = 'representative_round'
                if classification == 'numerical_candidate' and selection is None:
                    # Complete numerical attribution permits a model assumption;
                    # it is not a proof of thread uniformity or runtime truth.
                    value, selection = 1, 'modeled_first'
        if selection is None:
            if self.select_conjuncts(n, ctx):
                return True
            n.attributes['branch_classification'] = classification
            n.attributes['s4_reason'] = ('representative_iteration_unresolved' if classification == 'representative_candidate'
                                          else 'branch_topology_unresolved' if classification == 'unsupported_topology' else None)
            return False
        n.selected_edge = 'then' if value else 'else'
        n.selection = selection
        n.attributes['branch_classification'] = 'selected'
        n.attributes['s4_reason'] = None
        self.m.selections[n.node_id] = dict(condition_ref=n.expr_refs['predicate'], edge=n.selected_edge,
            policy=selection, certainty='modeled' if selection in ('representative_round', 'modeled_first') else 'exact',
            selection_bindings=bindings or {}, input_context_ref=ctx.context_id,
            input_revision=self.m.model_revision, source_node_ref=n.node_id)
        # Selection evidence must remain dereferenceable after the next rebind.
        self.m.selection_snapshots[str(self.m.model_revision)] = dict(
            contexts=dict(self.m.contexts), definitions=dict(self.m.definitions))
        return True

    def variations(self):
        m = self.m
        for op in m.operations.values():
            if not op.active:
                continue
            ctx = m.contexts[op.execution_context_ref]
            axes = {key(m.symbol_objects[a['axis_id']]): a for a in ctx.axes}
            def free(expr):
                return {axes[s]['axis_id'] for s in symbols(self.q, expr) if s in axes} if hasattr(expr, 'dtype') else set()
            operands, counts, participants, activation = set(), set(), set(), set()
            unresolved = []
            unresolved_guards = []
            for p in op.operands:
                if p.resolved_value.state == 'known':
                    operands.update(free(p.resolved_value.value))
                elif p.resolved_value.state == 'unresolved':
                    unresolved.append(p.operand_id)
                if p.address.state == 'known':
                    for e in p.address.value.get('extents', ()):
                        operands.update(free(e))
            for a in ctx.axes:
                for name in ('lower', 'extent'):
                    if a[name].state == 'known':
                        counts.update(free(a[name].value))
            for ref, _ in op.participants.value['membership_guards']:
                c = m.contexts[m.expression_contexts.get(ref, ctx.context_id)]
                f = self.q.resolve(ref, c, 'structure')
                participants.update(free(f.value))
                if f.state == 'unresolved':
                    unresolved_guards.append(ref)
            for ref, _ in op.participants.value['activation_guards']:
                c = m.contexts[m.expression_contexts.get(ref, ctx.context_id)]
                f = self.q.resolve(ref, c, 'structure')
                activation.update(free(f.value))
                if f.state == 'unresolved':
                    unresolved_guards.append(ref)
            temporal = {a['axis_id'] for a in ctx.axes if a['kind'] == 'temporal_loop'}
            m.work_variations[op.instance_id] = dict(
                operand_axis_ids=sorted(operands), nested_count_axis_ids=sorted(counts),
                participant_axis_ids=sorted(participants),
                activation_axis_ids=sorted(activation),
                averaging_axis_ids=sorted((operands | counts | participants | activation) & temporal),
                temporal_domains=[a for a in ctx.axes if a['kind'] == 'temporal_loop'],
                unresolved_operand_refs=unresolved, context_ref=ctx.context_id,
                unresolved_guard_refs=sorted(set(unresolved_guards)),
                context_revision=ctx.revision, cta_variation_possible=bool(m.coordinate_bindings))

    def run(self):
        binding, status, reason, axes = self.select_cta()
        self.m.coordinate_bindings = binding
        self.m.scenarios['scenario:0'] = dict(scope_ref=self.m.root_ref, status=status,
            cta_binding=binding, launch_domains=list(axes.values()), reason=reason,
            feasibility=dict(launch='proved' if status != 'unresolved' else 'unresolved',
                             path='only_proved_constraints_filtered'),
            approximations=['representative_cta_load_and_path_may_vary'] if axes else [])
        if reason and status == 'unresolved':
            self.m.finding('S4', reason, self.m.root_ref)
        self.rebind()
        # Each source branch is selected at most once. Rebuild the complete
        # model view after every change, including successor merges and exits.
        pending = [r for r, n in self.m.nodes.items() if n.kind == 'branch' and not n.selected_edge]
        def reachable(n):
            ancestor = n
            while ancestor.parent_ref:
                parent = self.m.nodes[ancestor.parent_ref]
                if parent.kind == 'branch' and parent.selected_edge:
                    if dict(parent.children).get(parent.selected_edge) != ancestor.node_id:
                        return False
                if parent.kind == 'loop' and parent.attributes.get('empty_iteration_domain'):
                    return False
                ancestor = parent
            return True
        while pending:
            changed = False
            for r in pending:
                n = self.m.nodes[r]
                if reachable(n) and self.choose(n):
                    pending.remove(r)
                    self.rebind()
                    changed = True
                    break
            if not changed:
                break
        for n in self.m.nodes.values():
            if reachable(n) and n.attributes.get('s4_reason'):
                self.m.finding('S4', n.attributes['s4_reason'], n.node_id)
        if self.defer_attribution:
            bind_operation_facts(self.m, query=self.q)
            bind_attribution(self.m, self.q)
        self.variations()
        if status == 'inactive':
            for o in self.m.operations.values():
                o.active = False
        return self.m


def select_scenarios(module, *, budget=65536):
    return ScenarioBuilder(module, budget).run()
