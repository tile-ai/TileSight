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
from .scenario_evidence import iteration_choices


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
        # Both branch policies query the current definition/context graph.
        # WS control-use traversal needs definition_refs (rebuilt below), not
        # every operation's resolved values, addresses or participant domain.
        # Materialize those fields once after the selected model stabilizes.
        self.defer_attribution = True
        self.q = Query(self.m)
        self.attribution = AttributionQuery(self.q)
        self.ws_branch_policy = None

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
        self.ws_branch_policy = None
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

    def inherited_choices(self, ctx):
        records = []
        ancestor = self.m.nodes[ctx.scope_ref]
        while ancestor:
            records.append(self.m.selections.get(ancestor.node_id, {}))
            ancestor = self.m.nodes.get(ancestor.parent_ref)
        return iteration_choices(records)

    def representative(self, ctx, needed, fixed=None):
        """First legal tuple, used only for selection, not actual coordinates."""
        inherited, conflicts = self.inherited_choices(ctx)
        if conflicts or any(s in inherited and inherited[s] != v for s,v in (fixed or {}).items()):
            return None
        inherited.update(fixed or {})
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
            values = (inherited[a['axis_id']],) if a['axis_id'] in inherited else range(int(lo), int(lo) + int(n))
            for value in values:
                if not int(lo) <= value < int(lo) + int(n):
                    continue
                result = search(depth + 1, binding | {a['axis_id']: value})
                if result is not None:
                    return result
                if visits > self.budget:
                    break
            return None
        return search(0, {})

    def select_participant_round(self, n, ctx, ref):
        """Fix temporal coordinates in a thread predicate, never in addresses.

        The model predicate is reprocessed by S3, which owns thread-domain
        derivation. No participant counts or synthetic operations are made here.
        """
        if n.ws_scope or n.attributes.get('participant_selection_bindings'):
            return False
        fact = self.q.resolve(ref, ctx, 'structure')
        if fact.state != 'known' or not hasattr(fact.value, 'dtype'):
            return False
        by_native = {key(self.m.symbol_objects[a['axis_id']]): a for a in ctx.axes}
        used = symbols(self.q, fact.value)
        axes = [by_native[s] for s in used if s in by_native]
        if not {'physical_thread', 'temporal_loop'} <= {a['kind'] for a in axes}:
            return False
        # Preserve established factor policy: k >= 2 AND tx < 16 chooses the
        # temporal factor at the representative first round before deriving
        # the residual thread filter. It must not seek a later true round.
        if not n.attributes.get('model_predicate_ref') and self.select_conjuncts(n, ctx):
            return True
        # Only resolved coordinate expressions are eligible. Runtime state is
        # left to the existing numerical policy or retained as unresolved.
        if used - by_native.keys():
            return False
        needed = {a['axis_id'] for a in axes}
        fixed, conflicts = iteration_choices(n.attributes.get('modeled_condition_terms', ()))
        inherited, inherited_conflicts = self.inherited_choices(ctx)
        if conflicts or inherited_conflicts:
            n.attributes['s4_reason'] = 'representative_iteration_unresolved'
            return False
        selection_ctx = ctx
        temporal = {a['axis_id'] for a in axes if a['kind'] == 'temporal_loop'}
        if 'else' not in dict(n.children) and temporal - (fixed.keys() | inherited.keys()):
            # Keep the existing first-legal-path rule: a then-only filter with
            # no participants in round zero may first become active later.
            # Fixed axes stay fixed; an independent inner axis can still seek
            # its own first legal value instead of being forced to zero.
            selection_ctx = replace(ctx, effective_model_guards=ctx.effective_model_guards + ((ref, True),))
        bindings = self.representative(selection_ctx, needed, fixed=fixed)
        if not bindings:
            n.attributes['s4_reason'] = 'representative_iteration_unresolved'
            return False
        expression = self.substitute(fact, bindings | self.m.coordinate_bindings, ctx)
        symbol_ids = {key(v): s for s,v in self.m.symbol_objects.items()}
        base = n.expr_refs['predicate'] + '/s4/participants'

        def register(raw):
            name = type(raw).__name__
            children = []
            if name == 'Call':
                children = [('arg:' + str(i), register(v)) for i,v in enumerate(raw.args)]
            elif name in ('Cast', 'Broadcast'):
                children = [('value', register(raw.value))]
            elif name == 'Not':
                children = [('value', register(raw.a))]
            elif hasattr(raw, 'a') and hasattr(raw, 'b'):
                children = [('a', register(raw.a)), ('b', register(raw.b))]
            eid = base + ':' + str(len(self.m.expressions))
            self.m.expressions[eid] = Expression(eid, name, str(raw.dtype), tuple(children), raw,
                symbol_ids.get(key(raw)) if name in ('Var','SizeVar') else None)
            return eid

        model_ref = register(expression)
        previous = self.m.selections.get(n.node_id)
        n.attributes.update(model_predicate_ref=model_ref, participant_selection_bindings=bindings,
                            branch_classification='participant_filter', s4_reason=None)
        n.selection = 'representative_participants'
        value = literal(expression)
        if value is not None:
            n.selected_edge = 'then' if value else 'else'
        self.m.selections[n.node_id] = dict(condition_ref=n.expr_refs['predicate'], edge=n.selected_edge,
            policy='representative_participants', certainty='modeled', model_predicate_ref=model_ref,
            selection_bindings=bindings, input_context_ref=ctx.context_id, input_revision=self.m.model_revision,
            source_node_ref=n.node_id, prior_selection=previous)
        self.m.selection_snapshots[str(self.m.model_revision)] = dict(
            contexts=dict(self.m.contexts), definitions=dict(self.m.definitions))
        return True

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
            return 'boundary_guard' if 'temporal_loop' in kinds else 'unclassified'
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

    def select_conjuncts(self, n, ctx, *, ws=False):
        """Factor value conditions; WS never substitutes temporal coordinates."""
        if n.ws_scope and not ws or n.attributes.get('model_predicate_ref'):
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
            temporal = (not ws and attr['complete'] and not attr['data_refs'] and
                        kinds == {'temporal_loop'} and not attr['periodic_value_axis_ids'])
            if not numerical and not temporal:
                retained.append((ref, polarity))
                continue
            needed = set(attr['value_axis_ids']) | set(attr['address_axis_ids'])
            bindings = {} if ws else self.representative(ctx, needed)
            value = self.selection_query(ref, ctx, bindings) if bindings is not None else None
            policy = 'proved' if ws else 'representative_round'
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
        if n.ws_scope:
            from .ws_branch_policy import WSBranchPolicy
            if self.ws_branch_policy is None:
                self.ws_branch_policy = WSBranchPolicy(self)
            return self.ws_branch_policy.choose(n)
        ctx = self.m.contexts[n.entry_context_ref]
        model_ref = n.attributes.get('model_predicate_ref')
        if self.select_participant_round(n, ctx, model_ref or n.expr_refs['predicate']):
            return True
        if n.attributes.get('s4_reason') == 'representative_iteration_unresolved':
            return False
        if model_ref:
            return False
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
        return self.record_selection(n, ctx, value, selection, bindings)

    def record_selection(self, n, ctx, value, selection, bindings):
        """Common selection contract; source conditions remain provenance."""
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

    def model_loop_counts(self, reachable):
        from .loop_bounds import finite_upper_bound, access_capacity_bound
        changed = False
        for node in self.m.nodes.values():
            if (node.kind not in ('loop', 'while') or node.ws_scope or not reachable(node)
                    or node.attributes.get('axis_kind') != 'temporal_loop'
                    or node.attributes.get('extent_model') is not None
                    or node.attributes.get('empty_iteration_domain')):
                continue
            ctx = self.m.contexts[node.entry_context_ref]
            if node.kind == 'while':
                model = dict(policy='while_two_rounds', count=2,
                    source_condition_ref=node.expr_refs['condition'],
                    source_reason='conditional_loop_extent_unresolved', is_upper_bound=False)
            else:
                ref = node.expr_refs['extent']
                fact = self.q.resolve(ref, ctx, 'structure')
                evidence = []
                upper = finite_upper_bound(self.q, fact, ctx, ref, evidence=evidence)
                if upper is None and fact.state != 'known':
                    capacity = access_capacity_bound(self.q, node)
                    if capacity is not None:
                        upper = capacity['upper']
                        evidence.append(capacity)
                if upper is None:
                    continue
                model = dict(policy='finite_loop_upper_bound', upper=upper,
                             source_extent_ref=ref, source_reason=fact.reason)
                if evidence:
                    model['range_evidence'] = evidence
            node.attributes['extent_model'] = dict(model,
                input_context_ref=ctx.context_id, input_revision=self.m.model_revision,
                certainty='modeled', exit_values='source_semantics_only')
            # The source S3 report remains intact. The selected model now has a
            # count; retain its approximation record instead of a stale blocker.
            self.m.findings = [f for f in self.m.findings if not (
                f['code'] == 'conditional_loop_extent_unresolved' and f['owner'] == node.node_id)]
            self.m.selection_snapshots[str(self.m.model_revision)] = dict(
                contexts=dict(self.m.contexts), definitions=dict(self.m.definitions))
            changed = True
        return changed

    def model_unknown_conditions(self, node):
        """Ordinary-path fallback after exact and representative selection.

        Retain every independently evaluable conjunct. An opaque residual is
        assumed to take its first branch, never promoted to a thread predicate
        or a constant value for address/loop-exit queries. Source guards remain
        provenance; the selected model alone feeds counting and dependencies.
        """
        if (node.ws_scope or node.selected_edge or
                node.attributes.get('s4_reason') == 'representative_iteration_unresolved' or
                node.attributes.get('potential_periodic_selector')):
            return False
        ctx = self.m.contexts[node.entry_context_ref]
        predicate = node.attributes.get('model_predicate_ref', node.expr_refs['predicate'])
        attribution = self.attribution.get(predicate, ctx)
        if (attribution['recurrence_refs'] and not attribution['data_refs'] and
                not any(a['kind'] == 'physical_thread' and a['axis_id'] in attribution['value_axis_ids']
                        for a in ctx.axes)):
            # A source-only slot/phase recurrence is not a data activation
            # fallback. Keep periodic topology available to dependency analysis.
            return False
        terms = self.q.condition_terms(predicate, ctx)
        retained, ignored = [], []
        allowed = {key(self.m.symbol_objects[a['axis_id']]) for a in ctx.axes}
        for ref, polarity in terms:
            fact = self.q.resolve(ref, ctx, 'structure')
            # An election has a defined participant cardinality even when
            # lane identity is unspecified. It is never arbitrary data truth.
            if self.attribution.payload(ref, ctx).get('thread_election_refs'):
                retained.append((ref, polarity))
                continue
            opaque = fact.state != 'known' or not hasattr(fact.value, 'dtype')
            if not opaque:
                def inspect(value):
                    nonlocal opaque
                    if type(value).__name__ == 'BufferLoad':
                        opaque = True
                    elif type(value).__name__ in ('Var', 'SizeVar') and key(value) not in allowed:
                        opaque = True
                self.q.t.stmt_functor.post_order_visit(self.q.t.Evaluate(fact.value), inspect)
            if opaque:
                ignored.append(dict(condition_ref=ref, polarity=polarity, source_reason=fact.reason,
                                    policy='ignore_unresolved_condition', value=bool(polarity)))
            else:
                retained.append((ref, polarity))
        if not ignored:
            return False
        model_ref = predicate + '/s4/residual:' + str(self.m.model_revision)
        # Keep expression children for source attribution and stable guard refs.
        def add(opcode, children, expression):
            ref = model_ref + ':' + str(len(self.m.expressions))
            self.m.expressions[ref] = Expression(ref, opcode, 'bool', tuple(children), expression)
            return ref
        parts = [r if p else add('Not', [('value', r)], self.q.t.Not(self.m.expressions[r].raw))
                 for r, p in retained]
        result = parts[0] if parts else add('IntImm', [], self.q.t.const(True, 'bool'))
        for part in parts[1:]:
            result = add('And', [('a', result), ('b', part)],
                         self.q.t.And(self.m.expressions[result].raw, self.m.expressions[part].raw))
        previous = self.m.selections.get(node.node_id)
        source_classification = node.attributes.get('branch_classification')
        node.attributes.update(model_predicate_ref=result, branch_classification='factored_model',
                               s4_reason=None, ignored_condition_terms=ignored,
                               source_branch_classification=source_classification)
        if not retained:
            node.attributes.pop('model_predicate_ref', None)
        node.selected_edge = None if retained else 'then'
        node.selection = 'modeled_conjuncts' if retained else 'modeled_first'
        self.m.selections[node.node_id] = dict(condition_ref=node.expr_refs['predicate'],
            model_predicate_ref=result if retained else None, edge=node.selected_edge, policy='ignore_unresolved_condition',
            certainty='modeled', terms=ignored, prior_selection=previous,
            input_context_ref=ctx.context_id, input_revision=self.m.model_revision,
            source_node_ref=node.node_id, warning='candidate_work_may_overestimate_selected_path')
        self.m.selection_snapshots[str(self.m.model_revision)] = dict(
            contexts=dict(self.m.contexts), definitions=dict(self.m.definitions))
        return True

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
        # A branch may factor numerical terms then specialize its remaining
        # thread predicate. Rebuild the model after each recorded change.
        pending = [r for r, n in self.m.nodes.items() if n.kind == 'branch' and not n.selected_edge]
        def reachable(n):
            ancestor = n
            while ancestor.parent_ref:
                parent = self.m.nodes[ancestor.parent_ref]
                if parent.kind == 'branch' and parent.selected_edge:
                    if dict(parent.children).get(parent.selected_edge) != ancestor.node_id:
                        return False
                if parent.kind in ('loop', 'while') and parent.attributes.get('empty_iteration_domain'):
                    return False
                ancestor = parent
            return True
        while True:
            changed = False
            for r in pending:
                n = self.m.nodes[r]
                if reachable(n) and not n.selected_edge and self.choose(n):
                    if n.selection != 'modeled_conjuncts' or n.selected_edge:
                        pending.remove(r)
                    self.rebind()
                    changed = True
                    break
            if not changed:
                if self.model_loop_counts(reachable):
                    self.rebind()
                else:
                    fallback = next((n for n in self.m.nodes.values() if n.kind == 'branch'
                                     and reachable(n) and self.model_unknown_conditions(n)), None)
                    if fallback is None:
                        break
                    self.rebind()
        for n in self.m.nodes.values():
            if reachable(n) and n.attributes.get('s4_reason'):
                self.m.finding('S4', n.attributes['s4_reason'], n.node_id)
        if self.defer_attribution:
            bind_operation_facts(self.m, query=self.q)
            bind_attribution(self.m, self.q)
        self.variations()
        if any(n.ws_scope for n in self.m.nodes.values()):
            from .ws_branch_policy import statistics
            self.m.scenarios['scenario:0']['ws_branch_policies'] = statistics(self.m, reachable)
        if status == 'inactive':
            for o in self.m.operations.values():
                o.active = False
        return self.m


def select_scenarios(module, *, budget=65536):
    return ScenarioBuilder(module, budget).run()
