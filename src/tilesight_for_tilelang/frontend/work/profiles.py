"""Prepare operation work once, then integrate frozen formulas independently."""
from copy import copy
from dataclasses import replace
import time
from ..query import Query
from ..extraction import key
from .rules import quantities
from .integrate import Integrator, number, mean
from .types import Integral


def domain(axis):
    return dict(axis_id=axis['axis_id'], kind=axis['kind'],
        lower=axis['lower'].value if axis['lower'].state == 'known' else None,
        extent=axis['extent'].value if axis['extent'].state == 'known' else None, step=axis['step'])


class ProfileBuilder:
    def __init__(self, module, budget=65536):
        self.m, self.budget = module, budget
        self.q = Query(module)
        self.guard_cache = {}
        self.integration_cache = {}
        self.formula_cache = {}
        self.grid_averager = None
        from .static_indices import candidates
        self.static_index_candidates = candidates(module)
        from .shared_indices import candidates as shared_candidates
        self.shared_index_candidates = shared_candidates(module)
        self.axis_nodes = {n.attributes['axis_id']: n for n in module.nodes.values()
                           if n.kind == 'loop' and n.attributes.get('axis_id')}

    def guard(self, ref, ctx):
        origin = self.m.contexts[self.m.expression_contexts.get(ref, ctx.context_id)]
        token = (ref, origin.context_id, origin.revision)
        if token not in self.guard_cache:
            self.guard_cache[token] = self.q.resolve(ref, origin, 'work_guard')
        return self.guard_cache[token]

    def prepare(self, op, quantity, index):
        start = time.perf_counter()
        m, t = self.m, self.q.t
        ctx = m.contexts[op.execution_context_ref]
        physical = [a for a in ctx.axes if a['kind'] == 'physical_thread']
        logical = [a for a in ctx.axes if a['kind'] == 'logical_element']
        parallel = [a for a in logical if a.get('source_kind') == str(t.ForKind.PARALLEL)]
        temporal = [a for a in ctx.axes if a['kind'] == 'temporal_loop']
        tile = quantity['basis'] == 'tile_invocation'
        members = op.participants.value
        issues, guards, evidence, activation_terms = [], [], [], []
        def activate(ref, polarity, expression, rule):
            origin = m.contexts[m.expression_contexts.get(ref, ctx.context_id)]
            guards.append(expression)
            activation_terms.append(dict(guard_ref=ref, polarity=polarity,
                context_ref=origin.context_id, scope_ref=origin.scope_ref,
                definition_view=origin.definition_view, expression=expression, rule=rule))
        # Logical loops describe tile elements, not elements per CUDA thread.
        # TileLang partitions Parallel tile domains across the actor group.
        # An independent Vectorized loop is per-thread vector work instead.
        covered = [a['axis_id'] for a in physical] if tile or parallel else []
        # S3 can know how many active lanes an election selects without
        # knowing their identities. Integrate lane-independent scalar work
        # against that cardinality, never against an invented selected lane.
        election = members.get('selection') if not covered and quantity['basis'] == 'scalar_invocation' else None
        election_count = None
        if election is not None and members['count'].state == 'known':
            election_count = int(members['count'].value)
            covered = [a['axis_id'] for a in physical]
            evidence.append(dict(rule='elected_lane_cardinality', selection=election,
                                 participant_count=election_count))
        axes = [domain(a) for a in ctx.axes if a['kind'] != 'CTA' and a['axis_id'] not in covered]
        for axis in axes:
            node = self.axis_nodes.get(axis['axis_id'])
            if node:
                axis['formula_context_ref'] = node.entry_context_ref
                axis['formula_refs'] = {k: node.expr_refs.get(k) for k in ('lower', 'extent')}
        condition_refs = list(dict.fromkeys(ctx.effective_model_guards + ctx.local_guards))
        effect_guard = op.semantics.get('effect_guard_ref')
        if effect_guard:
            condition_refs.append((effect_guard, True))
        source_expr = m.source_operations[op.source_id].get('expr_ref')
        if source_expr and op.semantics['opcode'] == 'buffer_load':
            condition_refs.extend((child, True) for label, child in m.expressions[source_expr].children if label == 'predicate')
        from ..coarse import enabled
        if enabled(m):
            condition_refs = []
        if election_count is not None:
            from ..boolean_terms import conjuncts
            condition_refs = list(dict.fromkeys(term for ref, polarity in condition_refs
                                                for term in conjuncts(m, ref, polarity)))
        physical_ids = {key(m.symbol_objects[a['axis_id']]) for a in physical}
        logical_entry_guards = set()
        if parallel:
            entry = next((n for n in m.nodes.values() if n.kind == 'loop' and
                          n.attributes.get('axis_id') == parallel[0]['axis_id']), None)
            if entry is not None:
                logical_entry_guards = set(m.contexts[entry.entry_context_ref].effective_model_guards)
        for ref, polarity in condition_refs:
            if election_count is not None and (ref, polarity) in members['membership_guards']:
                continue
            f = self.guard(ref, ctx)
            if hasattr(f.value, 'dtype') and int(self.q.tvm.DataType(str(f.value.dtype)).lanes) != 1:
                issues.append('vector_effect_predicate_needs_lane_count')
                continue
            used = set()
            if f.value is not None and hasattr(f.value, 'dtype'):
                t.stmt_functor.post_order_visit(t.Evaluate(f.value), lambda x:
                    used.add(key(x)) if type(x).__name__ in ('Var', 'SizeVar') else None)
            if used & physical_ids and covered:
                if parallel and used <= physical_ids and (ref, polarity) in logical_entry_guards and members['exact_points'] is not None:
                    # The logical tile is declared inside this actor group.
                    # No later thread restriction has been projected onto it.
                    activate(ref, polarity, t.const(bool(members['exact_points']), 'bool'),
                             'logical_domain_declared_within_thread_group')
                    evidence.append(dict(rule='logical_domain_declared_within_thread_group',
                                         guard_ref=ref, logical_axis_ref=parallel[0]['axis_id']))
                    continue
                if tile and members['exact_points'] is not None and not members['joint_guards']:
                    # Whole collective invocation if its proved issuer set is nonempty.
                    activate(ref, polarity, t.const(bool(members['exact_points']), 'bool'),
                             'collective_nonempty_issuer_set')
                    evidence.append(dict(rule='collective_nonempty_issuer_set', guard_ref=ref,
                                         participant_count=len(members['exact_points'])))
                    continue
                issues.append('covered_thread_guard_needs_coordinate_mapping')
                continue
            if f.state != 'known':
                issues.append('execution_count_guard_unresolved:' + ref)
            else:
                activate(ref, polarity, f.value if polarity else t.Not(f.value), 'resolved_guard')
        predicate = t.const(True, 'bool')
        for guard in guards:
            predicate = t.And(predicate, guard)
        predicate = self.q.tvm.arith.Analyzer().simplify(predicate)
        activation_issues = list(issues)
        value = quantity['value_expr']
        if value is None:
            issues.append('base_quantity_unresolved')
        elif election_count is not None:
            value = value * election_count
        integrand = t.if_then_else(predicate, value, t.const(0, str(value.dtype))) if value is not None else None
        if integrand is not None:
            integrand = self.q.tvm.arith.Analyzer().simplify(integrand)
        if covered:
            for expression in [integrand] + [a[k] for a in axes for k in ('lower', 'extent')]:
                if expression is None:
                    continue
                free = set()
                t.stmt_functor.post_order_visit(t.Evaluate(expression), lambda x:
                    free.add(key(x)) if type(x).__name__ in ('Var', 'SizeVar') else None)
                if free & physical_ids:
                    issues.append('covered_thread_coordinate_in_work_formula')
                    if expression is not integrand:
                        activation_issues.append('covered_thread_coordinate_in_work_formula')
        quantity['covered_axis_ids'] = covered
        pid = 'work:' + op.instance_id + ':' + str(index)
        return dict(profile_id=pid, source_operation_ref=op.source_id, instance_ref=op.instance_id,
            scenario_ref='scenario:0', context_ref=ctx.context_id, context_revision=ctx.revision,
            source_digest=m.source_digest, rule_ref='source_work_rules/v1', input_version=m.source_digest,
            quantity=quantity, count_domain_ref=pid + '/domain', domains=axes,
            remaining_axis_ids=[a['axis_id'] for a in axes],
            temporal_axis_ids=[a['axis_id'] for a in temporal],
            averaging_axis_refs=m.work_variations.get(op.instance_id, {}).get('averaging_axis_ids', []),
            integrand=integrand, activation_terms=tuple(activation_terms), work_value_expr=value,
            work_formula=quantity.get('formula'), election_cardinality=election_count,
            activation_expr=t.if_then_else(predicate,
                t.const(election_count if election_count is not None else 1, 'int64'), t.const(0, 'int64')),
            effective_guard_refs=condition_refs, source_guards_provenance_only=ctx.source_reachability,
            supported_restriction_axes=[a['axis_id'] for a in axes],
            uniformity_evidence=evidence, assumptions=list(quantity.get('assumptions', ())), unresolved_fields=sorted(set(issues)),
            activation_unresolved_fields=sorted(set(activation_issues)),
            per_round_exprs={}, axis_views={}, total=None,
            evaluation_stats=dict(prepare_seconds=time.perf_counter() - start))

    def integrate(self, profile, domains, expression=None, *, purpose='quantity'):
        issues = profile['activation_unresolved_fields'] if purpose == 'activation' else profile['unresolved_fields']
        if issues:
            return Integral('unresolved', reason=';'.join(issues))
        expr = expression if expression is not None else profile['integrand']
        # Domain references are local to this immutable source/context profile.
        # Expression identity, rather than a printed expression, distinguishes views.
        cache_key = (profile['profile_id'], profile['context_revision'], profile['scenario_ref'],
                     profile['rule_ref'], profile['input_version'], tuple(a['axis_id'] for a in domains), key(expr))
        if cache_key not in self.integration_cache:
            self.integration_cache[cache_key] = self.integrate_formula(expr, domains)
        return self.integration_cache[cache_key]

    def integrate_formula(self, expression, domains):
        # The integrator consumes only this frozen expression and its ordered
        # domains. Share identical mathematical queries, not operation facts,
        # participation decisions or workload ownership. Free Var identities
        # and every bound participate in equality; hashes only select a bucket.
        ir = self.q.tvm.ir
        def digest(value):
            return None if value is None else ir.structural_hash(value)
        token = (digest(expression), tuple((d['axis_id'], digest(d['lower']), digest(d['extent']))
                                         for d in domains))
        def equal(a, b):
            return a is b if a is None or b is None else ir.structural_equal(a, b)
        rows = self.formula_cache.setdefault(token, [])
        for saved_expression, saved_domains, result in rows:
            if equal(expression, saved_expression) and all(
                    equal(a[k], b[k]) for a, b in zip(domains, saved_domains) for k in ('lower', 'extent')):
                return replace(result, stats=dict(result.stats, formula_cache_hit=True))
        result = Integrator(self.m.symbol_objects, self.budget).run(expression, domains)
        rows.append((expression, tuple(dict(d) for d in domains), result))
        return result

    def finish(self, profile):
        start = time.perf_counter()
        domains = profile['domains']
        profile['total'] = self.integrate(profile, domains)
        for axis_id in profile['temporal_axis_ids']:
            pos = next(i for i, a in enumerate(domains) if a['axis_id'] == axis_id)
            axis = domains[pos]
            spatial = {key(self.m.symbol_objects[a['axis_id']]) for a in domains if a['kind'] != 'temporal_loop'}
            bound_symbols = set()
            for expression in (axis['lower'], axis['extent']):
                if expression is not None:
                    self.q.t.stmt_functor.post_order_visit(self.q.t.Evaluate(expression), lambda x:
                        bound_symbols.add(key(x)) if type(x).__name__ in ('Var', 'SizeVar') else None)
            if bound_symbols & spatial:
                reason = 'round_domain_depends_on_integrated_spatial_axis'
                profile['per_round_exprs'][axis_id] = Integral('unresolved', reason=reason)
                profile['axis_views'][axis_id] = dict(state='unresolved', reason=reason)
                continue
            # Spatial domains outside this temporal axis are still per-round work.
            inner = [a for i, a in enumerate(domains) if i > pos or a['kind'] != 'temporal_loop']
            per_round = self.integrate(profile, inner)
            own_and_inner = [a for i, a in enumerate(domains) if i >= pos or a['kind'] != 'temporal_loop']
            total = self.integrate(profile, own_and_inner)
            count = Integral('known', self.q.t.max(axis['extent'], 0)) if axis['extent'] is not None else Integral('unresolved', reason='loop_round_count_unresolved')
            if count.state == 'known':
                count = Integral('known', self.q.tvm.arith.Analyzer().simplify(count.value))
            avg = mean(total.value, count.value) if total.state == count.state == 'known' else dict(state='unresolved', reason='mean_domain_or_total_unresolved')
            active = self.integrate(profile, inner, profile['activation_expr'], purpose='activation')
            if active.state == 'known':
                indicator = (self.q.t.const(int(number(active.value) > 0), 'int64') if number(active.value) is not None else
                    self.q.t.if_then_else(active.value > 0, self.q.t.const(1, 'int64'), self.q.t.const(0, 'int64')))
                active = self.integrate_formula(indicator, [axis])
            profile['per_round_exprs'][axis_id] = per_round
            profile['axis_views'][axis_id] = dict(per_round=per_round, total=total, loop_round_count=count,
                active_round_count=active, mean=avg, quantity_view='mean', normalized_over_domain_ref=profile['count_domain_ref'] + '/' + axis_id)
        profile['evaluation_stats']['integration_seconds'] = time.perf_counter() - start
        profile['evaluation_stats']['total_integration'] = profile['total'].stats


def bind_work(source, *, budget=65536):
    """New S5 snapshot. S4 contexts, participants, operands and selections freeze."""
    from ..coarse import enabled, bind_work as coarse_work
    if enabled(source):
        return coarse_work(source, budget=budget)
    m = copy(source)
    m.operations = {r: replace(o, work=dict(o.work)) for r, o in source.operations.items()}
    m.findings, m.stages, m.work_profiles = list(source.findings), dict(source.stages), {}
    builder = ProfileBuilder(m, budget)
    from .control_policy import work_cost_omissions, CONDITION_POLICY
    omissions = work_cost_omissions(m)
    for op in m.operations.values():
        if not op.active:
            op.work = dict(disposition='inactive', base_quantities=[], profile_refs=[])
            continue
        disposition, local, issues, policy = quantities(op, m)
        from .memory_traits import global_read_engine
        read_engine = global_read_engine(op, m)
        if read_engine:
            for quantity in local:
                if quantity['metric'] == 'read_bytes':
                    quantity['memory_completion_class'] = read_engine
        from .cost_traits import integer_division
        division = integer_division(op, m, builder.q)
        if division is not None:
            for quantity in local:
                if quantity['metric'] == 'integer_ops':
                    quantity['integer_division'] = division
        if op.instance_id in omissions and not issues:
            control_policy = omissions[op.instance_id]
            # Preserve the unpriced formula as provenance. Only the explicit
            # cost policy, not a later projection heuristic, omits this work.
            op.work = dict(disposition='dependency_only', base_quantities=[], profile_refs=[],
                rule_ref=control_policy, unresolved_fields=[],
                policy_dispositions=[dict(policy_ref=control_policy, scope_ref=op.owner_node_ref,
                    source_quantities=local, scheduled=0,
                    reason=('condition_not_performance_work' if control_policy == CONDITION_POLICY
                            else 'protocol_bookkeeping_not_performance_work'))])
            continue
        op.work = dict(disposition=disposition, base_quantities=local, profile_refs=[], rule_ref=policy,
                       unresolved_fields=list(issues), policy_dispositions=[])
        if disposition == 'dependency_only':
            op.work['policy_dispositions'].append(dict(policy_ref=policy, scope_ref=op.owner_node_ref,
                raw_model=0, scheduled=0, omitted=0, reason='semantic_not_performance_work'))
        for i, quantity in enumerate(local):
            profile = builder.prepare(op, quantity, i)
            from .materialization import apply as materialize_integer_work
            from .static_indices import apply as materialize_static_index
            if not materialize_static_index(builder, op, profile):
                materialize_integer_work(builder, op, profile)
            from .grid_average import GridAverager
            if builder.grid_averager is None:
                builder.grid_averager = GridAverager(m)
            builder.grid_averager.apply(op, profile)
            from .shared_service import apply as shared_read_service
            shared_read_service(builder, op, profile)
            from .shared_indices import apply as materialize_shared_index
            materialize_shared_index(builder, op, profile)
            builder.finish(profile)
            m.work_profiles[profile['profile_id']] = profile
            op.work['profile_refs'].append(profile['profile_id'])
            for reason in profile['unresolved_fields']:
                m.finding('S5', 'work_profile_field_unresolved', profile['profile_id'], reason)
            for axis, view in profile['axis_views'].items():
                if view.get('state') == 'unresolved':
                    m.finding('S5', 'work_axis_view_unresolved', profile['profile_id'] + '/' + axis, view['reason'])
            if profile['total'].state != 'known':
                m.finding('S5', 'work_total_unresolved', profile['profile_id'], profile['total'].reason)
        for reason in issues:
            m.finding('S5', 'operation_work_unresolved', op.instance_id, reason)
    return m


def integrate_profile(module, profile_ref, restrictions=None, *, budget=65536):
    """Restrict stored integrand; never rerun profile preparation or S3 queries.

    Restrictions are half-open [lower, upper) intervals within original domains.
    The original guards and all correlated axes are retained.
    """
    from tilelang import tvm
    t = tvm.tirx
    p = module.work_profiles[profile_ref]
    if p['unresolved_fields']:
        return Integral('unresolved', reason=';'.join(p['unresolved_fields']))
    restrictions = restrictions or {}
    if set(restrictions) - set(p['supported_restriction_axes']):
        return Integral('unresolved', reason='restriction_axis_not_supported')
    domains = []
    for d in p['domains']:
        d = dict(d)
        if d['axis_id'] in restrictions:
            if d['lower'] is None or d['extent'] is None:
                return Integral('unresolved', reason='restriction_domain_unresolved')
            lo, hi = restrictions[d['axis_id']]
            end = t.min(d['lower'] + d['extent'], hi)
            d['lower'] = t.max(d['lower'], lo)
            d['extent'] = t.max(0, end - d['lower'])
        domains.append(d)
    return Integrator(module.symbol_objects, budget).run(p['integrand'], domains)
