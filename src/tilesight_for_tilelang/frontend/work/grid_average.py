"""Optional launch-average pricing over the already-selected S4 model.

Dependency contexts stay bound to their representative CTA. Average counts are
distributed over the representative operation's active logical coordinates;
this explicit ownership approximation never activates a missing source event.
"""
from copy import copy
from dataclasses import replace
from itertools import product
from math import prod

from ..extraction import key
from ..query import Query
from .integrate import number, Integrator
from .finite_mask import counts, UnsupportedMask

POLICY = 'launch_mean_retained_mask/v1'


class GridAverager:
    def __init__(self, module):
        self.m = module
        view = copy(module)
        self.cta_ids = {a['axis_id'] for c in module.contexts.values() for a in c.axes if a['kind'] == 'CTA'}
        view.coordinate_bindings = {s: v for s, v in module.coordinate_bindings.items() if s not in self.cta_ids}
        # Numerical assertions specialized at CTA 0 cannot prove facts for a
        # different CTA. Selected definition views/branch choices are retained.
        view.contexts = {r: replace(c, condition_facts=(), condition_origins=(),
            coordinate_bindings={s: v for s, v in c.coordinate_bindings.items() if s not in self.cta_ids})
            for r, c in module.contexts.items()}
        self.q = Query(view)
        self.guards, self.cache = {}, {}
        self.selected = {s['condition_ref'] for s in module.selections.values() if s.get('edge') is not None}

    def resolve(self, ref, context):
        origin = self.q.m.contexts[self.m.expression_contexts.get(ref, context)]
        token = (ref, origin.context_id)
        if token not in self.guards:
            self.guards[token] = self.q.resolve(ref, origin, 'work_guard')
        return self.guards[token]

    def uses_cta(self, expr):
        identities = {key(self.m.symbol_objects[s]) for s in self.cta_ids}
        found = []
        self.q.t.stmt_functor.post_order_visit(self.q.t.Evaluate(expr), lambda x:
            found.append(x) if type(x).__name__ in ('Var', 'SizeVar') and key(x) in identities else None)
        return bool(found)

    def apply(self, op, profile):
        q = profile['quantity']
        if (profile['unresolved_fields'] or q['basis'] != 'scalar_invocation' or
                number(profile['work_value_expr']) != 1 or profile.get('election_cardinality') is not None):
            return
        ctx = self.m.contexts[op.execution_context_ref]
        if not any(a['kind'] == 'logical_element' for a in ctx.axes):
            return
        t = self.q.t
        ctas = [dict(axis_id=a['axis_id'], kind='CTA', lower=a['lower'].value,
                     extent=a['extent'].value, step=a['step']) for a in ctx.axes if a['kind'] == 'CTA']
        if not ctas:
            return
        # A removed CTA-dependent branch is not a retained work mask. Do not
        # extrapolate its surviving operations to a different launch path.
        for ref, _ in ctx.source_reachability:
            if ref in self.selected:
                f = self.resolve(ref, ctx.context_id)
                if f.state != 'known' or self.uses_cta(f.value):
                    return
        predicate = t.const(True, 'bool')
        for term in profile['activation_terms']:
            expr = term['expression']
            if term['rule'] == 'resolved_guard':
                f = self.resolve(term['guard_ref'], term['context_ref'])
                if f.state != 'known':
                    return
                expr = f.value if term['polarity'] else t.Not(f.value)
            predicate = t.And(predicate, expr)
        if not self.uses_cta(predicate):
            return
        domains = profile['domains']
        if any(type(number(d[k])) is not int for d in ctas + domains for k in ('lower', 'extent')):
            return
        temporal = [d for d in domains if d['kind'] == 'temporal_loop']
        elements = [d for d in domains if d['kind'] != 'temporal_loop']
        if any(number(d['extent']) <= 0 or d.get('step', 1) != 1 for d in ctas + domains):
            return
        if prod(number(d['extent']) for d in temporal) > 65536:
            return
        # Verify the new expression agrees with the frozen representative mask.
        representative = t.stmt_functor.substitute(predicate, {
            self.m.symbol_objects[s]: t.const(v, str(self.m.symbol_objects[s].dtype))
            for s, v in ctx.coordinate_bindings.items() if s in self.cta_ids})
        active = t.const(True, 'bool')
        for term in profile['activation_terms']:
            active = t.And(active, term['expression'])
        analyzer = self.q.tvm.arith.Analyzer()
        for d in domains:
            analyzer.bind(self.m.symbol_objects[d['axis_id']],
                          self.q.tvm.ir.Range.from_min_extent(d['lower'], d['extent']))
        representative = Integrator(self.m.symbol_objects).substitute(representative, {})
        active = Integrator(self.m.symbol_objects).substitute(active, {})
        if not analyzer.can_prove(analyzer.simplify(representative) == analyzer.simplify(active)):
            return
        cap = profile.get('materialization', {}).get('participant_count')
        ir = self.q.tvm.ir
        token = (ir.structural_hash(predicate), ir.structural_hash(active), tuple((d['axis_id'], number(d['lower']), number(d['extent']))
                 for d in ctas + domains), cap)
        entries = self.cache.setdefault(token, [])
        match = next((v for p, a, v in entries if ir.structural_equal(predicate, p) and
                      ir.structural_equal(active, a)), None)
        if match is None:
            try:
                match = self.scales(predicate, active, ctas, temporal, elements, cap)
            except UnsupportedMask as error:
                match = str(error)
            entries.append((predicate, active, match))
        if isinstance(match, str):
            profile['assumptions'].append(POLICY + ':declined:' + match)
            return
        scales = match['scales']
        if all(v == 1 for v in scales):
            return
        ordinal = t.const(0, 'int64')
        for d in temporal:
            ordinal = ordinal * number(d['extent']) + self.m.symbol_objects[d['axis_id']] - number(d['lower'])
        runs = []
        for i, value in enumerate(scales):
            if not runs or runs[-1][1] != value:
                runs.append((i, value))
        def lookup(lo, hi):
            if hi - lo == 1:
                return t.const(runs[lo][1], 'float64')
            mid = (lo + hi) // 2
            return t.if_then_else(ordinal < runs[mid][0], lookup(lo, mid), lookup(mid, hi))
        profile['grid_average'] = dict(policy=POLICY, predicate=predicate, cta_domains=ctas,
            temporal_domains=temporal, per_round_scales=tuple(scales),
            alignment=match['alignment'],
            ownership='mean_work_distributed_over_representative_active_elements')
        profile['representative_integrand'] = profile['integrand']
        profile['integrand'] = analyzer.simplify(t.Cast('float64', profile['integrand']) * lookup(0, len(runs)))
        profile['assumptions'].append(POLICY)
        q['work_cost_assumptions'] = tuple(q.get('work_cost_assumptions', ())) + (POLICY,)

    def scales(self, predicate, active, ctas, temporal, elements, cap):
        import numpy as np
        ranges = [range(number(d['lower']), number(d['lower']) + number(d['extent'])) for d in temporal]
        integrator = Integrator(self.m.symbol_objects)
        pairs, visits = [], 0
        for point in product(*ranges):
            bindings = dict(zip((d['axis_id'] for d in temporal), point))
            expr = integrator.substitute(predicate, bindings)
            local = integrator.substitute(active, bindings)
            all_counts, n = counts(expr, ctas, elements, self.m.symbol_objects)
            local_counts, m = counts(local, [], elements, self.m.symbol_objects)
            visits += n + m
            if visits > 67108864:
                raise UnsupportedMask('launch_average_formula_budget')
            if cap is not None:
                all_counts, local_counts = np.minimum(all_counts, cap), np.minimum(local_counts, cap)
            target, source = float(all_counts.mean()), int(local_counts[0])
            pairs.append((target, source))
        if any(source == 0 and target > 0 for target, source in pairs):
            target, source = sum(a for a, _ in pairs), sum(b for _, b in pairs)
            if source == 0:
                raise UnsupportedMask('representative_operation_has_no_active_instance')
            # The existing periodic operation owns one mean over this complete
            # temporal domain. Preserve its active support and total work;
            # do not invent executions in representative boundary rounds.
            return dict(scales=[target / source] * len(pairs),
                        alignment='whole_temporal_domain_active_support')
        return dict(scales=[a / b if b else 1. for a, b in pairs], alignment='per_temporal_instance')


def discard_changed_model(profile):
    """A new S6 predicate must not inherit the previous scenario's CTA scale."""
    if 'grid_average' not in profile:
        return profile
    result = dict(profile, quantity=dict(profile['quantity']))
    result.pop('grid_average')
    result['assumptions'] = [a for a in profile['assumptions'] if a != POLICY]
    result['quantity']['work_cost_assumptions'] = tuple(
        a for a in profile['quantity'].get('work_cost_assumptions', ()) if a != POLICY
    ) + ('launch_mean_not_applied_to_changed_model',)
    return result
