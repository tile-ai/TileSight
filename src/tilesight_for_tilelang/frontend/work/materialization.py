"""Explicit per-thread materialization of tile-invariant integer expressions.

This changes priced work, not source operation identity or execution conditions.
All integration below consumes frozen formulas; it never evaluates kernel state.
"""
from itertools import product
from math import prod

from ..extraction import key
from .integrate import Integrator, number


POLICY = 'tile_invariant_integer_per_thread/v1'
VECTOR_POLICY = 'vector_invariant_integer_per_thread/v1'


def eligibility(op, module, profile):
    from tilelang import tvm
    t = tvm.tirx
    q = profile['quantity']
    if (op.semantics['kind'] != 'compute' or op.semantics.get('effects') or
            q['metric'] != 'integer_ops' or q['basis'] != 'scalar_invocation' or
            number(q['value_expr']) != 1 or profile['unresolved_fields']):
        return None
    if not op.result_specs:
        return None
    if any(not str(x['dtype']).startswith(('int', 'uint')) or
           tvm.DataType(x['dtype']).lanes != 1 for x in op.result_specs):
        return None
    ctx = module.contexts[op.execution_context_ref]
    logical = [a for a in ctx.axes if a['kind'] == 'logical_element']
    kinds = {a.get('source_kind') for a in logical}
    vector = kinds == {str(t.ForKind.VECTORIZED)}
    if not logical or kinds not in ({str(t.ForKind.PARALLEL)}, {str(t.ForKind.VECTORIZED)}):
        return None
    if op.participants.state != 'known' or not isinstance(op.participants.value, dict):
        return None
    participants = op.participants.value.get('count')
    if participants is None or participants.state != 'known' or participants.value <= 0:
        return None
    forbidden = {key(module.symbol_objects[a['axis_id']]) for a in logical}
    coordinates = {key(module.symbol_objects[a['axis_id']]) for a in ctx.axes}
    pure_integer_calls = {'bitwise_and', 'bitwise_or', 'bitwise_xor', 'bitwise_not',
                          'shift_left', 'shift_right'}
    unsafe = []
    for operand in op.operands:
        fact = operand.resolved_value
        if fact.state != 'known' or fact.value is None or not hasattr(fact.value, 'dtype'):
            return None
        if not str(fact.value.dtype).startswith(('int', 'uint', 'bool')) or tvm.DataType(fact.value.dtype).lanes != 1:
            return None
        def inspect(node):
            if type(node).__name__ == 'BufferLoad':
                unsafe.append(node)
            elif type(node).__name__ == 'Call' and str(getattr(node.op, 'name', '')).rsplit('.', 1)[-1] not in pure_integer_calls:
                unsafe.append(node)
            elif type(node).__name__ in ('Var', 'SizeVar') and (key(node) in forbidden or key(node) not in coordinates):
                unsafe.append(node)
        t.stmt_functor.post_order_visit(t.Evaluate(fact.value), inspect)
    if unsafe or not op.operands:
        return None
    # Parallel domains cover the actor's tile; vector domains remain inside
    # each physical thread. Cap the latter at ONE per physical point, not at
    # the actor size a second time. Mixed domain ownership is left literal.
    return dict(policy=VECTOR_POLICY if vector else POLICY, participant_count=int(participants.value),
                materialization_limit=1 if vector else int(participants.value),
                logical_axis_ids=tuple(a['axis_id'] for a in logical),
                operand_refs=tuple(p.expr_ref for p in op.operands),
                proof='pure_resolved_integer_operands_independent_of_logical_axes',
                counting=('min(active_vector_elements, 1) per physical/temporal instance' if vector else
                          'min(active_logical_elements, participant_count) per temporal instance'))


def priced_formula(profile, policy, symbols, *, budget=65536, integrate=None):
    """Return a priced integrand on the SAME domain, or decline the approximation.

    Capping precedes temporal averaging. A per-round scale preserves the
    original predicate: inactive logical coordinates never acquire work.
    """
    from tilelang import tvm
    t = tvm.tirx
    domains = profile['domains']
    logical = [d for d in domains if d['axis_id'] in policy['logical_axis_ids']]
    outer = [d for d in domains if d['axis_id'] not in policy['logical_axis_ids']]
    # No inferred rectangularization of correlated or symbolic domains.
    if any(number(d['lower']) is None or number(d['extent']) is None or
           number(d['extent']) <= 0 or d.get('step', 1) != 1 for d in domains):
        return None
    volume = prod(int(number(d['extent'])) for d in logical)
    limit = policy.get('materialization_limit', policy['participant_count'])
    if volume <= limit:
        return None
    run = integrate or (lambda expr, ds: Integrator(symbols, budget).run(expr, ds))
    source = profile['integrand']
    direct = run(source, logical)
    direct_value = number(direct.value) if direct.state == 'known' else None
    if direct_value is not None:
        if direct_value <= limit:
            return source
        return tvm.arith.Analyzer().simplify(t.Cast('float64', source) * (limit / direct_value))
    cardinality = prod(int(number(d['extent'])) for d in outer)
    if cardinality > budget:
        return None
    values, visits = [], 0
    ranges = [range(int(number(d['lower'])), int(number(d['lower']) + number(d['extent']))) for d in outer]
    integrator = Integrator(symbols, budget)
    for point in product(*ranges):
        expr = integrator.substitute(source, dict(zip((d['axis_id'] for d in outer), point)))
        amount = run(expr, logical)
        visits += amount.stats.get('coordinate_visits', 0)
        value = number(amount.value) if amount.state == 'known' else None
        if value is None or value < 0 or visits > budget:
            return None
        values.append(min(value, limit) / value if value > 0 else 1.)
    # Compact equal runs, then build a balanced lookup rather than a deep chain.
    runs = []
    for i, value in enumerate(values):
        if not runs or value != runs[-1][1]:
            runs.append([i, value])
    ordinal = t.const(0, 'int64')
    for d in outer:
        ordinal = ordinal * int(number(d['extent'])) + symbols[d['axis_id']] - int(number(d['lower']))
    def tree(lo, hi):
        if hi - lo == 1:
            return t.const(runs[lo][1], 'float64')
        mid = (lo + hi) // 2
        return t.if_then_else(ordinal < runs[mid][0], tree(lo, mid), tree(mid, hi))
    return tvm.arith.Analyzer().simplify(t.Cast('float64', source) * tree(0, len(runs)))


def apply(builder, op, profile):
    policy = eligibility(op, builder.m, profile)
    if policy is None:
        return
    priced = priced_formula(profile, policy, builder.m.symbol_objects,
                            budget=builder.budget, integrate=builder.integrate_formula)
    if priced is None:
        return
    profile['materialization'] = policy
    profile['source_integrand'] = profile['integrand']
    profile['integrand'] = priced
    profile['assumptions'].append(policy['policy'])
    profile['quantity']['work_cost_assumptions'] = tuple(
        profile['quantity'].get('work_cost_assumptions', ())) + (policy['policy'],)


def project(profile, symbols, *, budget=65536, changed_operands=()):
    """Reprice a changed S6 formula under the already-authorized S5 policy."""
    from .shared_indices import discard_changed_model as discard_shared_address
    profile = discard_shared_address(profile)
    policy = profile.get('materialization')
    if policy is None:
        return profile
    from .static_indices import POLICY as STATIC_INDEX_POLICY, discard_changed_model
    if policy['policy'] == STATIC_INDEX_POLICY:
        return discard_changed_model(profile)
    profile = dict(profile, quantity=dict(profile['quantity']))
    source = profile['integrand']
    invalidated = bool(set(policy.get('operand_refs', ())) & set(changed_operands))
    priced = None if invalidated else priced_formula(profile, policy, symbols, budget=budget)
    profile['source_integrand'] = source
    if priced is not None:
        profile['integrand'] = priced
    else:
        # A model may change a rectangular source domain into a symbolic one.
        # Retain literal model work; never reuse the old scenario's capped work.
        profile.pop('materialization', None)
        profile['assumptions'] = [a for a in profile.get('assumptions', ()) if a != policy['policy']]
        profile['quantity']['work_cost_assumptions'] = tuple(
            a for a in profile['quantity'].get('work_cost_assumptions', ()) if a != policy['policy']
        ) + (('tile_invariant_materialization_proof_invalidated' if invalidated else
              'tile_invariant_materialization_not_applied_to_changed_model_domain'),)
    return profile
