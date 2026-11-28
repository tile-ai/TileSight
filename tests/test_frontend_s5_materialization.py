from types import SimpleNamespace as S

import pytest

tvm = pytest.importorskip('tilelang').tvm
t = tvm.tirx

from tilesight_for_tilelang.frontend.contracts import Fact
from tilesight_for_tilelang.frontend.work.integrate import Integrator, number
from tilesight_for_tilelang.frontend.work.materialization import eligibility, priced_formula, project, POLICY, VECTOR_POLICY


def fixture():
    k, i = t.Var('k', 'int32'), t.Var('i', 'int32')
    domains = [dict(axis_id='k', lower=t.IntImm('int32', 0), extent=t.IntImm('int32', 2), step=1),
               dict(axis_id='i', lower=t.IntImm('int32', 0), extent=t.IntImm('int32', 64), step=1)]
    profile = dict(domains=domains, integrand=t.if_then_else(k > 0, t.IntImm('int64', 1), t.IntImm('int64', 0)),
                   unresolved_fields=[], quantity=dict(metric='integer_ops', basis='scalar_invocation',
                   value_expr=t.IntImm('int64', 1)), assumptions=[])
    policy = dict(policy=POLICY, participant_count=32, logical_axis_ids=('i',))
    return k, i, profile, policy, {'k': k, 'i': i}


def test_cap_is_per_round_before_averaging_and_keeps_coordinate_domain():
    k, i, p, policy, symbols = fixture()
    # Source counts [0, 64]; priced counts [0, 32], mean 16, not cap(mean)=32.
    result = priced_formula(p, policy, symbols)
    assert result is not None
    assert number(Integrator(symbols).run(result, p['domains']).value) == 32
    assert number(Integrator(symbols).run(p['integrand'], p['domains']).value) == 64
    first = t.stmt_functor.substitute(result, {k: t.IntImm('int32', 0)})
    assert number(Integrator(symbols).run(first, p['domains'][1:]).value) == 0
    assert [d['axis_id'] for d in p['domains']] == ['k', 'i']


def test_partial_logical_activation_counts_only_possible_materializations():
    k, i, p, policy, symbols = fixture()
    p['integrand'] = t.if_then_else(i < 5 + k * 40, t.IntImm('int64', 1), t.IntImm('int64', 0))
    result = priced_formula(p, policy, symbols)
    assert result is not None
    assert number(Integrator(symbols).run(result, p['domains']).value) == pytest.approx(5 + 32)
    # In the first round, i=10 is inactive. Pricing cannot give it fractional work.
    inactive = t.stmt_functor.substitute(result, {k: t.IntImm('int32', 0), i: t.IntImm('int32', 10)})
    assert number(Integrator(symbols).run(inactive, []).value) == 0


def test_s6_changed_model_reprices_new_formula_without_reusing_source_count():
    k, i, p, policy, symbols = fixture()
    p['materialization'] = policy
    p['integrand'] = t.IntImm('int64', 1)  # New S6 model selects both rounds.
    updated = project(p, symbols)
    assert number(Integrator(symbols).run(updated['integrand'], p['domains']).value) == 64
    assert number(p['integrand']) == 1


def test_unknown_changed_model_domain_retains_literal_work_and_reports_declined_policy():
    k, i, p, policy, symbols = fixture()
    p['materialization'] = policy
    p['quantity']['work_cost_assumptions'] = (POLICY,)
    p['domains'][0]['extent'] = t.Var('unknown', 'int32')
    updated = project(p, symbols)
    assert 'materialization' not in updated
    assert updated['integrand'].same_as(p['integrand'])
    assert POLICY not in updated['quantity']['work_cost_assumptions']
    assert p['quantity']['work_cost_assumptions'] == (POLICY,)


@pytest.mark.parametrize('kind', [t.ForKind.PARALLEL, t.ForKind.VECTORIZED])
@pytest.mark.parametrize('operand,expected', [('invariant', True), ('logical', False),
                                             ('memory', False), ('unresolved', False),
                                             ('float', False), ('opaque', False)])
def test_only_proven_pure_integer_logical_invariance_is_admitted(operand, expected, kind):
    k, i, p, policy, symbols = fixture()
    value = {'invariant': k % 2, 'logical': i % 2,
             'memory': t.decl_buffer((64,), 'int32')[i], 'unresolved': None,
             'float': t.FloatImm('float32', 2.), 'opaque': t.Var('state', 'int32')}[operand]
    fact = Fact.known(value) if value is not None else Fact('unresolved', reason='runtime')
    op = S(semantics=dict(kind='compute', effects=()), result_specs=({'dtype': 'int32'},),
           execution_context_ref='c', operands=[S(resolved_value=fact, expr_ref='operand')],
           participants=Fact.known(dict(count=Fact.known(32))))
    context = S(axes=[dict(kind='logical_element', axis_id='i', source_kind=str(kind)),
                      dict(kind='temporal_loop', axis_id='k')])
    module = S(contexts={'c': context}, symbol_objects=symbols)
    admitted = eligibility(op, module, p)
    assert (admitted is not None) == expected
    if expected:
        assert admitted['materialization_limit'] == (1 if kind == t.ForKind.VECTORIZED else 32)
        other = t.ForKind.PARALLEL if kind == t.ForKind.VECTORIZED else t.ForKind.VECTORIZED
        context.axes.append(dict(kind='logical_element', axis_id='j', source_kind=str(other)))
        assert eligibility(op, module, p) is None


def test_vector_materialization_preserves_physical_threads_and_inactive_lanes():
    k, i, p, policy, symbols = fixture()
    tx = t.Var('tx', 'int32')
    symbols['tx'] = tx
    p['domains'].insert(1, dict(axis_id='tx', lower=t.IntImm('int32', 0),
                              extent=t.IntImm('int32', 32), step=1))
    p['integrand'] = t.if_then_else((tx < 8) & (k > 0) & (i < 4),
                                  t.IntImm('int64', 1), t.IntImm('int64', 0))
    policy.update(policy=VECTOR_POLICY, materialization_limit=1)
    priced = priced_formula(p, policy, symbols)
    assert number(Integrator(symbols).run(p['integrand'], p['domains']).value) == 32
    assert number(Integrator(symbols).run(priced, p['domains']).value) == 8
    p['materialization'] = policy
    p['quantity']['work_cost_assumptions'] = (VECTOR_POLICY,)
    p['assumptions'] = [VECTOR_POLICY]
    changed = project(p, symbols)
    assert number(Integrator(symbols).run(changed['integrand'], p['domains']).value) == 8
    policy['operand_refs'] = ('changed',)
    invalid = project(p, symbols, changed_operands={'changed'})
    assert VECTOR_POLICY not in invalid['quantity']['work_cost_assumptions']
    assert VECTOR_POLICY not in invalid['assumptions']


def test_changed_operand_cannot_reuse_previous_invariance_proof():
    k, i, p, policy, symbols = fixture()
    p['materialization'] = dict(policy, operand_refs=('changed',))
    p['quantity']['work_cost_assumptions'] = (POLICY,)
    result = project(p, symbols, changed_operands={'changed'})
    assert 'materialization' not in result
    assert result['integrand'].same_as(p['integrand'])
    assert 'tile_invariant_materialization_proof_invalidated' in result['quantity']['work_cost_assumptions']
