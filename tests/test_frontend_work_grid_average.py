from types import SimpleNamespace as S
import pytest
tvm = pytest.importorskip('tilelang').tvm
t = tvm.tirx
from tilesight_for_tilelang.frontend.work.grid_average import GridAverager, discard_changed_model, POLICY
from tilesight_for_tilelang.frontend.work.finite_mask import UnsupportedMask
from test_frontend_work_finite_mask import domain
from tilesight_for_tilelang.frontend.contracts import Fact
from tilesight_for_tilelang.frontend.work.integrate import Integrator, number


def averager():
    b, k, i = (t.Var(n, 'int32') for n in ('b', 'k', 'i'))
    a = GridAverager.__new__(GridAverager)
    a.m = S(symbol_objects=dict(b=b, k=k, i=i))
    return a, b, k, i


def test_cap_applies_to_each_cta_before_mean():
    a, b, k, i = averager()
    # CTA counts are [1, 5], cap=3: mean cap is 2, not cap(mean)=3.
    predicate = i < 1 + 4 * b
    scales = a.scales(predicate, i < 1, [domain('b', 2)], [], [domain('i', 8)], 3)
    assert scales['scales'] == [2.]


def test_temporal_rounds_keep_different_scales():
    a, b, k, i = averager()
    scales = a.scales(i < 1 + b + k, i < 1 + k, [domain('b', 2)],
                      [domain('k', 2)], [domain('i', 8)], None)
    assert scales['scales'] == [1.5, 1.25]


def test_missing_representative_event_cannot_be_resurrected():
    a, b, k, i = averager()
    with pytest.raises(UnsupportedMask, match='no_active_instance'):
        a.scales(i < b, i < 0, [domain('b', 2)], [], [domain('i', 8)], None)


def test_partial_boundary_rounds_keep_support_but_conserve_complete_domain_mean():
    a, b, k, i = averager()
    result = a.scales(i < b + k, i < k, [domain('b', 2)], [domain('k', 2)], [domain('i', 8)], None)
    # Source [0,1], launch means [0.5,1.5]: place total 2 on its existing
    # active instance, rather than create an execution in the first round.
    assert result['alignment'] == 'whole_temporal_domain_active_support'
    assert result['scales'] == [2., 2.]
    assert sum(n*s for n, s in zip([0, 1], result['scales'])) == 2


def test_s6_changed_model_discards_previous_scale_and_reports():
    p = dict(grid_average=dict(policy=POLICY), assumptions=[POLICY],
             integrand=t.const(1, 'int64'), quantity=dict(work_cost_assumptions=(POLICY,)))
    updated = discard_changed_model(p)
    assert 'grid_average' not in updated and 'grid_average' in p
    assert updated['integrand'].same_as(p['integrand'])
    assert POLICY not in updated['quantity']['work_cost_assumptions']
    assert 'launch_mean_not_applied_to_changed_model' in updated['quantity']['work_cost_assumptions']


def apply_fixture(selected=False):
    a, b, k, i = averager()
    axis = dict(axis_id='b', kind='CTA', lower=Fact.known(t.IntImm('int32', 0)),
                extent=Fact.known(t.IntImm('int32', 2)), step=1)
    ctx = S(context_id='c', axes=(axis, dict(axis_id='i', kind='logical_element')),
            coordinate_bindings={'b': 0}, source_reachability=(('selected', True),) if selected else ())
    a.m.contexts = {'c': ctx}
    a.q, a.cta_ids, a.cache = S(t=t, tvm=tvm), {'b'}, {}
    a.selected = {'selected'} if selected else set()
    a.resolve = lambda ref, context: Fact.known(t.EQ(b, 0) if ref == 'selected' else i < 1 + b)
    mask = t.if_then_else(i < 1, t.const(1, 'int64'), t.const(0, 'int64'))
    p = dict(quantity=dict(basis='scalar_invocation'), unresolved_fields=[],
             work_value_expr=t.const(1, 'int64'), integrand=mask, activation_expr=mask,
             domains=[dict(domain('i', 8), kind='logical_element')],
             assumptions=[], activation_terms=[dict(rule='resolved_guard', expression=i < 1,
                 guard_ref='mask', context_ref='c', polarity=True)])
    return a, S(execution_context_ref='c'), p, i


def test_applied_average_keeps_representative_inactive_elements_zero():
    a, op, p, i = apply_fixture()
    a.apply(op, p)
    assert POLICY in p['quantity']['work_cost_assumptions']
    assert number(Integrator(a.m.symbol_objects).run(p['integrand'], p['domains']).value) == 1.5
    inactive = t.stmt_functor.substitute(p['integrand'], {i: t.IntImm('int32', 2)})
    assert number(Integrator(a.m.symbol_objects).run(inactive, []).value) == 0
    assert a.m.contexts['c'].coordinate_bindings == {'b': 0}


def test_selected_cta_branch_is_not_extrapolated():
    a, op, p, i = apply_fixture(selected=True)
    a.apply(op, p)
    assert 'grid_average' not in p
    assert number(Integrator(a.m.symbol_objects).run(p['integrand'], p['domains']).value) == 1
