"""Exact finite work counts across the Boolean forms emitted by lowering."""
import pytest
from conftest import needs_tilelang
from test_frontend_s3 import api
from tilesight_for_tilelang.frontend.work.integrate import Integrator, number

pytestmark = needs_tilelang


def domain(t, name, n):
    return dict(axis_id=name, lower=t.const(0, 'int32'), extent=t.const(n, 'int32'))


def test_convolution_tail_counts_and_symbolic_per_round():
    _, t = api()
    outer, k, row = [t.Var(n, 'int32') for n in ('outer', 'k', 'row')]
    expr = t.if_then_else(t.bitwise_and(t.const(True, 'bool'), outer * 64 + k < 96),
                         t.const(1, 'int64'), t.const(0, 'int64'))
    symbols = dict(outer=outer, k=k, row=row)
    inner = [domain(t, 'row', 64), domain(t, 'k', 64)]
    i = Integrator(symbols)
    per_round = i.run(expr, inner)
    assert per_round.state == 'known'
    assert number(i.substitute(per_round.value, {'outer': 0})) == 64 * 64
    assert number(i.substitute(per_round.value, {'outer': 1})) == 32 * 64
    result = Integrator(symbols).run(expr, [domain(t, 'outer', 2)] + inner)
    assert number(result.value) == 96 * 64
    assert result.stats['coordinate_visits'] < 200


@pytest.mark.parametrize('operator,expected', [('and', 4), ('or', 16), ('xor', 12), ('not', 8)])
def test_scalar_boolean_bitwise_forms_match_explicit_count(operator, expected):
    _, t = api()
    k = t.Var('k', 'int32')
    a, b = k < 8, k >= 4
    pred = {'and': lambda: t.bitwise_and(a, b), 'or': lambda: t.bitwise_or(a, b),
            'xor': lambda: t.bitwise_xor(a, b), 'not': lambda: t.bitwise_not(a)}[operator]()
    expr = t.if_then_else(pred, t.const(1, 'int64'), t.const(0, 'int64'))
    assert number(Integrator({'k': k}).run(expr, [domain(t, 'k', 16)]).value) == expected


def test_integer_bit_operations_remain_integer_work():
    tvm, t = api()
    k = t.Var('k', 'int32')
    expr = t.Cast('int64', t.bitwise_and(k, 3))
    assert tvm.ir.structural_equal(Integrator({'k': k}).substitute(expr, {}), expr)


def test_unknown_boolean_is_not_assumed_true():
    _, t = api()
    unknown = t.Var('unknown', 'bool')
    expr = t.if_then_else(t.bitwise_and(t.const(True, 'bool'), unknown),
                         t.const(1, 'int64'), t.const(0, 'int64'))
    result = Integrator({}).run(expr, [])
    assert number(result.value) is None


@pytest.mark.parametrize('vary_by_round', [False, True])
def test_weighted_cast_mask_keeps_closed_logical_sum(vary_by_round):
    _, t = api()
    k, i, j = (t.Var(n, 'int32') for n in ('k', 'i', 'j'))
    mask = t.if_then_else(i + 1024 < k * 128 + j, t.const(1, 'int64'), t.const(0, 'int64'))
    weight = t.Cast('float64', k + 1) if vary_by_round else t.const(57 / 64, 'float64')
    expr = t.Cast('float64', mask) * weight
    result = Integrator(dict(k=k, i=i, j=j), budget=8192).run(expr,
        [domain(t, 'k', 9), domain(t, 'i', 128), domain(t, 'j', 128)])
    assert result.state == 'known', result.reason
    # Only k=8 contributes, with j>i: 128*127/2 valid elements.
    assert number(result.value) == pytest.approx(8128 * (9 if vary_by_round else 57 / 64))
    assert result.stats['coordinate_visits'] < 8192


def test_cast_of_mask_does_not_cast_the_aggregate():
    _, t = api()
    i = t.Var('i', 'int32')
    expr = t.Cast('float64', t.if_then_else(i < 3, t.const(2**53 + 1, 'int64'), t.const(0, 'int64')))
    result = Integrator(dict(i=i)).run(expr, [domain(t, 'i', 4)])
    assert number(result.value) == 3 * 2**53


def test_task_specialization_closes_inner_sum_without_enumerating_threads():
    _, t = api()
    tx, task, k = (t.Var(n, 'int32') for n in ('tx', 'task', 'k'))
    # The parity-dependent task count has no polynomial sum. Its thread domain
    # is independent and its inner work is closed once a task is substituted.
    count = 10000 + (task % 2) * 1000
    domains = [domain(t, 'tx', 384), domain(t, 'task', 8),
               dict(domain(t, 'k', 1), extent=count)]
    expr = t.if_then_else(tx < 128, t.Cast('int64', k + 1), t.const(0, 'int64'))
    result = Integrator(dict(tx=tx, task=task, k=k), budget=64).run(expr, domains)
    expected = 128 * sum(n * (n + 1) // 2 for n in [10000, 11000] * 4)
    assert result.state == 'known' and number(result.value) == expected
    assert result.stats['coordinate_visits'] <= 32


def test_task_specialization_preserves_dependent_domain_and_budget():
    _, t = api()
    task, k = (t.Var(n, 'int32') for n in ('task', 'k'))
    domains = [domain(t, 'task', 8), dict(domain(t, 'k', 1), extent=task+1)]
    expr = t.Cast('int64', k % 3)
    exact = Integrator(dict(task=task, k=k)).run(expr, domains)
    assert number(exact.value) == sum(k % 3 for task in range(8) for k in range(task+1))
    limited = Integrator(dict(task=task, k=k), budget=4).run(expr, domains)
    assert limited.state == 'unresolved' and limited.reason == 'integration_coordinate_budget'


def test_formula_cache_keeps_bounds_and_free_coordinate_identity():
    from types import SimpleNamespace
    from tilesight_for_tilelang.frontend.work.profiles import ProfileBuilder
    tvm, t = api()
    k, x, other_x = (t.Var(n, 'int32') for n in ('k', 'x', 'x'))
    builder = object.__new__(ProfileBuilder)
    builder.q = SimpleNamespace(tvm=tvm)
    builder.m = SimpleNamespace(symbol_objects={'k': k})
    builder.budget, builder.formula_cache = 64, {}
    expr = t.Cast('int64', x)
    first = builder.integrate_formula(expr, [domain(t, 'k', 4)])
    same = builder.integrate_formula(t.Cast('int64', x), [domain(t, 'k', 4)])
    changed_bound = builder.integrate_formula(expr, [domain(t, 'k', 8)])
    changed_var = builder.integrate_formula(t.Cast('int64', other_x), [domain(t, 'k', 4)])
    assert same.stats['formula_cache_hit']
    assert not first.stats.get('formula_cache_hit')
    assert not changed_bound.stats.get('formula_cache_hit')
    assert not changed_var.stats.get('formula_cache_hit')
    assert tvm.arith.Analyzer().can_prove(changed_bound.value == first.value * 2)
