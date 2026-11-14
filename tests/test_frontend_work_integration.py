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
