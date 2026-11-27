import pytest
import numpy as np
tvm = pytest.importorskip('tilelang').tvm
t = tvm.tirx
from tilesight_for_tilelang.frontend.work.finite_mask import counts, UnsupportedMask


def domain(axis, extent):
    return dict(axis_id=axis, lower=t.IntImm('int32', 0), extent=t.IntImm('int32', extent), step=1)


def test_correlated_mask_counts_keep_ctas_separate_and_unreferenced_elements():
    b, i, j = (t.Var(n, 'int32') for n in ('b', 'i', 'j'))
    expr = t.And(i + b >= 1, i + b < 5)
    got, visits = counts(expr, [domain('b', 4)], [domain('i', 4), domain('j', 3)], dict(b=b, i=i, j=j))
    np.testing.assert_array_equal(got, [9, 12, 9, 6])
    assert visits == 16


def test_integer_division_mask_matches_scalar_reference():
    b, i = t.Var('b', 'int32'), t.Var('i', 'int32')
    expr = ((b // 3 + i % 3) < 4)
    got, _ = counts(expr, [domain('b', 12)], [domain('i', 17)], dict(b=b, i=i))
    assert list(got) == [sum(bv // 3 + iv % 3 < 4 for iv in range(17)) for bv in range(12)]


def test_opaque_memory_is_not_executed():
    i = t.Var('i', 'int32')
    with pytest.raises(UnsupportedMask):
        counts(t.decl_buffer((4,), 'int32')[i] > 0, [], [domain('i', 4)], dict(i=i))


def test_wrapping_cast_is_not_treated_as_value_preserving():
    i = t.Var('i', 'int32')
    with pytest.raises(UnsupportedMask):
        counts(t.Cast('int8', i) > 0, [], [domain('i', 256)], dict(i=i))


def test_unbound_coordinate_and_budget_decline_optional_evaluation():
    i, j = t.Var('i', 'int32'), t.Var('j', 'int32')
    with pytest.raises(UnsupportedMask):
        counts(i < j, [], [domain('i', 4)], dict(i=i))
    with pytest.raises(UnsupportedMask, match='budget'):
        counts(i % 3 == 0, [], [domain('i', 1024)], dict(i=i), budget=64)
