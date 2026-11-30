"""Shared address pricing preserves execution, memory work and source facts."""
import pytest

from conftest import needs_tilelang
from test_frontend_s3 import api
from test_frontend_s5 import bind
from tilesight_for_tilelang.frontend.work.integrate import number
from tilesight_for_tilelang.frontend.work.shared_indices import POLICY

pytestmark = needs_tilelang


def build(index=None, *, scope='shared', kind='UNROLLED', guard=False, numeric=False, escape=False):
    tvm, t = api()
    tx, j = t.Var('tx', 'int32'), t.Var('j', 'int32')
    a = t.decl_buffer((65536,), 'int32', name='a', scope=scope)
    data = t.decl_buffer((32,), 'int32', name='data')
    expr = (index or (lambda tx, j, data: tx * 8 + j))(tx, j, data)
    store = t.BufferStore(a, expr if numeric else 1, [expr])
    if guard:
        store = t.IfThenElse(j < tx, store, None)
    loop = t.For(j, 0, 8, getattr(t.ForKind, kind), store)
    if escape:
        loop = t.SeqStmt([loop, t.Evaluate(t.call_extern('handle', 'unknown_use',
            t.call_intrin('handle', 'tirx.address_of', a[0])))])
    iv = t.IterVar(tvm.ir.Range(0, 32), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    return bind(t.AttrStmt(iv, 'thread_extent', 32, loop), (a, data))


def priced(m):
    return [p for p in m.work_profiles.values() if POLICY in p['assumptions']]


def test_shared_offset_is_unpriced_base_reused_memory_and_numeric_work_unchanged():
    m = build(numeric=True)
    selected = priced(m)
    assert len(selected) == 2
    assert sorted(number(p['total'].value) for p in selected) == [0, 32]
    writes = [p for p in m.work_profiles.values() if p['quantity']['metric'] == 'write_bytes']
    assert sum(number(p['total'].value) for p in writes) == 32 * 8 * 4
    other = [p for p in m.work_profiles.values() if p['quantity']['metric'] == 'integer_ops'
             and POLICY not in p['assumptions']]
    assert len(other) == 2 and all(number(p['total'].value) == 256 for p in other)
    assert all(number(p['work_value_expr']) == 1 and p['source_integrand'] is not None for p in selected)


@pytest.mark.parametrize('kwargs', [dict(scope='global'), dict(scope='local'), dict(kind='SERIAL'),
    dict(kind='PARALLEL'),
    dict(index=lambda tx, j, data: data[tx] + j),
    dict(index=lambda tx, j, data: tx + j * j)])
def test_unproved_or_different_scope_does_not_acquire_shared_pricing(kwargs):
    assert not priced(build(**kwargs))


def test_large_hidden_offset_and_cancellation_are_not_folded():
    for fn in (lambda tx, j, data: (tx * 8 + 40000) + j,
               lambda tx, j, data: (tx * 8 + 40000) + (j - 40000)):
        ps = priced(build(fn))
        # Invariant subexpressions can still be reused; no expression is free.
        assert ps and all(number(p['total'].value) > 0 for p in ps)
        assert not any(e['fixed_offset'] for p in ps for e in p['shared_address_materialization']['evidence'])


def test_nonlinear_root_still_allows_independent_base_reuse():
    m = build(lambda tx, j, data: (tx // 4) + j * j)
    ps = priced(m)
    assert len(ps) == 1 and number(ps[0]['total'].value) == 32
    assert not ps[0]['shared_address_materialization']['evidence'][0]['fixed_offset']


def test_other_call_using_same_storage_does_not_change_direct_address_proof():
    # No private-allocation assumption: an unrelated external use of the
    # shared buffer does not change the pure expression tx*8+j.
    assert sorted(number(p['total'].value) for p in priced(build(escape=True))) == [0, 32]


def test_vector_reuse_is_not_divided_twice():
    m = build(kind='VECTORIZED')
    ints = [p for p in m.work_profiles.values() if p['quantity']['metric'] == 'integer_ops']
    assert sorted(number(p['total'].value) for p in ints) == [0, 32]


def test_retained_activation_dependent_on_unroll_axis_declines_pricing():
    from tilesight_for_tilelang.frontend.work.profiles import ProfileBuilder
    from tilesight_for_tilelang.frontend.work.shared_indices import apply
    _, t = api()
    m = build()
    p = priced(m)[0]
    axis = p['shared_address_materialization']['evidence'][0]['finite_axes'][0][0]
    guard = m.symbol_objects[axis] < 4
    probe = dict(p, quantity=dict(p['quantity']), assumptions=[],
                 activation_expr=t.if_then_else(guard, 1, 0),
                 integrand=t.if_then_else(guard, 1, 0))
    probe.pop('shared_address_materialization')
    apply(ProfileBuilder(m), m.operations[p['instance_ref']], probe)
    assert 'shared_address_materialization' not in probe


def test_narrowing_or_signedness_cast_declines_entire_address_proof():
    _, t = api()
    for target in ('int16', 'uint32'):
        m = build(lambda tx, j, data: t.Cast('int32', t.Cast(target, tx * 8 + j)))
        assert not priced(m)


def test_s6_model_change_invalidates_shared_proof_without_reusing_old_work():
    from tilesight_for_tilelang.frontend.work.materialization import project
    _, t = api()
    m = build()
    p = priced(m)[0]
    updated = project(dict(p, integrand=t.const(3, 'int64')), m.symbol_objects)
    assert number(updated['integrand']) == 3
    assert 'shared_address_materialization' not in updated
    assert POLICY not in updated['quantity']['work_cost_assumptions']
    assert POLICY in p['assumptions'] and 'shared_address_materialization' in p
