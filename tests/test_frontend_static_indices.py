"""Static private indexing is a cost approximation, never a value rewrite."""
import pytest
from conftest import needs_tilelang
from test_frontend_s3 import api
from test_frontend_s5 import bind
from tilesight_for_tilelang.frontend.work.integrate import number
from tilesight_for_tilelang.frontend.work.static_indices import POLICY

pytestmark = needs_tilelang


def build(scope='local', kind='UNROLLED', dynamic=False, escape=False):
    _, t = api()
    a = t.decl_buffer((32,), 'int32', name='a', scope=scope)
    b = t.decl_buffer((8,), 'int32', name='b')
    k = t.Var('k', 'int32')
    index = b[k] if dynamic else k * 2 + 1
    body = t.For(k, 0, 8, getattr(t.ForKind, kind),
                 t.BufferStore(a, k * 2 + 1, [index]))
    if escape:
        body = t.SeqStmt([body, t.Evaluate(t.call_extern('handle', 'unknown_use',
                         t.call_intrin('handle', 'tirx.address_of', a[0])))])
    return bind(body, (a, b))


@pytest.mark.parametrize('kind', ['UNROLLED', 'VECTORIZED'])
def test_static_private_index_is_unpriced_but_identical_numeric_value_is_not(kind):
    m = build(kind=kind)
    omitted = [p for p in m.work_profiles.values() if POLICY in p['assumptions']]
    assert len(omitted) == 2
    assert all(number(p['total'].value) == 0 for p in omitted)
    assert all(p['source_integrand'] is not None and number(p['work_value_expr']) == 1 for p in omitted)
    numeric = [p for p in m.work_profiles.values() if p['quantity']['metric'] == 'integer_ops'
               and POLICY not in p['assumptions']]
    assert len(numeric) == 2 and all(number(p['total'].value) == 8 for p in numeric)
    writes = [p for p in m.work_profiles.values() if p['quantity']['metric'] == 'write_bytes']
    assert len(writes) == 1 and number(writes[0]['total'].value) == 32
    assert not m.findings


@pytest.mark.parametrize('kwargs', [dict(scope='global'), dict(scope='shared'),
    dict(kind='SERIAL'), dict(kind='PARALLEL'), dict(dynamic=True), dict(escape=True)])
def test_runtime_or_nonprivate_indices_keep_cost(kwargs):
    m = build(**kwargs)
    assert not any(POLICY in p['assumptions'] for p in m.work_profiles.values())


def test_model_reprojection_discards_static_proof_and_preserves_new_formula():
    from tilesight_for_tilelang.frontend.work.materialization import project
    _, t = api()
    m = build()
    p = next(p for p in m.work_profiles.values() if POLICY in p['assumptions'])
    changed = dict(p, integrand=t.const(3, 'int64'))
    result = project(changed, m.symbol_objects)
    assert number(result['integrand']) == 3 and 'materialization' not in result
    assert POLICY not in result['assumptions']
    assert POLICY not in result['quantity']['work_cost_assumptions']
    assert POLICY in p['assumptions'] and number(p['integrand']) == 0


def test_thread_coordinate_in_private_index_is_not_static():
    tvm, t = api()
    a = t.decl_buffer((64,), 'int32', name='a', scope='local')
    tx = t.Var('tx', 'int32')
    iv = t.IterVar(tvm.ir.Range(0, 32), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    m = bind(t.AttrStmt(iv, 'thread_extent', 32, t.BufferStore(a, 1, [tx + 1])), (a,))
    assert not any(POLICY in p['assumptions'] for p in m.work_profiles.values())


def borrowed_case(name='tileops::load16', unknown=False, capture=False):
    _, t = api()
    a = t.decl_buffer((32,), 'int32', name='a', scope='local')
    b = t.decl_buffer((32,), 'int32', name='b')
    k = t.Var('k', 'int32')
    def ptr(buffer, index):
        return t.call_intrin('handle', 'tirx.address_of', buffer[index])
    dst, src = (b, a) if name == 'tileops::store16' else (a, b)
    load = t.For(k, 0, 8, t.ForKind.UNROLLED, t.Evaluate(
        t.call_extern('handle', name, ptr(dst, k * 4), ptr(src, k * 4))))
    use = t.For(k, 0, 8, t.ForKind.UNROLLED,
                t.BufferStore(b, a[k * 2 + 1], [k]))
    body = [load, use]
    buffers = [a, b]
    if unknown:
        body.append(t.Evaluate(t.call_extern('handle', 'unknown_use', ptr(a, 0))))
    if capture:
        saved = t.decl_buffer((1,), 'handle', name='saved')
        buffers.append(saved)
        body.append(t.BufferStore(saved, ptr(a, 0), [0]))
    return bind(t.SeqStmt(body), buffers)


@pytest.mark.parametrize('name', ['tileops::load16', 'tileops::load16_evict_first',
                                  'tileops::load16_evict_last', 'tileops::store16'])
def test_known_borrow_keeps_static_indices_without_removing_transfer(name):
    m = borrowed_case(name)
    call = next(o for o in m.operations.values() if o.semantics.get('external_symbol') == name)
    assert dict(call.semantics['pointer_uses']) == {1: 'borrow_until_return', 2: 'borrow_until_return'}
    omitted = [p for p in m.work_profiles.values() if POLICY in p['assumptions']]
    assert len(omitted) == 3 and all(number(p['total'].value) == 0 for p in omitted)
    assert all(m.storages[p['materialization']['storage_ref']]['scope'] == 'local' for p in omitted)
    # Fixed payload and data effects survive; no address or memory operation is erased.
    for metric in ('read_bytes', 'write_bytes'):
        p = next(m.work_profiles[ref] for ref in call.work['profile_refs']
                 if m.work_profiles[ref]['quantity']['metric'] == metric)
        assert number(p['total'].value) == 128
    assert call.semantics['effects'] == [(1, 'write'), (2, 'read')]


@pytest.mark.parametrize('options', [dict(unknown=True), dict(capture=True)])
def test_borrow_does_not_hide_a_second_capturing_or_unknown_use(options):
    m = borrowed_case(**options)
    assert not any(POLICY in p['assumptions'] for p in m.work_profiles.values())


def test_bad_transfer_signature_does_not_acquire_pointer_use_proof():
    from tilesight_for_tilelang.frontend.semantics import describe
    _, t = api()
    call = t.call_extern('handle', 'tileops::load16', 0, 0)
    sem, _ = describe(call)
    assert sem['kind'] == 'unknown' and sem['pointer_uses'] == ()


def test_address_construction_alone_does_not_imply_escape():
    _, t = api()
    a = t.decl_buffer((32,), 'int32', name='a', scope='local')
    k = t.Var('k', 'int32')
    body = t.For(k, 0, 8, t.ForKind.UNROLLED, t.Evaluate(
        t.call_intrin('handle', 'tirx.address_of', a[k * 2 + 1])))
    m = bind(body, (a,))
    omitted = [p for p in m.work_profiles.values() if POLICY in p['assumptions']]
    assert len(omitted) == 2 and all(number(p['total'].value) == 0 for p in omitted)


def test_pointer_alias_requires_a_separate_use_proof():
    _, t = api()
    a = t.decl_buffer((32,), 'int32', name='a', scope='local')
    b = t.decl_buffer((32,), 'int32', name='b')
    alias, k = t.Var('alias', 'handle'), t.Var('k', 'int32')
    ptr = t.call_intrin('handle', 'tirx.address_of', a[0])
    body = t.SeqStmt([t.Bind(alias, ptr),
        t.Evaluate(t.call_extern('handle', 'unknown_use', alias)),
        t.For(k, 0, 8, t.ForKind.UNROLLED, t.BufferStore(b, a[k * 2 + 1], [k]))])
    m = bind(body, (a, b))
    assert not any(POLICY in p['assumptions'] for p in m.work_profiles.values())


def test_synchronous_borrow_fact_cannot_admit_async_retention():
    from tilesight_for_tilelang.frontend.work.static_indices import candidates
    m = borrowed_case()
    call = next(o for o in m.operations.values() if o.semantics.get('external_symbol') == 'tileops::load16')
    call.semantics['completion'] = 'asynchronous'
    assert not candidates(m)
