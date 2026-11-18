"""Transfer bytes belong to the call, with source-only predication."""
import pytest
from conftest import needs_tilelang
from test_frontend_s3 import api
from test_frontend_s5 import bind, profile
from test_frontend_call_effects import intrin, ptr
from tilesight_for_tilelang.frontend.work.integrate import number

pytestmark = needs_tilelang


def threaded(tvm, t, tx, body):
    iv = t.IterVar(tvm.ir.Range(0, 32), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    return t.AttrStmt(iv, 'thread_extent', 32, body)


@pytest.mark.parametrize('dtype', ['float16', 'float32'])
@pytest.mark.parametrize('helper', ['store16', 'load16', 'load16_evict_first', 'load16_evict_last'])
def test_packed_transfer_is_fixed_bytes_not_elements_and_counts_issuers_once(dtype, helper):
    tvm, t = api()
    src_scope, dst_scope = ('local', 'global') if helper == 'store16' else ('global', 'local')
    src = t.decl_buffer((256,), dtype, name='src', scope=src_scope)
    dst = t.decl_buffer((256,), dtype, name='dst', scope=dst_scope)
    tx, k = t.Var('tx', 'int32'), t.Var('k', 'int32')
    call = t.call_extern('handle', 'tileops::'+helper, ptr(t, dst, 2), ptr(t, src, 1))
    m = bind(threaded(tvm, t, tx, t.For(k, 0, 3, t.ForKind.SERIAL, t.Evaluate(call))),
             (dst,) if dst_scope == 'global' else (src,))
    op = next(o for o in m.operations.values() if o.semantics.get('external_symbol') == 'tileops::'+helper)
    assert op.semantics['completion'] == 'synchronous'
    assert op.semantics['transfer']['value_semantics'] == 'bitwise'
    assert len(op.work['profile_refs']) == 2
    for metric, space in [('read_bytes', src_scope), ('write_bytes', dst_scope)]:
        p = profile(m, op, metric)
        assert number(p['quantity']['value_expr']) == 16
        assert p['quantity']['basis'] == 'scalar_invocation'
        assert p['quantity']['address_space'] == space
        assert number(p['total'].value) == 16 * 32 * 3
    assert len([p for p in m.work_profiles.values() if p['quantity']['metric'].endswith('_bytes')]) == 2
    assert not m.findings


@pytest.mark.parametrize('predicate', [None, True, False, 'thread', 'unknown'])
def test_async_source_predicate_does_not_suppress_destination(predicate):
    tvm, t = api()
    src = t.decl_buffer((256,), 'float16', name='src')
    dst = t.decl_buffer((256,), 'float16', name='dst', scope='shared')
    flag = t.decl_buffer((1,), 'bool', name='flag')
    tx = t.Var('tx', 'int32')
    args = [ptr(t, dst, 2), ptr(t, src, 1), 8]
    if predicate is not None:
        args.append(tx < 16 if predicate == 'thread' else flag[0] if predicate == 'unknown' else t.const(predicate, 'bool'))
    call = intrin(t, '', 'tl.ptx_cp_async', *args)
    m = bind(threaded(tvm, t, tx, t.Evaluate(call)), (src, flag))
    op = next(o for o in m.operations.values() if o.semantics['opcode'] == 'tl.ptx_cp_async')
    assert op.semantics['completion'] == 'asynchronous'
    assert len(op.work['profile_refs']) == 2
    read, write = profile(m, op, 'read_bytes'), profile(m, op, 'write_bytes')
    assert number(write['total'].value) == 32 * 16
    assert write['quantity']['completion_protocol'] == 'cp_async_group'
    assert write['quantity']['false_source_action'] == 'zero_fill_destination'
    if predicate == 'unknown':
        assert read['total'].state == 'unresolved'
        assert op.work['unresolved_fields'] == ['read_bytes_base_quantity_unresolved']
    else:
        expected = 0 if predicate is False else 16 * 16 if predicate == 'thread' else 32 * 16
        assert number(read['total'].value) == expected
        assert not m.findings
        # Address arguments are locators, not additional memory loads/stores.
        assert len([p for p in m.work_profiles.values() if p['quantity']['metric'].endswith('_bytes')]) == 2
    assert write['quantity']['address_space'] == 'shared'
    assert read['quantity']['address_space'] == 'global'


def test_unknown_count_is_not_replaced_by_pointer_extent():
    _, t = api()
    src = t.decl_buffer((8,), 'float16', name='src')
    dst = t.decl_buffer((8,), 'float16', name='dst', scope='shared')
    count = t.decl_buffer((1,), 'int32', name='count')
    call = intrin(t, '', 'tl.ptx_cp_async', ptr(t, dst, 2), ptr(t, src, 1), count[0])
    m = bind(t.Evaluate(call), (src, count))
    op = next(o for o in m.operations.values() if o.semantics['opcode'] == 'tl.ptx_cp_async')
    assert all(q['value_expr'] is None for q in op.work['base_quantities'])
    assert profile(m, op, 'read_bytes')['total'].state == 'unresolved'
    assert profile(m, op, 'write_bytes')['total'].state == 'unresolved'


def test_commit_and_wait_keep_dependency_only_work():
    from tilesight_for_tilelang.frontend import analyze_s3
    from tilesight_for_tilelang.frontend.work.rules import quantities
    _, t = api()
    m = analyze_s3(t.PrimFunc([], t.SeqStmt([
        t.Evaluate(intrin(t, 'handle', 'tirx.ptx_commit_group')),
        t.Evaluate(intrin(t, 'handle', 'tirx.ptx_wait_group', 0))])))
    sync = [o for o in m.operations.values() if o.semantics['kind'] == 'synchronization']
    assert len(sync) == 2
    assert all(quantities(o, m)[:3] == ('dependency_only', [], []) for o in sync)
    assert not m.findings
