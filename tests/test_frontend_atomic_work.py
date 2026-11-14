"""Scalar atomic work counts updates and traffic, not contention or simulation."""
import pytest
from conftest import needs_tilelang
from test_frontend_s3 import api
from test_frontend_s5 import bind, profile
from test_frontend_call_effects import intrin, ptr
from test_frontend_transfer_work import threaded
from tilesight_for_tilelang.frontend.work.integrate import number

pytestmark = needs_tilelang


@pytest.mark.parametrize('dtype,width', [('int32', 4), ('float32', 4), ('int64', 8)])
@pytest.mark.parametrize('order', [None, 0])
def test_unknown_atomic_value_keeps_work_and_counts_issuer_domain_once(dtype, width, order):
    tvm, t = api()
    target = t.decl_buffer((1,), dtype, name='target', scope='shared')
    src = t.decl_buffer((32,), dtype, name='src')
    tx, k = t.Var('tx', 'int32'), t.Var('k', 'int32')
    args = [ptr(t, target, 3), src[tx]] + ([] if order is None else [order])
    call = intrin(t, 'handle', 'tl.atomic_max_elem_op', *args)
    m = bind(threaded(tvm, t, tx, t.For(k, 0, 3, t.ForKind.SERIAL,
             t.IfThenElse(tx < 8, t.Evaluate(call), None))), (src,))
    op = next(o for o in m.operations.values() if o.semantics['opcode'] == 'tl.atomic_max_elem_op')
    assert op.operands[1].resolved_value.state == 'unresolved'
    assert op.semantics['effects'] == [(0, 'read_write')]
    assert len(op.work['profile_refs']) == 3
    for metric, amount in [('read_bytes', width), ('write_bytes', width), ('atomic_update_count', 1)]:
        p = profile(m, op, metric)
        assert number(p['quantity']['value_expr']) == amount
        assert number(p['total'].value) == 3 * 8 * amount
        assert p['quantity']['basis'] == 'scalar_invocation'
        assert p['quantity']['address_space'] == 'shared'
        assert p['quantity']['atomic_operation'] == 'max'
    assert profile(m, op, 'atomic_update_count')['quantity']['resource_class_hint'] == 'atomic_without_contention'
    input_reads = [p for p in m.work_profiles.values() if p['quantity']['metric'] == 'read_bytes'
                   and p['quantity']['address_space'] == 'global']
    assert len(input_reads) == 1 and number(input_reads[0]['total'].value) == 3 * 8 * width
    assert not m.findings


def test_atomic_in_logical_domain_is_not_multiplied_by_cta_threads():
    tvm, t = api()
    target = t.decl_buffer((1,), 'int32', name='target', scope='shared')
    tx, i = t.Var('tx', 'int32'), t.Var('i', 'int32')
    call = intrin(t, 'handle', 'tl.atomic_max_elem_op', ptr(t, target, 3), i)
    m = bind(threaded(tvm, t, tx, t.For(i, 0, 64, t.ForKind.PARALLEL, t.Evaluate(call))))
    op = next(o for o in m.operations.values() if o.semantics['opcode'] == 'tl.atomic_max_elem_op')
    assert number(profile(m, op, 'atomic_update_count')['total'].value) == 64
    assert number(profile(m, op, 'write_bytes')['total'].value) == 64 * 4
    assert not m.findings


def test_unresolved_target_index_does_not_change_known_scalar_width():
    _, t = api()
    target = t.decl_buffer((256,), 'float64', name='target', scope='shared')
    index = t.decl_buffer((1,), 'int32', name='index')
    address = intrin(t, 'handle', 'tl.access_ptr', target[index[0]], 1, 3)
    call = intrin(t, 'handle', 'tl.atomic_max_elem_op', address, t.const(1, 'float64'))
    m = bind(t.Evaluate(call), (index,))
    op = next(o for o in m.operations.values() if o.semantics['opcode'] == 'tl.atomic_max_elem_op')
    assert number(profile(m, op, 'read_bytes')['total'].value) == 8
    assert number(profile(m, op, 'write_bytes')['total'].value) == 8
    assert number(profile(m, op, 'atomic_update_count')['total'].value) == 1


def test_unregistered_atomic_signature_is_not_priced_by_name():
    _, t = api()
    target = t.decl_buffer((1,), 'int32', name='target', scope='shared')
    call = intrin(t, 'handle', 'tl.atomic_max_elem_op', ptr(t, target, 3), t.const(True, 'bool'))
    m = bind(t.Evaluate(call))
    op = next(o for o in m.operations.values() if o.semantics['opcode'] == 'tl.atomic_max_elem_op')
    assert op.work['disposition'] == 'unresolved' and not op.work['profile_refs']


@pytest.mark.parametrize('name', ['tl.atomic_add_elem_op', 'tl.atomic_add_ret_elem_op'])
def test_existing_atomic_add_work_keeps_its_contract(name):
    tvm, t = api()
    target = t.decl_buffer((1,), 'float32', name='target', scope='shared')
    tx = t.Var('tx', 'int32')
    call = intrin(t, 'float32', name, ptr(t, target, 3), t.const(1, 'float32'))
    m = bind(threaded(tvm, t, tx, t.Evaluate(call)))
    op = next(o for o in m.operations.values() if o.semantics['opcode'] == name)
    assert op.work['rule_ref'] == 'source_work_rules/v1'
    assert len(op.work['profile_refs']) == 3
    assert number(profile(m, op, 'read_bytes')['total'].value) == 128
    assert number(profile(m, op, 'write_bytes')['total'].value) == 128
    assert number(profile(m, op, 'atomic_update_count')['total'].value) == 32
    assert not m.findings
