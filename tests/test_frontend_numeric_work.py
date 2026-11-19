"""Numerical call work remains independent of data values and scheduling."""
import pytest
from conftest import needs_tilelang
from test_frontend_s3 import api
from test_frontend_s5 import bind, profile
from tilesight_for_tilelang.frontend.work.integrate import number

pytestmark = needs_tilelang


def test_reinterpret_has_no_numeric_work_but_keeps_source_operation():
    _, t = api()
    source = t.decl_buffer((1,), 'uint32', name='source')
    dest = t.decl_buffer((1,), 'float32', name='dest')
    m = bind(t.BufferStore(dest,t.reinterpret('float32',source[0]),[0]),(source,dest))
    ops = [o for o in m.operations.values() if o.active and o.semantics['opcode'].endswith('.reinterpret')]
    assert len(ops)==1 and ops[0].work['disposition']=='dependency_only'
    assert not ops[0].work.get('profile_refs')


CASES = [
    ('tl.fast_rcp', 'float32', 'reciprocal_count', 1, 'fast'),
    ('__fdividef', 'float32', 'division_count', 1, 'fast'),
    ('tl.ieee_fdiv', 'float32', 'division_count', 1, 'ieee'),
    ('tl.ieee_add', 'float32', 'flops', 1, 'ieee'),
    ('tl.ieee_mul', 'float32', 'flops', 1, 'ieee'),
    ('tl.min2', 'float16x2', 'min_count', 2, 'packed'),
    ('tl.max2', 'float16x2', 'max_count', 2, 'packed'),
    ('tl.mul2', 'float16x2', 'flops', 2, 'packed'),
    ('tl.abs2', 'float16x2', 'abs_count', 2, 'packed'),
    ('__vcmpgeu2', 'uint32', 'compare_count', 2, 'packed'),
    ('__vcmpeq2', 'uint32', 'compare_count', 2, 'packed'),
]


def call(t, name, dtype, value, rounding='rn'):
    from tilelang import tvm
    scalar = t.const(2, dtype.split('x')[0])
    other = t.Broadcast(scalar, 2) if 'x2' in dtype else scalar
    if name.startswith('__'):
        return t.call_extern(dtype, name, value, other)
    args = [value] if name in ('tl.fast_rcp', 'tl.abs2') else [value, other]
    if name.startswith('tl.ieee_'):
        args.append(rounding)
    return t.call_intrin(dtype, tvm.ir.Op.get(name), *args)


@pytest.mark.parametrize('name,dtype,metric,lanes,mode', CASES)
def test_unknown_inputs_have_per_call_work_and_count_axes_once(name, dtype, metric, lanes, mode):
    tvm, t = api()
    src = t.decl_buffer((32,), dtype, name='src')
    tx, k = t.Var('tx', 'int32'), t.Var('k', 'int32')
    iv = t.IterVar(tvm.ir.Range(0, 32), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    m = bind(t.AttrStmt(iv, 'thread_extent', 32, t.For(k, 0, 3, t.ForKind.SERIAL,
                 t.Evaluate(call(t, name, dtype, src[tx])))), (src,))
    op = next(o for o in m.operations.values() if (o.semantics.get('external_symbol') or o.semantics['opcode']) == name)
    data = next(p for p in op.operands if p.operand_id.endswith('/arg:' + ('1' if name.startswith('__') else '0')))
    assert data.resolved_value.state == 'unresolved'
    assert op.work['disposition'] == 'quantified'
    assert len(op.work['base_quantities']) == 1 and len(op.work['profile_refs']) == 1
    p = profile(m, op, metric)
    assert number(p['quantity']['value_expr']) == lanes
    assert p['quantity']['basis'] == 'scalar_invocation'
    assert p['quantity']['arithmetic_mode'] == mode
    assert number(p['total'].value) == 3 * 32 * lanes
    assert not p['quantity']['covered_axis_ids']
    # The argument's BufferLoad owns memory work. The numerical call adds none.
    reads = [p for p in m.work_profiles.values() if p['quantity']['metric'] == 'read_bytes']
    assert len(reads) == 1 and number(reads[0]['total'].value) == 3 * 32 * 4
    assert not m.findings


@pytest.mark.parametrize('rounding', ['rn', 'rz', 'ru', 'rd'])
def test_ieee_rounding_is_preserved_without_changing_operation_count(rounding):
    _, t = api()
    src = t.decl_buffer((1,), 'float32', name='src')
    m = bind(t.Evaluate(call(t, 'tl.ieee_fdiv', 'float32', src[0], rounding)), (src,))
    op = next(o for o in m.operations.values() if o.semantics['opcode'] == 'tl.ieee_fdiv')
    p = profile(m, op, 'division_count')
    assert p['quantity']['rounding_mode'] == rounding
    assert p['quantity']['rounding_operand_ref'] == op.instance_id + '/arg:2'
    assert number(p['total'].value) == 1
    assert p['quantity']['resource_class_hint'] == 'divide_ieee'


def test_logical_elements_are_not_multiplied_by_threads_for_packed_work():
    tvm, t = api()
    src = t.decl_buffer((64,), 'float16x2', name='src')
    tx, i = t.Var('tx', 'int32'), t.Var('i', 'int32')
    iv = t.IterVar(tvm.ir.Range(0, 32), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    m = bind(t.AttrStmt(iv, 'thread_extent', 32, t.For(i, 0, 64, t.ForKind.PARALLEL,
                  t.Evaluate(call(t, 'tl.mul2', 'float16x2', src[i])))), (src,))
    op = next(o for o in m.operations.values() if o.semantics['opcode'] == 'tl.mul2')
    assert number(profile(m, op, 'flops')['total'].value) == 128
    assert not m.findings


def test_unvalidated_signature_does_not_acquire_work_from_its_name():
    _, t = api()
    src = t.decl_buffer((1,), 'float32', name='src')
    m = bind(t.Evaluate(t.call_extern('float32', '__vcmpeq2', src[0], t.const(1, 'float32'))), (src,))
    op = next(o for o in m.operations.values() if o.semantics.get('external_symbol') == '__vcmpeq2')
    assert op.work['disposition'] == 'unresolved' and not op.work['base_quantities']


def test_w4a16_value_call_has_no_unknown_writes_and_counts_work_once():
    _, t = api()
    word = t.decl_buffer((1,), 'uint32', name='word')
    bias = t.decl_buffer((1,), 'float16', name='bias')
    k = t.Var('k', 'int32')
    call = t.call_extern('float16', 'tileops::w4a16_dequant_word', word[0], bias[0], k, 0)
    m = bind(t.For(k, 0, 4, t.ForKind.SERIAL, t.Evaluate(call)), (word, bias))
    op = next(o for o in m.operations.values() if o.semantics.get('external_symbol') == 'tileops::w4a16_dequant_word')
    assert op.semantics['kind'] == 'compute'
    assert op.semantics['completion'] == 'immediate'
    assert not op.semantics['effects']
    assert op.semantics['value_arguments'] == [1, 2, 3, 4]
    assert number(profile(m, op, 'integer_ops')['total'].value) == 8
    assert number(profile(m, op, 'flops')['total'].value) == 8
    assert number(profile(m, op, 'select_count')['total'].value) == 4
    assert not m.findings


def test_w4a16_wrong_signature_does_not_receive_registered_work():
    _, t = api()
    m = bind(t.Evaluate(t.call_extern('float32', 'tileops::w4a16_dequant_word',
             t.const(0, 'uint32'), t.const(0, 'float16'), 0, 0)))
    op = next(o for o in m.operations.values() if o.semantics.get('external_symbol') == 'tileops::w4a16_dequant_word')
    assert op.semantics['kind'] == 'unknown'
    assert op.work['disposition'] == 'unresolved'
