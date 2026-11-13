"""S1 call descriptions must not corrupt unrelated S3 definitions."""
import pytest

from conftest import needs_tilelang
from tilesight_for_tilelang.frontend import analyze_s3
from tilesight_for_tilelang.frontend.semantics import describe

pytestmark = needs_tilelang


def api():
    from tilelang import tvm
    return tvm.tirx


def analyze(t, body, buffers):
    return analyze_s3(t.PrimFunc([b.data for b in buffers], body,
                                buffer_map={b.data: b for b in buffers}))


def store_value(m):
    op = [o for o in m.operations.values() if o.semantics['opcode'] == 'buffer_store'][-1]
    return next(p.resolved_value for p in op.operands if p.operand_id.endswith('/value'))


def intrin(t, dtype, name, *args):
    from tilelang import tvm
    return t.call_intrin(dtype, tvm.ir.Op.get(name), *args)


def ptr(t, buffer, mask):
    return intrin(t, 'handle', 'tl.access_ptr', buffer[0], 1, mask)


@pytest.mark.parametrize('name', ['tl.fast_rcp', 'tl.ieee_fdiv', '__fdividef', 'tl.min2', 'tl.max2',
                                  'tl.ieee_add', 'tl.ieee_mul', 'tl.abs2', 'tl.mul2'])
def test_numeric_calls_preserve_exposed_memory_and_numerical_provenance(name):
    t = api()
    state = t.decl_buffer((1,), 'float32', name='state', scope='local')
    data = t.decl_buffer((1,), 'float32', name='data')
    out = t.decl_buffer((1,), 'float32', name='out')
    v = data[0]
    if name == '__fdividef':
        call = t.call_extern('float32', name, v, t.const(2, 'float32'))
    elif name == 'tl.abs2':
        call = intrin(t, 'float32x2', name, t.Broadcast(v, 2))
    elif name in ('tl.min2', 'tl.max2', 'tl.mul2'):
        call = intrin(t, 'float32x2', name, t.Broadcast(v, 2), t.Broadcast(t.const(2, 'float32'), 2))
    elif name in ('tl.ieee_fdiv', 'tl.ieee_add', 'tl.ieee_mul'):
        call = intrin(t, 'float32', name, v, t.const(2, 'float32'), 'rn')
    else:
        call = intrin(t, 'float32', name, v)
    m = analyze(t, t.SeqStmt([t.BufferStore(state, t.const(7, 'float32'), [0]),
        t.Evaluate(ptr(t, state, 3)), t.Evaluate(call), t.BufferStore(out, state[0], [0])]), (data, out))
    assert not [d for d in m.definitions.values() if d.kind == 'effect']
    assert store_value(m).state == 'known' and float(store_value(m).value) == 7
    expression = next(e for e in m.expressions.values() if e.opcode == 'Call' and str(e.raw) == str(call))
    from tilesight_for_tilelang.frontend.query import Query
    from tilesight_for_tilelang.frontend.attribution import AttributionQuery
    ctx = m.contexts[m.expression_contexts[expression.expr_id]]
    fact = AttributionQuery(Query(m)).get(expression.expr_id, ctx)
    assert fact['complete'] and fact['data_refs']
    assert describe(call)[0]['completion'] == 'immediate'


@pytest.mark.parametrize('predicate', [None, True, False])
def test_async_copy_only_changes_destination_and_keeps_zero_fill_contract(predicate):
    t = api()
    src = t.decl_buffer((8,), 'float16', name='src')
    dst = t.decl_buffer((8,), 'float16', name='dst', scope='shared')
    state = t.decl_buffer((1,), 'int32', name='state', scope='local')
    out = t.decl_buffer((1,), 'int32', name='out')
    args = [ptr(t, dst, 2), ptr(t, src, 1), 8]
    if predicate is not None:
        args.append(t.const(predicate, 'bool'))
    call = intrin(t, '', 'tl.ptx_cp_async', *args)
    m = analyze(t, t.SeqStmt([t.BufferStore(state, 7, [0]), t.Evaluate(ptr(t, state, 3)),
        t.Evaluate(call), t.BufferStore(out, state[0], [0])]), (src, out))
    effects = [d for d in m.definitions.values() if d.kind == 'effect']
    assert {m.storages[d.symbol_ref]['name'] for d in effects} == {'dst'}
    assert store_value(m).state == 'known' and int(store_value(m).value) == 7
    op = next(o for o in m.operations.values() if o.semantics['opcode'] == 'tl.ptx_cp_async')
    assert op.semantics['completion'] == 'asynchronous'
    assert op.semantics['effects'] == [(0, 'write'), (1, 'read')]
    transfer = op.semantics['transfer']
    assert transfer['count_unit'] == 'elements'
    assert transfer['source_predicate_argument'] == (None if predicate is None else 3)
    assert transfer['false_source_action'] == 'zero_fill_destination'
    assert [p.address.value['storage_ref'] for p in op.operands[:2]] == [
        next(s for s, row in m.storages.items() if row['name'] == name) for name in ('dst', 'src')]


@pytest.mark.parametrize('with_order', [False, True])
def test_atomic_max_does_not_clobber_source_or_unrelated_state(with_order):
    t = api()
    target = t.decl_buffer((1,), 'int32', name='target', scope='shared')
    data = t.decl_buffer((1,), 'int32', name='data')
    state = t.decl_buffer((1,), 'int32', name='state', scope='local')
    out = t.decl_buffer((1,), 'int32', name='out')
    args = [ptr(t, target, 3), data[0]] + ([0] if with_order else [])
    call = intrin(t, 'handle', 'tl.atomic_max_elem_op', *args)
    m = analyze(t, t.SeqStmt([t.BufferStore(state, 7, [0]), t.Evaluate(ptr(t, state, 3)),
        t.Evaluate(call), t.BufferStore(out, state[0], [0])]), (data, out))
    assert {m.storages[d.symbol_ref]['name'] for d in m.definitions.values() if d.kind == 'effect'} == {'target'}
    assert store_value(m).state == 'known' and int(store_value(m).value) == 7
    op = next(o for o in m.operations.values() if o.semantics['opcode'] == 'tl.atomic_max_elem_op')
    assert op.semantics['effects'] == [(0, 'read_write')]
    assert op.semantics['value_arguments'] == [1]
    assert op.operands[0].role == 'address' and op.operands[1].role == 'value_in'


def test_unverified_signatures_and_external_symbols_stay_unknown():
    t = api()
    v = t.const(1, 'float32')
    for call in [intrin(t, 'float32', 'tl.min2', v, v),
                 intrin(t, 'float32', 'tl.ieee_fdiv', v, v, 'unverified'),
                 t.call_extern('float64', '__fdividef', t.const(1, 'float64'), t.const(2, 'float64')),
                 t.call_extern('float32', 'other_fdividef', v, v)]:
        assert describe(call)[0]['kind'] == 'unknown'


@pytest.mark.parametrize('dtype,distribution', [('float32', 'uniform'), ('float64', 'normal')])
def test_rng_preserves_buffer_state_but_samples_are_not_static(dtype, distribution):
    t = api()
    state = t.decl_buffer((1,), 'int32', name='state', scope='local')
    out = t.decl_buffer((1,), 'int32', name='out')
    sample = intrin(t, dtype, 'tl.rng_rand_float', distribution)
    init = intrin(t, 'void', 'tl.rng_init', 1, 0, 0, 'curandStatePhilox4_32_10_t')
    m = analyze(t, t.SeqStmt([t.BufferStore(state, 7, [0]), t.Evaluate(ptr(t, state, 3)),
        t.Evaluate(init), t.Evaluate(sample), t.BufferStore(out, state[0], [0])]), (out,))
    assert not [d for d in m.definitions.values() if d.kind == 'effect']
    assert store_value(m).state == 'known' and int(store_value(m).value) == 7
    from tilesight_for_tilelang.frontend.query import Query
    from tilesight_for_tilelang.frontend.attribution import AttributionQuery
    op = next(o for o in m.operations.values() if o.semantics['opcode'] == 'tl.rng_rand_float')
    ref = m.source_operations[op.source_id]['expr_ref']
    ctx = m.contexts[op.execution_context_ref]
    q = Query(m)
    assert q.resolve(ref, ctx).state == 'unresolved'
    a = AttributionQuery(q).get(ref, ctx)
    assert a['complete'] and a['data_refs'] == [ref] and not a['value_axis_ids']
    assert op.semantics['implicit_state']['access'] == 'read_write'
    assert op.semantics['implicit_state']['scope'] == 'physical_thread'


def test_warp_reduction_keeps_collective_provenance_and_does_not_price_as_shuffle():
    t = api()
    data = t.decl_buffer((32,), 'float32', name='data')
    out = t.decl_buffer((1,), 'float32', name='out')
    call = intrin(t, 'float32', 'tl.warp_reduce_max', data[0])
    m = analyze(t, t.BufferStore(out, call, [0]), (data, out))
    assert not [d for d in m.definitions.values() if d.kind == 'effect']
    op = next(o for o in m.operations.values() if o.semantics['opcode'] == 'tl.warp_reduce_max')
    assert op.semantics['kind'] == 'collective'
    assert op.semantics['result_value_arguments'] == [0]
    assert op.semantics['collective']['result_distribution'] == 'all_lanes'
    from tilesight_for_tilelang.frontend.query import Query
    from tilesight_for_tilelang.frontend.attribution import AttributionQuery
    from tilesight_for_tilelang.frontend.work.rules import quantities
    ref = m.source_operations[op.source_id]['expr_ref']
    ctx = m.contexts[op.execution_context_ref]
    q = Query(m)
    assert q.resolve(ref, ctx).state == 'unresolved'
    a = AttributionQuery(q).get(ref, ctx)
    assert a['complete'] and a['data_refs']
    assert quantities(op, m)[0] == 'unresolved'


def test_invalid_rng_and_collective_signatures_are_not_admitted():
    t = api()
    for call in [intrin(t, 'float32', 'tl.rng_rand_float', 'other'),
                 intrin(t, 'int32', 'tl.rng_rand'),
                 intrin(t, 'float32', 'tl.warp_reduce_max', t.const(1, 'int32')),
                 intrin(t, 'void', 'tl.rng_init', 1, 0, 0, 'unverified')]:
        assert describe(call)[0]['kind'] == 'unknown'
