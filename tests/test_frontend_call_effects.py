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


def test_wgmma_descriptor_updates_only_its_register_not_shared_or_local_values():
    t = api()
    desc = t.decl_buffer((1,), 'uint64', name='desc', scope='local')
    shared = t.decl_buffer((32,), 'float16', name='shared', scope='shared')
    local = t.decl_buffer((1,), 'int32', name='local', scope='local')
    out = t.decl_buffer((1,), 'int32', name='out')
    initialize = intrin(t, 'handle', 'tl.initialize_wgmma_descriptor', desc[0], ptr(t, shared, 1), 1, 1, 64)
    advance = intrin(t, 'handle', 'tl.increase_descriptor_offset', desc[0], 128)
    m = analyze(t, t.SeqStmt([t.BufferStore(local, 7, [0]), t.Evaluate(ptr(t, local, 3)),
                t.Evaluate(initialize), t.Evaluate(advance), t.BufferStore(out, local[0], [0])]), (out,))
    assert int(store_value(m).value) == 7
    effects = [d for d in m.definitions.values() if d.kind == 'effect']
    assert len(effects) == 2
    assert {m.storages[d.symbol_ref]['name'] for d in effects} == {'desc'}
    assert describe(initialize)[0]['effects'] == [(0, 'write')]
    assert describe(advance)[0]['effects'] == [(0, 'read_write')]
    assert describe(advance)[0]['descriptor']['offset_unit'] == 'bytes'
    assert not m.findings


def test_pack_b16_is_bit_preserving_and_bad_signature_stays_unknown():
    t = api()
    call = intrin(t, 'uint32', 'tl.pack_b16', t.const(1, 'float16'), t.const(2, 'float16'))
    sem, _ = describe(call)
    assert sem['kind'] == 'control' and sem['completion'] == 'immediate'
    assert sem['value_arguments'] == [0, 1] and sem['effects'] == []
    bad = intrin(t, 'uint32', 'tl.pack_b16', t.const(1, 'float32'), t.const(2, 'float32'))
    assert describe(bad)[0]['kind'] == 'unknown'


@pytest.mark.parametrize('size', [1, 2])
def test_allreduce_reads_values_writes_only_destinations_and_keeps_reducer(size):
    t = api()
    src = [t.decl_buffer((1,), 'float32', name='src' + str(i)) for i in range(size)]
    dst = [t.decl_buffer((1,), 'float32', name='dst' + str(i), scope='local') for i in range(size)]
    state = t.decl_buffer((1,), 'int32', name='state', scope='local')
    out = t.decl_buffer((1,), 'int32', name='out')
    lhs = [t.Var('lhs' + str(i), 'float32') for i in range(size)]
    rhs = [t.Var('rhs' + str(i), 'float32') for i in range(size)]
    reducer = t.CommReducer(lhs, rhs, [a + b for a, b in zip(lhs, rhs)], [t.const(0, 'float32')] * size)
    tx = t.Var('tx', 'int32')
    call = t.tvm_thread_allreduce(t.const(size, 'uint32'), *[s[0] for s in src],
                                 t.const(False, 'bool'), *[d[0] for d in dst], tx)
    from tilelang import tvm
    iv = t.IterVar(tvm.ir.Range(0, 32), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    body = t.AttrStmt(iv, 'thread_extent', 32, t.SeqStmt([
        t.BufferStore(state, 7, [0]), t.Evaluate(ptr(t, state, 3)),
        t.AttrStmt(reducer, 'reduce_scope', t.reinterpret('handle', t.const(0, 'uint64')), t.Evaluate(call)),
        t.BufferStore(out, state[0], [0])]))
    prim = t.PrimFunc([b.data for b in src + [out]], body, buffer_map={b.data: b for b in src + [out]})
    m = analyze_s3(prim)
    op = next(o for o in m.operations.values() if o.semantics['opcode'] == 'tirx.tvm_thread_allreduce')
    collective = op.semantics['collective']
    scope = m.nodes[collective['reducer_scope_ref']]
    assert len(scope.attributes['reducer']['result_refs']) == size
    assert collective['false_input_action'] == 'reducer_identity'
    assert collective['axis_arguments'] == [2 + 2 * size]
    assert not scope.operation_refs
    effects = [d for d in m.definitions.values() if d.kind == 'effect']
    assert {m.storages[d.symbol_ref]['name'] for d in effects} == {d.name for d in dst}
    assert not any(o.semantics['opcode'] == 'buffer_load' and
        m.expressions[o.result_specs[0]['result_id']].storage_ref in {d.symbol_ref for d in effects}
        for o in m.operations.values())
    assert int(store_value(m).value) == 7
    assert not m.findings
    from tilesight_for_tilelang.frontend.audit import audit_source
    assert not audit_source(prim, m)['errors']


def test_allreduce_bad_signature_and_missing_reducer_stay_diagnostic():
    t = api()
    dst = t.decl_buffer((1,), 'int32', name='dst', scope='local')
    bad = t.tvm_thread_allreduce(t.const(2, 'uint32'), 1, True, dst[0])
    assert describe(bad)[0]['memory_effects_unresolved']
    non_scalar = t.decl_buffer((8,), 'int32', name='non_scalar', scope='local')
    assert describe(t.tvm_thread_allreduce(t.const(1, 'uint32'), 1, True, non_scalar[3]))[0]['memory_effects_unresolved']
    valid = t.tvm_thread_allreduce(t.const(1, 'uint32'), 1, True, dst[0])
    m = analyze(t, t.Evaluate(valid), ())
    assert any(f['code'] == 'collective_reducer_unresolved' for f in m.findings)


@pytest.mark.parametrize('name', ['__vcmpgtu2', '__vcmpgeu2', '__vcmpeq2'])
def test_packed_comparisons_are_pure_but_require_unsigned_word_signature(name):
    t = api()
    call = t.call_extern('uint32', name, t.const(3, 'uint32'), t.const(4, 'uint32'))
    semantic, _ = describe(call)
    assert semantic['kind'] == 'compute' and semantic['completion'] == 'immediate'
    assert semantic['effects'] == [] and semantic['value_arguments'] == [1, 2]
    assert describe(t.call_extern('float32', name, t.const(3, 'float32'), t.const(4, 'float32')))[0]['kind'] == 'unknown'


def test_store16_preserves_source_and_mutates_only_destination():
    t = api()
    src = t.decl_buffer((4,), 'int32', name='src', scope='local')
    dst = t.decl_buffer((4,), 'int32', name='dst')
    out = t.decl_buffer((1,), 'int32', name='out')
    call = t.call_extern('handle', 'tileops::store16', ptr(t, dst, 2), ptr(t, src, 1))
    m = analyze(t, t.SeqStmt([t.BufferStore(src, 9, [0]), t.Evaluate(call),
                             t.BufferStore(out, src[0], [0])]), (dst, out))
    assert {m.storages[d.symbol_ref]['name'] for d in m.definitions.values() if d.kind == 'effect'} == {'dst'}
    assert int(store_value(m).value) == 9
    assert describe(call)[0]['transfer']['byte_count'] == 16
    assert not m.findings


def test_ptx_mma_retains_fragment_indices_and_accumulator_effect():
    t = api()
    a = t.decl_buffer((8,), 'float16', name='a', scope='local')
    b = t.decl_buffer((8,), 'float16', name='b', scope='local')
    c = t.decl_buffer((8,), 'float32', name='c', scope='local')
    out = t.decl_buffer((1,), 'float16', name='out')
    offset = t.Var('offset', 'int32')
    call = t.ptx_mma('float32', 'm16n8k16', 'row', 'col', 'fp16', 'fp16', 'fp32',
                     a.data, 0, b.data, offset, c.data, offset, False)
    m = analyze(t, t.SeqStmt([t.BufferStore(a, t.const(2, 'float16'), [0]),
                             t.Evaluate(call), t.BufferStore(out, a[0], [0])]), (a, b, c, out))
    assert {m.storages[d.symbol_ref]['name'] for d in m.definitions.values() if d.kind == 'effect'} == {'c'}
    semantic, _ = describe(call)
    assert semantic['effects'] == [(6, 'read'), (8, 'read'), (10, 'read_write')]
    assert semantic['matrix_instruction']['shape'] == (16, 8, 16)
    assert semantic['matrix_instruction']['fragments'][2]['index_argument'] == 11
    assert float(store_value(m).value) == 2
    from tilesight_for_tilelang.frontend.query import Query
    op = next(o for o in m.operations.values() if o.semantics['opcode'] == 'tirx.ptx_mma')
    ref = m.source_operations[op.source_id]['expr_ref']
    assert Query(m).resolve(ref, m.contexts[op.execution_context_ref]).reason == 'call_result_not_static'
    assert not m.findings


def test_boolean_allreduce_output_cast_remains_a_locator():
    t = api()
    from tilelang.language import comm_reducer
    dst = t.decl_buffer((1,), 'bool', name='dst', scope='local')
    reducer = comm_reducer(lambda x, y: t.max(x, y), [t.const(0, 'int32')])
    call = t.tvm_thread_allreduce(t.const(1, 'uint32'), 1, True, t.Cast('int32', dst[0]))
    m = analyze(t, t.AttrStmt(reducer, 'reduce_scope', 0, t.Evaluate(call)), ())
    assert {m.storages[d.symbol_ref]['name'] for d in m.definitions.values() if d.kind == 'effect'} == {'dst'}
    op = next(o for o in m.operations.values() if o.semantics['opcode'] == 'tirx.tvm_thread_allreduce')
    output = next(p for p in op.operands if p.role == 'address')
    assert output.address.state == 'known'
    assert not any(o.semantics['opcode'] == 'buffer_load' for o in m.operations.values())
    assert not m.findings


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
