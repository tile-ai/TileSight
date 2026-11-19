"""Semantic obligations for the experimental frontend, not report-count tests."""
import pytest
from conftest import needs_tilelang
from tilesight_for_tilelang.frontend import analyze_s3
from tilesight_for_tilelang.frontend.pipeline import validate

pytestmark = needs_tilelang


def api():
    from tilelang import tvm
    return tvm, tvm.tirx


def analyze(body, buffers=(), bindings=None):
    _, t = api()
    return analyze_s3(t.PrimFunc([b.data for b in buffers], body,
                     buffer_map={b.data: b for b in buffers}), bindings=bindings)


def stores(m):
    return [o for o in m.operations.values() if o.semantics['opcode'] == 'buffer_store' and o.active]


def value(op):
    return next(x.resolved_value for x in op.operands if x.operand_id.endswith('/value'))


def test_address_locator_does_not_read_data_but_index_load_does():
    _, t = api()
    a, idx = t.decl_buffer((8,), 'float32', name='a'), t.decl_buffer((1,), 'int32', name='idx')
    body = t.Evaluate(t.call_intrin('handle', 'tirx.address_of', a[idx[0]]))
    m = analyze(body, (a, idx), {'idx': [3]})
    reads = [o for o in m.operations.values() if o.semantics['opcode'] == 'buffer_load']
    assert len(reads) == 1
    address = next(o for o in m.operations.values() if o.semantics['opcode'] == 'tirx.address_of')
    assert address.semantics['kind'] == 'address'
    assert address.operands[0].address.state == 'known'
    assert int(address.operands[0].address.value['offsets'][0]) == 3
    assert not validate(m)


def test_copy_write_targets_exclude_source_and_address_index_state():
    tvm, t = api()
    k = t.Var('k', 'int32')
    index = t.decl_buffer((1,), 'int32', name='index', scope='local')
    source = t.decl_buffer((8,), 'int32', name='source')
    dest = t.decl_buffer((1,), 'int32', name='dest', scope='shared')
    out = t.decl_buffer((1,), 'int32', name='out')
    address = lambda x: t.call_intrin('handle', 'tirx.address_of', x)
    copy = t.Evaluate(t.call_intrin('handle', tvm.ir.Op.get('tl.tileop.copy'), address(source[index[0]]), address(dest[0])))
    m = analyze(t.SeqStmt([t.BufferStore(index, 3, [0]),
        t.For(k, 0, 4, t.ForKind.SERIAL, copy), t.BufferStore(out, index[0], [0])]), (source, out))
    assert int(value(stores(m)[-1]).value) == 3
    changed = {m.storages[d.symbol_ref]['name'] for d in m.definitions.values() if d.kind == 'loop_header'}
    assert changed == {'dest'}


def test_unknown_call_cannot_mutate_an_unescaped_local_but_remembers_escapes():
    _, t = api()
    state = t.decl_buffer((1,), 'int32', name='state', scope='local')
    other = t.decl_buffer((1,), 'int32', name='other', scope='local')
    out = t.decl_buffer((1,), 'int32', name='out')
    for escaped in (False, True):
        prefix = [t.Evaluate(t.call_extern('int32', 'escape', state.data))] if escaped else []
        m = analyze(t.SeqStmt(prefix + [t.BufferStore(state, 7, [0]),
            t.Evaluate(t.call_extern('int32', 'opaque', other.data)),
            t.BufferStore(out, state[0], [0])]), (other, out))
        f = value(stores(m)[-1])
        assert (f.state == 'unresolved') if escaped else (f.state == 'known' and int(f.value) == 7)


def test_registered_streaming_load_has_precise_write_scope_without_static_value():
    _, t = api()
    source = t.decl_buffer((8,), 'int32', name='source')
    dest = t.decl_buffer((4,), 'int32', name='dest', scope='local')
    out = t.decl_buffer((1,), 'int32', name='out')
    address = lambda x: t.call_intrin('handle', 'tirx.address_of', x)
    m = analyze(t.SeqStmt([t.Evaluate(t.call_extern('handle', 'tileops::load16',
        address(dest[0]), address(source[0]))), t.BufferStore(out, dest[0], [0])]), (source, out))
    effects = [d for d in m.definitions.values() if d.kind == 'effect']
    assert {m.storages[d.symbol_ref]['name'] for d in effects} == {'dest'}
    operand = next(p for p in stores(m)[-1].operands if p.operand_id.endswith('/value'))
    assert operand.resolved_value.state == 'unresolved'
    assert operand.attribution['complete'] and operand.attribution['data_refs']


def test_loop_recurrence_is_not_initial_value_and_zero_trip_keeps_entry():
    _, t = api()
    state = t.decl_buffer((1,), 'int32', scope='local', name='state')
    out = t.decl_buffer((1,), 'int32', name='out')
    k = t.Var('k', 'int32')
    for count in (0, 4):
        m = analyze(t.SeqStmt([t.BufferStore(state, 2, [0]),
            t.For(k, 0, count, t.ForKind.SERIAL, t.BufferStore(state, state[0] + 1, [0])),
            t.BufferStore(out, state[0], [0])]), (out,))
        inner, final = stores(m)[1:]
        assert value(inner).state == 'known'
        assert type(value(inner).value).__name__ != 'IntImm'
        if count == 0:
            assert value(final).state == 'known' and int(value(final).value) == 2
        else:
            assert value(final).state == 'known' and int(value(final).value) == 6
        assert sum(n.kind == 'loop' for n in m.nodes.values()) == 1


def test_nested_conditions_and_logical_mask_do_not_remove_all_threads():
    tvm, t = api()
    tx, i = t.Var('tx', 'int32'), t.Var('i', 'int32')
    out = t.decl_buffer((32,), 'int32', name='out')
    body = t.For(i, 0, 32, t.ForKind.PARALLEL,
        t.IfThenElse(i < 16, t.BufferStore(out, 1, [i]), None))
    iv = t.IterVar(tvm.ir.Range(0, 64), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    m = analyze(t.AttrStmt(iv, 'thread_extent', 64, body), (out,))
    op = stores(m)[0]
    ctx = m.contexts[op.execution_context_ref]
    assert len(ctx.source_reachability) == 1
    assert {a['kind'] for a in ctx.axes} == {'physical_thread', 'logical_element'}
    assert op.participants.value['full_cta_when_active']
    assert int(op.participants.value['count'].value) == 64


def test_let_expression_shadowing_and_broadcast():
    _, t = api()
    x = t.Var('x', 'int32')
    out = t.decl_buffer((4,), 'int32', name='out')
    expression = t.Let(x, t.IntImm('int32', 7), x + 1)
    m = analyze(t.BufferStore(out, expression, [0]), (out,))
    assert int(value(stores(m)[0]).value) == 8
    assert any(e.opcode == 'Let' for e in m.expressions.values())
    m = analyze(t.Evaluate(t.Broadcast(t.IntImm('int32', 7), 4)))
    assert any(o.semantics['opcode'] == 'Broadcast' for o in m.operations.values())


def test_unknown_call_does_not_preserve_stale_memory():
    _, t = api()
    state = t.decl_buffer((1,), 'int32', scope='local', name='state')
    out = t.decl_buffer((1,), 'int32', name='out')
    m = analyze(t.SeqStmt([t.BufferStore(state, 2, [0]),
        t.Evaluate(t.call_extern('int32', 'opaque_fn', state.data)),
        t.BufferStore(out, state[0], [0])]), (out,))
    assert value(stores(m)[-1]).state == 'unresolved'
    assert any(f['code'] == 'unknown_operation_semantics' for f in m.findings)


def test_s2_source_identity_survives_nested_literal_selection():
    _, t = api()
    out = t.decl_buffer((1,), 'int32', name='out')
    m = analyze(t.IfThenElse(t.IntImm('bool', 1), t.IfThenElse(t.IntImm('bool', 1),
        t.BufferStore(out, 7, [0]), t.BufferStore(out, 8, [0])), t.BufferStore(out, 9, [0])), (out,))
    assert len(stores(m)) == 1
    op = stores(m)[0]
    assert op.source_id == op.instance_id
    assert len(m.contexts[op.execution_context_ref].source_reachability) == 2
    assert not validate(m)


def test_store_rhs_effect_invalidates_other_storage():
    _, t = api()
    state = t.decl_buffer((1,), 'int32', scope='local', name='state')
    out = t.decl_buffer((2,), 'int32', name='out')
    m = analyze(t.SeqStmt([t.BufferStore(state, 2, [0]),
        t.BufferStore(out, t.call_extern('int32', 'opaque', state.data), [0]),
        t.BufferStore(out, state[0], [1])]), (out,))
    assert value(stores(m)[-1]).state == 'unresolved'


def test_predicated_store_does_not_overwrite_on_false():
    _, t = api()
    state = t.decl_buffer((1,), 'int32', scope='local', name='state')
    out = t.decl_buffer((1,), 'int32', name='out')
    m = analyze(t.SeqStmt([t.BufferStore(state, 2, [0]),
        t.BufferStore(state, 9, [0], predicate=t.IntImm('bool', 0)),
        t.BufferStore(out, state[0], [0])]), (out,))
    assert int(value(stores(m)[-1]).value) == 2


def test_local_loop_axis_is_not_bound_by_input_name():
    _, t = api()
    k = t.Var('k', 'int32')
    out = t.decl_buffer((1,), 'int32', name='out')
    m = analyze(t.For(k, 0, 8, t.ForKind.SERIAL, t.BufferStore(out, k, [0])), (out,), {'k': 99})
    assert value(stores(m)[0]).value.same_as(k)


def test_path_condition_simplifies_and_does_not_leak_after_branch():
    _, t = api()
    k = t.Var('k', 'int32')
    out = t.decl_buffer((2,), 'int32', name='out')
    m = analyze(t.For(k, 0, 8, t.ForKind.SERIAL, t.SeqStmt([
        t.IfThenElse(k < 4, t.BufferStore(out, t.Cast('int32', k < 4), [0]), None),
        t.BufferStore(out, t.Cast('int32', k < 4), [1])])), (out,))
    first, second = stores(m)
    assert int(value(first).value) == 1
    assert type(value(second).value).__name__ != 'IntImm'


def test_alias_view_layout_is_not_storage_layout():
    _, t = api()
    a = t.decl_buffer((8,), 'int32', name='a')
    view = t.decl_buffer((3,), 'int32', name='view', data=a.data, strides=[2], elem_offset=1)
    m = analyze(t.Evaluate(t.call_intrin('handle', 'tirx.address_of', view[1])), (a,))
    op = next(o for o in m.operations.values() if o.semantics['opcode'] == 'tirx.address_of')
    address = op.operands[0].address.value
    assert int(address['strides'][0]) == 2 and int(address['element_offset']) == 1


def test_exact_thread_subset_is_not_simplified_to_all_threads():
    tvm, t = api()
    tx = t.Var('tx', 'int32')
    out = t.decl_buffer((1,), 'int32', name='out')
    iv = t.IterVar(tvm.ir.Range(0, 64), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    m = analyze(t.AttrStmt(iv, 'thread_extent', 64,
        t.IfThenElse(tx < 32, t.BufferStore(out, 1, [0]), t.BufferStore(out, 2, [0]))), (out,))
    a, b = stores(m)
    assert not a.participants.value['full_cta_when_active']
    assert a.participants.value['count'].value == b.participants.value['count'].value == 32
    assert a.participants.value['exact_points'][0] == (0,)
    assert b.participants.value['exact_points'][0] == (32,)


@pytest.mark.parametrize('first', ['increment', 'overwrite'])
def test_recurrence_accounts_for_intervening_write(first):
    _, t = api()
    state = t.decl_buffer((1,), 'int32', scope='local', name='state')
    out = t.decl_buffer((1,), 'int32', name='out')
    k = t.Var('k', 'int32')
    body = t.SeqStmt([t.BufferStore(state, state[0] + 1 if first == 'increment' else 100, [0]),
                      t.BufferStore(state, state[0] + 1, [0])])
    m = analyze(t.SeqStmt([t.BufferStore(state, 0, [0]), t.For(k, 0, 4, t.ForKind.SERIAL, body),
                          t.BufferStore(out, state[0], [0])]), (out,))
    f = value(stores(m)[-1])
    if first == 'overwrite':
        # Last-write projection follows the actual intra-round definition:
        # 100 then +1. It must not invent a four-round affine recurrence.
        assert f.state == 'known' and int(f.value) == 101
    else:
        # The additive summary follows both reaching writes: +2 per round,
        # rather than treating only the final +1 as the loop update.
        assert f.state == 'known' and int(f.value) == 8


def test_loop_carried_thread_predicate_stays_joint():
    tvm, t = api()
    tx, k = t.Var('tx', 'int32'), t.Var('k', 'int32')
    state = t.decl_buffer((1,), 'int32', scope='local', name='state')
    out = t.decl_buffer((1,), 'int32', name='out')
    iv = t.IterVar(tvm.ir.Range(0, 64), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    body = t.SeqStmt([t.BufferStore(state, tx, [0]),
        t.For(k, 0, 8, t.ForKind.SERIAL, t.SeqStmt([
            t.IfThenElse(state[0] < 32, t.BufferStore(out, 1, [0]), None),
            t.BufferStore(state, state[0] + 1, [0])]))])
    m = analyze(t.AttrStmt(iv, 'thread_extent', 64, body), (out,))
    op = stores(m)[1]
    assert not op.participants.value['full_cta_when_active']
    assert op.participants.value['count'].state == 'unresolved'
    assert op.participants.value['joint_guards']


def test_let_value_effects_reach_body():
    _, t = api()
    state = t.decl_buffer((1,), 'int32', scope='local', name='state')
    out = t.decl_buffer((1,), 'int32', name='out')
    r = t.Var('r', 'int32')
    m = analyze(t.SeqStmt([t.BufferStore(state, 2, [0]),
        t.BufferStore(out, t.Let(r, t.call_extern('int32', 'mutate', state.data), state[0]), [0])]), (out,))
    assert value(stores(m)[-1]).state == 'unresolved'


@pytest.mark.parametrize('same_slot', [False, True])
def test_ws_requires_a_common_barrier_slot_not_just_storage(same_slot):
    tvm, t = api()
    tx = t.Var('tx', 'int32')
    barrier = t.decl_buffer((2,), 'uint64', scope='shared.barrier', name='barrier')
    iv = t.IterVar(tvm.ir.Range(0, 64), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    arrive = t.Evaluate(t.call_intrin('handle', 'tirx.ptx_arrive_barrier', barrier[0]))
    wait = t.Evaluate(t.Call('handle', tvm.ir.Op.get('tl.mbarrier_wait_parity'), [barrier[0 if same_slot else 1], 0]))
    m = analyze(t.AttrStmt(iv, 'thread_extent', 64, t.IfThenElse(tx < 32, arrive, wait)))
    branch = next(n for n in m.nodes.values() if n.kind == 'branch')
    assert branch.ws_scope == same_slot
    assert not any(o.semantics['opcode'] == 'buffer_load' for o in m.operations.values())


def test_memory_guard_does_not_prove_new_version():
    _, t = api()
    state = t.decl_buffer((1,), 'int32', scope='local', name='state')
    out = t.decl_buffer((1,), 'int32', name='out')
    m = analyze(t.IfThenElse(state[0] < 4, t.SeqStmt([
        t.BufferStore(state, 9, [0]), t.BufferStore(out, t.Cast('int32', state[0] < 4), [0])]), None), (out,))
    assert int(value(stores(m)[-1]).value) == 0


def test_condition_side_effects_reach_branch_exit():
    _, t = api()
    state = t.decl_buffer((1,), 'int32', scope='local', name='state')
    out = t.decl_buffer((1,), 'int32', name='out')
    m = analyze(t.SeqStmt([t.BufferStore(state, 2, [0]),
        t.IfThenElse(t.call_extern('bool', 'mutate', state.data), t.Evaluate(0), None),
        t.BufferStore(out, state[0], [0])]), (out,))
    assert value(stores(m)[-1]).state == 'unresolved'


def test_same_thread_protocol_sequence_is_not_ws():
    tvm, t = api()
    tx = t.Var('tx', 'int32')
    barrier = t.decl_buffer((1,), 'uint64', scope='shared.barrier', name='barrier')
    iv = t.IterVar(tvm.ir.Range(0, 64), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    arrive = t.Evaluate(t.call_intrin('handle', 'tirx.ptx_arrive_barrier', barrier[0]))
    wait = t.Evaluate(t.Call('handle', tvm.ir.Op.get('tl.mbarrier_wait_parity'), [barrier[0], 0]))
    m = analyze(t.AttrStmt(iv, 'thread_extent', 64, t.SeqStmt([
        t.IfThenElse(tx < 32, arrive, None), t.IfThenElse(tx < 32, wait, None)])))
    assert not any(n.ws_scope for n in m.nodes.values())


def test_repeated_opaque_call_is_not_a_stable_condition_fact():
    _, t = api()
    out = t.decl_buffer((1,), 'int32', name='out')
    m = analyze(t.IfThenElse(t.call_extern('bool', 'next_flag'),
        t.BufferStore(out, t.Cast('int32', t.call_extern('bool', 'next_flag')), [0]), None), (out,))
    assert value(stores(m)[0]).state == 'unresolved'


def test_typed_constants_are_not_native_identity_aliases():
    _, t = api()
    from tilesight_for_tilelang.frontend.extraction import key
    from tilesight_for_tilelang.frontend.query import Query
    from tilesight_for_tilelang.frontend.contracts import Module
    one = t.IntImm('int32', 1)
    true = t.IntImm('bool', 1)
    unsigned = t.IntImm('uint32', 1)
    assert len({key(one), key(true), key(unsigned)}) == 3
    raw = t.Select(true, one, t.IntImm('int32', 0))
    rewritten = Query(Module('test')).rewrite(raw, [(true, t.IntImm('bool', 0)), (one, t.IntImm('int32', 2))])
    assert int(rewritten.condition) == 0 and int(rewritten.true_value) == 2
    assert str(rewritten.dtype) == 'int32'


def test_collective_without_reducer_does_not_preserve_old_destination():
    _, t = api()
    state = t.decl_buffer((1,), 'int32', scope='local', name='state')
    out = t.decl_buffer((1,), 'int32', name='out')
    collective = t.Evaluate(t.call_intrin('handle', 'tirx.tvm_thread_allreduce',
        1, t.IntImm('int32', 5), t.IntImm('bool', 1), state[0], 0))
    m = analyze(t.SeqStmt([t.BufferStore(state, 2, [0]), collective,
                          t.BufferStore(out, state[0], [0])]), (out,))
    assert value(stores(m)[-1]).state == 'unresolved'
    assert any(f['code'] == 'collective_reducer_unresolved' for f in m.findings)


def test_reshaped_input_view_does_not_use_original_row_stride():
    _, t = api()
    a = t.decl_buffer((2, 4), 'int32', name='a')
    view = t.decl_buffer((4, 2), 'int32', name='view', data=a.data)
    out = t.decl_buffer((1,), 'int32', name='out')
    m = analyze(t.BufferStore(out, view[1, 1], [0]), (a, out), {'a': list(range(8))})
    assert value(stores(m)[0]).state == 'unresolved'
    assert value(stores(m)[0]).reason == 'input_view_mapping_unresolved'


@pytest.mark.parametrize('bad_value', [False, True])
def test_symbolic_input_range_preserves_outer_guard_and_proves_rope_activation(bad_value):
    tvm, t = api()
    tx, bx, i, j = [t.Var(n, 'int32') for n in ('tx', 'bx', 'i', 'j')]
    ids = t.decl_buffer((8192,), 'int32', name='ids')
    out = t.decl_buffer((1,), 'int32', name='out')
    p = ids[bx * 2048 + i * 8 + j]
    body = t.For(i, 0, 256, t.ForKind.PARALLEL,
        t.For(j, 0, 8, t.ForKind.PARALLEL,
            t.IfThenElse(bx * 256 + i < 16,
                t.IfThenElse(p != t.max(0, t.min(p, 255)), t.BufferStore(out, 1, [0]), None), None)))
    for var, n, tag in ((tx, 256, 'threadIdx.x'), (bx, 4, 'blockIdx.x')):
        body = t.AttrStmt(t.IterVar(tvm.ir.Range(0, n), var, t.IterVar.ThreadIndex, tag), 'thread_extent', n, body)
    table = list(range(128))
    if bad_value:
        table[9] = 999
    m = analyze(body, (ids, out), {'ids': table})
    op = stores(m)[0]
    domain = op.participants.value
    assert domain['full_cta_when_active']
    assert int(domain['count'].value) == 256
    assert len(m.contexts[op.execution_context_ref].source_reachability) == 2
    if bad_value:
        assert domain['activation'].state == 'unresolved'
    else:
        assert domain['activation'].state == 'known' and domain['activation'].value is False
    assert sum(n.kind == 'loop' for n in m.nodes.values()) == 2


def test_unknown_input_activation_does_not_clear_exact_thread_subset():
    tvm, t = api()
    tx, i = t.Var('tx', 'int32'), t.Var('i', 'int32')
    inp = t.decl_buffer((8,), 'int32', name='inp')
    out = t.decl_buffer((1,), 'int32', name='out')
    body = t.IfThenElse(tx < 16, t.For(i, 0, 8, t.ForKind.PARALLEL,
        t.IfThenElse(inp[i] > 0, t.BufferStore(out, 1, [0]), None)), None)
    iv = t.IterVar(tvm.ir.Range(0, 32), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    m = analyze(t.AttrStmt(iv, 'thread_extent', 32, body), (inp, out))
    domain = stores(m)[0].participants.value
    assert int(domain['count'].value) == 16
    assert domain['activation'].state == 'unresolved'
    assert domain['exact_membership_when_active']


@pytest.mark.parametrize('kind', ['local', 'thread_index', 'out_of_bounds', 'budget'])
def test_symbolic_input_queries_do_not_invent_values_or_participants(kind):
    tvm, t = api()
    tx, i = t.Var('tx', 'int32'), t.Var('i', 'int32')
    inp = t.decl_buffer((8,), 'int32', name='inp', scope='local' if kind == 'local' else 'global')
    out = t.decl_buffer((1,), 'int32', name='out')
    index = tx if kind == 'thread_index' else i
    n = 100000 if kind == 'budget' else 9 if kind == 'out_of_bounds' else 8
    if kind == 'budget':
        inp = t.decl_buffer((n,), 'int32', name='inp')
    body = t.For(i, 0, n, t.ForKind.PARALLEL,
        t.IfThenElse(inp[index] > 0, t.BufferStore(out, 1, [0]), None))
    iv = t.IterVar(tvm.ir.Range(0, 32), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    bindings = {'inp': {'fill': 1}} if kind in ('out_of_bounds', 'budget') else None
    m = analyze(t.AttrStmt(iv, 'thread_extent', 32, body), (out,) if kind == 'local' else (inp, out), bindings)
    d = stores(m)[0].participants.value
    if kind in ('local', 'thread_index'):
        assert d['count'].state == 'unresolved'
        assert not d['full_cta_when_active']
    else:
        assert d['activation'].state == 'unresolved'
        assert int(d['count'].value) == 32


def test_equal_input_ranges_do_not_alias_distinct_buffers_or_indices():
    _, t = api()
    i = t.Var('i', 'int32')
    a = t.decl_buffer((8,), 'int32', name='a')
    b = t.decl_buffer((8,), 'int32', name='b')
    out = t.decl_buffer((8,), 'bool', name='out')
    for rhs in (a[i] == b[i], a[i] == a[(i + 1) % 8]):
        m = analyze(t.For(i, 0, 8, t.ForKind.PARALLEL, t.BufferStore(out, rhs, [i])),
                    (a, b, out), {'a': list(range(8)), 'b': list(reversed(range(8)))})
        fact = value(stores(m)[0])
        assert not (fact.state == 'known' and type(fact.value).__name__ == 'IntImm' and bool(int(fact.value)))


def test_local_input_parameter_is_not_proved_thread_uniform():
    tvm, t = api()
    tx = t.Var('tx', 'int32')
    inp = t.decl_buffer((1,), 'int32', name='per_thread', scope='local')
    out = t.decl_buffer((1,), 'int32', name='out')
    iv = t.IterVar(tvm.ir.Range(0, 32), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    m = analyze(t.AttrStmt(iv, 'thread_extent', 32,
        t.IfThenElse(inp[0] > 0, t.BufferStore(out, 1, [0]), None)), (inp, out))
    domain = stores(m)[0].participants.value
    assert domain['count'].state == 'unresolved' and not domain['full_cta_when_active']
