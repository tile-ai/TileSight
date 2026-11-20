"""The approved metadata approximation requires a complete publication chain."""
import pytest
from conftest import needs_tilelang

pytestmark = needs_tilelang


@pytest.mark.parametrize('mode', ['closed', 'no_elect', 'partial_warp', 'wrong_slot', 'prewait', 'competing_writer', 'unrelated_writer'])
def test_elected_metadata_publication_is_scoped_and_reported(mode):
    from test_frontend_s3 import api, analyze
    from test_frontend_call_effects import intrin
    from tilesight_for_tilelang.frontend.scenarios import select_scenarios
    from tilesight_for_tilelang.frontend.query import Query
    from tilesight_for_tilelang.frontend.contracts import payload
    tvm, t = api()
    tx = t.Var('tx', 'int32')
    meta = t.decl_buffer((2,), 'int32', name='meta', scope='shared')
    bar = t.decl_buffer((2,), 'uint64', name='bar', scope='shared.barrier')
    out = t.decl_buffer((64,), 'int32', name='out')
    arrive = t.Evaluate(intrin(t, 'handle', 'tirx.ptx_arrive_barrier', bar[0]))
    elect = intrin(t, 'bool', 'tl.tl_shuffle_elect', 32)
    producer = [t.IfThenElse(tx == 0, t.BufferStore(meta, 17, [0]), None)]
    if mode in ('competing_writer', 'unrelated_writer'):
        producer.append(t.IfThenElse(tx == 1, t.BufferStore(meta, 19, [1 if mode == 'unrelated_writer' else 0]), None))
    producer.append(t.IfThenElse(tx == 0 if mode == 'no_elect' else elect, arrive, None))
    wait = t.Evaluate(intrin(t, 'handle', 'tl.mbarrier_wait_parity', bar[1 if mode == 'wrong_slot' else 0], 0))
    call = intrin(t, 'int32', 'tl.shfl_sync', t.IntImm('uint32', 0xffffffff), meta[0], 0, 32)
    read = t.BufferStore(out, call+1, [tx])
    body = t.SeqStmt([
        t.IfThenElse(tx < (16 if mode == 'partial_warp' else 32), t.SeqStmt(producer), None),
        t.IfThenElse(tx >= 32, t.SeqStmt([read, wait] if mode == 'prewait' else [wait, read]), None)])
    scope = t.AttrStmt(tvm.runtime.convert([32, 32]), 'kWarpSpecializationScope', 0, body)
    iv = t.IterVar(tvm.ir.Range(0, 64), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    m = analyze(t.AttrStmt(iv, 'thread_extent', 64, scope), (out,))
    storage = next(v for v in m.storages.values() if v['name'] == 'bar')
    m.nodes[m.root_ref].attributes['barrier_initialization'] = ((storage['symbol_ref'], (1, 1)),)
    m = select_scenarios(m)
    op = next(o for o in m.operations.values() if o.semantics['opcode'] == 'tl.shfl_sync')
    ref = m.source_operations[op.instance_id]['expr_ref']
    before = payload(m)
    q = Query(m)
    result = q.resolve(ref, m.contexts[op.execution_context_ref])
    assert payload(m) == before
    if mode in ('closed', 'unrelated_writer'):
        assert result.state == 'known' and int(result.value) == 17
        assert result.certainty == 'assumed'
        assert 'warp_metadata_publication_assumed' in result.origins
        assert m.publication_evidence
        expression = next(e for e in m.expressions.values() if e.opcode == 'Add')
        derived = q.resolve(expression.expr_id, m.contexts[op.execution_context_ref])
        assert int(derived.value) == 18 and derived.certainty == 'assumed'
        assert 'warp_metadata_publication_assumed' in derived.origins
    else:
        assert result.state == 'unresolved'


@pytest.mark.parametrize('slots', [1, 2])
def test_publication_maps_task_coordinates_without_expanding_tasks(slots):
    from test_frontend_s3 import api, analyze
    from test_frontend_call_effects import intrin
    from tilesight_for_tilelang.frontend.scenarios import select_scenarios
    from tilesight_for_tilelang.frontend.query import Query
    tvm, t = api()
    tx, a, b = (t.Var(n, 'int32') for n in ('tx', 'producer_task', 'consumer_task'))
    meta = t.decl_buffer((slots,), 'int32', name='meta', scope='shared')
    bar = t.decl_buffer((slots,), 'uint64', name='bar', scope='shared.barrier')
    out = t.decl_buffer((64,), 'int32', name='out')
    producer = t.For(a, 0, 8, t.ForKind.SERIAL, t.SeqStmt([
        t.IfThenElse(tx == 0, t.BufferStore(meta, a+3, [a % slots]), None),
        t.IfThenElse(intrin(t, 'bool', 'tl.tl_shuffle_elect', 32),
                     t.Evaluate(intrin(t, 'handle', 'tirx.ptx_arrive_barrier', bar[a % slots])), None)]))
    call = intrin(t, 'int32', 'tl.shfl_sync', t.IntImm('uint32', 0xffffffff), meta[b % slots], 0, 32)
    consumer = t.For(b, 0, 8, t.ForKind.SERIAL, t.SeqStmt([
        t.Evaluate(intrin(t, 'handle', 'tl.mbarrier_wait_parity', bar[b % slots], (b//slots) % 2)),
        t.BufferStore(out, call, [tx])]))
    scope = t.AttrStmt(tvm.runtime.convert([32, 32]), 'kWarpSpecializationScope', 0,
                      t.IfThenElse(tx < 32, producer, consumer))
    iv = t.IterVar(tvm.ir.Range(0, 64), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    m = analyze(t.AttrStmt(iv, 'thread_extent', 64, scope), (out,))
    storage = next(v for v in m.storages.values() if v['name'] == 'bar')
    m.nodes[m.root_ref].attributes['barrier_initialization'] = ((storage['symbol_ref'], (1,)*slots),)
    m = select_scenarios(m)
    op = next(o for o in m.operations.values() if o.semantics['opcode'] == 'tl.shfl_sync')
    q = Query(m)
    ctx = m.contexts[op.execution_context_ref]
    result = q.resolve(m.source_operations[op.instance_id]['expr_ref'], ctx)
    assert result.state == 'known'
    assert q.analyzer(ctx).can_prove(result.value == b+3)
    assert result.certainty == 'assumed'
    assert len(m.publication_evidence) <= 2
