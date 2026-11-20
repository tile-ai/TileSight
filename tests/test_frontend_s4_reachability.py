"""S4 publishes coherent execution flags after late value evidence."""
import pytest
from conftest import needs_tilelang

pytestmark = needs_tilelang


@pytest.mark.parametrize('count', [0, 2])
def test_late_publication_updates_body_activity_and_preserves_header_and_exit(count):
    from test_frontend_s3 import api, analyze
    from test_frontend_call_effects import intrin
    from tilesight_for_tilelang.frontend.scenarios import select_scenarios
    from tilesight_for_tilelang.frontend.contracts import payload
    from tilesight_for_tilelang.frontend.query import Query
    from tilesight_for_tilelang.frontend.work import bind_work
    from tilesight_for_tilelang.frontend.dependency.facts import Facts
    from tilesight_for_tilelang.frontend.dependency.ws.prepare import prepare
    tvm, t = api()
    tx, k = t.Var('tx', 'int32'), t.Var('k', 'int32')
    meta = t.decl_buffer((1,), 'int32', name='meta', scope='shared')
    state = t.decl_buffer((1,), 'int32', name='state', scope='local')
    bar = t.decl_buffer((1,), 'uint64', name='bar', scope='shared.barrier')
    out = t.decl_buffer((64,), 'int32', name='out')
    producer = t.SeqStmt([
        t.IfThenElse(tx == 0, t.BufferStore(meta, count, [0]), None),
        t.IfThenElse(intrin(t, 'bool', 'tl.tl_shuffle_elect', 32),
                     t.Evaluate(intrin(t, 'handle', 'tirx.ptx_arrive_barrier', bar[0])), None)])
    extent = intrin(t, 'int32', 'tl.shfl_sync', t.IntImm('uint32', 0xffffffff), meta[0], 0, 32)
    consumer = t.SeqStmt([
        t.BufferStore(state, 3, [0]),
        t.Evaluate(intrin(t, 'handle', 'tl.mbarrier_wait_parity', bar[0], 0)),
        t.For(k, 0, extent, t.ForKind.SERIAL, t.SeqStmt([
            t.BufferStore(state, 9, [0]),
            t.Evaluate(intrin(t, 'int32', 'tirx.tvm_storage_sync', 'shared', 7, 32))])),
        t.BufferStore(out, state[0] + meta[0], [tx])])
    scope = t.AttrStmt(tvm.runtime.convert([32, 32]), 'kWarpSpecializationScope', 0,
                      t.IfThenElse(tx < 32, producer, consumer))
    iv = t.IterVar(tvm.ir.Range(0, 64), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    source = analyze(t.AttrStmt(iv, 'thread_extent', 64, scope), (out,))
    storage = next(v for v in source.storages.values() if v['name'] == 'bar')
    source.nodes[source.root_ref].attributes['barrier_initialization'] = ((storage['symbol_ref'], (1,)),)
    before = payload(source)
    m = select_scenarios(source)
    assert payload(source) == before
    loop = next(n for n in m.nodes.values() if n.kind == 'loop')
    assert loop.attributes['empty_iteration_domain'] == (count == 0)
    assert all(m.operations[r].active for r in loop.operation_refs)
    sync = next(o for o in m.operations.values() if o.semantics['opcode'] == 'tirx.tvm_storage_sync')
    assert sync.active == (count != 0)
    assert m.publication_evidence
    assert all(m.operations[row[key]].active for row in m.publication_evidence
               for key in ('writer_event', 'election_event'))
    after = next(o for o in m.operations.values() if o.semantics['opcode'] == 'buffer_load'
                 and 'state[' in str(m.expressions[m.source_operations[o.instance_id]['expr_ref']].raw))
    q = Query(m)
    value = q.resolve(m.source_operations[after.instance_id]['expr_ref'], m.contexts[after.execution_context_ref])
    assert value.state == 'known' and int(value.value) == (3 if count == 0 else 9)
    meta_reads = [o for o in m.operations.values() if o.active and o.semantics['opcode'] == 'buffer_load'
                  and str(m.expressions[m.source_operations[o.instance_id]['expr_ref']].raw) == 'meta[0]']
    for op in meta_reads:
        v = q.resolve(m.source_operations[op.instance_id]['expr_ref'], m.contexts[op.execution_context_ref])
        assert v.state == 'known' and int(v.value) == count
    work = bind_work(m)
    assert work.operations[sync.instance_id].work['disposition'] == ('inactive' if count == 0 else 'dependency_only')
    prepared = prepare(Facts(work), work.nodes[work.root_ref])
    assert (sync.instance_id in prepared.events) == (count != 0)
    if count == 0:
        assert not prepared.loops[loop.node_id]['protocol_event_refs']


def test_zero_loop_preserves_header_reads_and_unknown_loop_keeps_body():
    from test_frontend_s3 import api, analyze
    from tilesight_for_tilelang.frontend.scenarios import select_scenarios
    _, t = api()
    k, j = t.Var('k', 'int32'), t.Var('j', 'int32')
    counts = t.decl_buffer((2,), 'int32', name='counts')
    out = t.decl_buffer((2,), 'int32', name='out')
    body = t.SeqStmt([
        t.For(k, counts[0], 0, t.ForKind.SERIAL, t.BufferStore(out, 1, [0])),
        t.For(j, 0, counts[1], t.ForKind.SERIAL, t.BufferStore(out, 2, [1]))])
    m = select_scenarios(analyze(body, (counts, out)))
    loops = [n for n in m.nodes.values() if n.kind == 'loop']
    assert loops[0].attributes['empty_iteration_domain']
    assert all(m.operations[r].active for r in loops[0].operation_refs)
    assert not loops[1].attributes['empty_iteration_domain']
    stores = [o for o in m.operations.values() if o.semantics['opcode'] == 'buffer_store']
    assert [o.active for o in stores] == [False, True]


def test_structural_order_does_not_renumber_when_loop_body_becomes_inactive():
    from test_frontend_s3 import api, analyze
    from tilesight_for_tilelang.frontend.dependency.facts import Facts
    from tilesight_for_tilelang.frontend.dependency.ws.boundaries import source_order
    _, t = api()
    k = t.Var('k', 'int32')
    out = t.decl_buffer((4,), 'int32', name='out')
    m = analyze(t.SeqStmt([
        t.For(k, 0, 2, t.ForKind.SERIAL, t.BufferStore(out, k, [k])),
        t.BufferStore(out, 9, [3])]), (out,))
    before = source_order(Facts(m))
    inside = next(o for o in m.operations.values() if o.semantics['opcode'] == 'buffer_store')
    inside.active = False
    assert source_order(Facts(m)) == before


def test_empty_domain_is_proved_for_all_outer_coordinates_not_only_first():
    from test_frontend_s3 import api, analyze
    from tilesight_for_tilelang.frontend.scenarios import select_scenarios
    _, t = api()
    i, j, k = [t.Var(name, 'int32') for name in ('i', 'j', 'k')]
    out = t.decl_buffer((8,), 'int32', name='out')
    m = select_scenarios(analyze(t.For(i, 0, 8, t.ForKind.SERIAL, t.SeqStmt([
        t.For(j, 0, i // 8, t.ForKind.SERIAL, t.BufferStore(out, 1, [i])),
        t.For(k, 0, i % 2, t.ForKind.SERIAL, t.BufferStore(out, 2, [i]))])), (out,)))
    loops = [n for n in m.nodes.values() if n.kind == 'loop']
    assert [n.attributes['empty_iteration_domain'] for n in loops] == [False, True, False]
    assert [o.active for o in m.operations.values() if o.semantics['opcode']=='buffer_store'] == [False, True]
