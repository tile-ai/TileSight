"""A deterministic symbolic leader is enough for a protocol strand, not lane 0."""
import pytest
from conftest import needs_tilelang
from test_frontend_s3 import api, analyze, stores
from test_frontend_call_effects import intrin
from test_frontend_s6_ws_boundaries import prepare
from tilesight_for_tilelang.frontend.dependency.facts import Facts

pytestmark = needs_tilelang


def test_separate_full_mask_elections_share_symbolic_actor_but_not_lane_zero():
    tvm, t = api()
    tx = t.Var('tx', 'int32')
    out = t.decl_buffer((64,), 'int32', name='out')
    def elected(value):
        return t.IfThenElse(intrin(t, 'bool', 'tl.tl_shuffle_elect', 32),
                            t.BufferStore(out, value, [tx]), t.BufferStore(out, value + 1, [tx]))
    body = t.SeqStmt([elected(1), elected(3), t.IfThenElse(tx == 0, t.BufferStore(out, 5, [tx]), None)])
    iv = t.IterVar(tvm.ir.Range(0, 64), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    m = analyze(t.AttrStmt(iv, 'thread_extent', 64, body), (out,))
    f = Facts(m)
    a, ac, b, bc, lane0 = [f.event(o.instance_id, {}, '') for o in stores(m)]
    assert f.actor_key(a) == f.actor_key(b)
    assert f.actor_key(ac) == f.actor_key(bc)
    assert f.actor_overlap(a, b) is True and f.actor_covers(a, b)
    assert f.actor_overlap(a, bc) is False
    assert f.actor_key(a) != f.actor_key(lane0)
    assert f.actor_overlap(a, lane0) is None


@pytest.mark.parametrize('loop', [False, True])
@pytest.mark.parametrize('expect', [None, 32, 64, 'shifted', 'combined'])
def test_separate_elected_tma_and_arrival_bind_one_generation_strand(loop, expect):
    tvm, t = api()
    tx, k, j = t.Var('tx', 'int32'), t.Var('k', 'int32'), t.Var('j', 'int32')
    src = t.decl_buffer((16, 1), 'float16', name='src')
    dst = t.decl_buffer((16,), 'float16', name='dst', scope='shared')
    bar = t.decl_buffer((1,), 'uint64', name='bar', scope='shared.barrier')
    descriptor = intrin(t, 'handle', 'tl.create_tma_descriptor', 6, 2, src.data,
        1, 16, t.IntImm('int64', 2), t.IntImm('int64', 2), 1, 16, 1, 1, 0, 0, 2, 0)
    copy = t.Evaluate(intrin(t, 'handle', 'tl.tma_load', descriptor, bar[0],
        intrin(t, 'handle', 'tl.access_ptr', dst[0], 16, 2), 0, 0, 0))
    def elected(stmt):
        return t.IfThenElse(intrin(t, 'bool', 'tl.tl_shuffle_elect', 128), stmt, None)
    arrival = intrin(t, 'handle', 'tirx.ptx_arrive_barrier_expect_tx', bar[0], 32) if expect == 'combined' else intrin(t, 'handle', 'tirx.ptx_arrive_barrier', bar[0])
    statements = [elected(copy), elected(t.Evaluate(arrival))]
    if expect is not None and expect != 'combined':
        request = elected(t.Evaluate(intrin(t, 'handle', 'tl.mbarrier_expect_tx', bar[0], 64 if expect == 'shifted' else expect)))
        if expect == 'shifted' and loop:
            request = t.IfThenElse(k % 2 == 0, request, None)
        statements.insert(0, request)
    producer = t.SeqStmt(statements)
    consumer = t.Evaluate(intrin(t, 'handle', 'tl.mbarrier_wait_parity', bar[0], j % 2 if loop else 0))
    if loop:
        producer = t.For(k, 0, 8, t.ForKind.SERIAL, producer)
        consumer = t.For(j, 0, 8, t.ForKind.SERIAL, consumer)
    scope = t.AttrStmt(tvm.runtime.convert([128, 128]), 'kWarpSpecializationScope', 0,
                      t.IfThenElse(tx < 128, producer, consumer))
    iv = t.IterVar(tvm.ir.Range(0, 256), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    p, result = prepare(t.AttrStmt(iv, 'thread_extent', 256, scope), bar, [1], (src,))
    if expect in (None, 64, 'shifted'):
        # Shifted expects have the same total byte count across eight rounds,
        # but the individual generations still mismatch.
        assert any(r['code'] == 'ws_transaction_byte_mismatch' for r in result['requirements'])
        assert not result['relations']
        return
    assert not result['requirements']
    assert result['channels'][0]['status'] == 'closed'
    assert result['channels'][0]['arrival_strands'][0]['credit'] == 1
    expected_reasons = {'barrier_arrival', 'tma_transaction_complete'}
    if expect is not None:
        expected_reasons.add('barrier_transaction_expected')
        assert result['channels'][0]['transaction_balance']['basis'] == 'bytes_per_generation'
    assert {r['reason'] for r in result['relations']} == expected_reasons
    assert result['channels'][0]['exit_state']['next_generation'] == (8 if loop else 1)


def test_inactive_inner_coordinates_do_not_exhaust_outer_protocol_proof():
    tvm, t = api()
    tx, task, k, p, wg = [t.Var(s, 'int32') for s in ('tx', 'task', 'k', 'p', 'wg')]
    bar = t.decl_buffer((1,), 'uint64', name='bar', scope='shared.barrier')
    arrival = t.IfThenElse(t.And(k == 2, task < 6),
        t.Evaluate(intrin(t, 'handle', 'tirx.ptx_arrive_barrier', bar[0])), None)
    body = t.For(task, 0, 7, t.ForKind.SERIAL,
        t.For(k, 0, 64, t.ForKind.SERIAL, t.For(wg, 0, 2, t.ForKind.UNROLLED,
            t.For(p, 0, 2, t.ForKind.UNROLLED, arrival))))
    scope = t.AttrStmt(tvm.runtime.convert([32]), 'kWarpSpecializationScope', 0, body)
    iv = t.IterVar(tvm.ir.Range(0, 32), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    prepared, result = prepare(t.AttrStmt(iv, 'thread_extent', 32, scope), bar, [32], select=False)
    assert not any(r['code'] == 'ws_protocol_scalar_proof_budget' for r in result['requirements'])
    rows = [r for r in result['streams'] if r['action'] == 'arrive']
    assert sum(r['count'] for r in rows) == 6 * 4, result['requirements']
    assert all(2 in dict(r['inner_bindings']).values() for r in rows)


@pytest.mark.parametrize('obstacle', [None, 'wait_inside', 'wait_after', 'short_bytes'])
def test_finite_tma_batch_keeps_all_occurrences_in_one_generation(obstacle):
    tvm, t = api()
    tx, wg, p = [t.Var(s, 'int32') for s in ('tx', 'wg', 'p')]
    src = t.decl_buffer((16, 1), 'float16', name='src')
    dst = t.decl_buffer((64,), 'float16', name='dst', scope='shared')
    bar = t.decl_buffer((1,), 'uint64', name='bar', scope='shared.barrier')
    descriptor = intrin(t, 'handle', 'tl.create_tma_descriptor', 6, 2, src.data,
        1, 16, t.IntImm('int64', 2), t.IntImm('int64', 2), 1, 16, 1, 1, 0, 0, 2, 0)
    copy = t.Evaluate(intrin(t, 'handle', 'tl.tma_load', descriptor, bar[0],
        intrin(t, 'handle', 'tl.access_ptr', dst[16 * (2 * wg + p)], 16, 2), 0, 0, 0))
    def elected(stmt):
        return t.IfThenElse(intrin(t, 'bool', 'tl.tl_shuffle_elect', 128), stmt, None)
    wait = lambda phase: t.Evaluate(intrin(t, 'handle', 'tl.mbarrier_wait_parity', bar[0], phase))
    inner = t.SeqStmt([copy, wait(1)]) if obstacle == 'wait_inside' else copy
    batch = t.For(wg, 0, 2, t.ForKind.UNROLLED, t.For(p, 0, 2, t.ForKind.UNROLLED, inner))
    producer = [elected(t.Evaluate(intrin(t, 'handle', 'tl.mbarrier_expect_tx', bar[0],
                                         32 if obstacle == 'short_bytes' else 128))), elected(batch)]
    if obstacle == 'wait_after':
        producer.append(elected(wait(1)))
    producer.append(elected(t.Evaluate(intrin(t, 'handle', 'tirx.ptx_arrive_barrier', bar[0]))))
    scope = t.AttrStmt(tvm.runtime.convert([128, 128]), 'kWarpSpecializationScope', 0,
                      t.IfThenElse(tx < 128, t.SeqStmt(producer), wait(0)))
    iv = t.IterVar(tvm.ir.Range(0, 256), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    prepared, result = prepare(t.AttrStmt(iv, 'thread_extent', 256, scope), bar, [1], (src,))
    if obstacle:
        code = 'ws_transaction_byte_mismatch' if obstacle == 'short_bytes' else 'ws_transaction_generation_unresolved'
        assert any(r['code'] == code for r in result['requirements']), result['requirements']
        assert not result['relations']
        return
    assert not result['requirements']
    assert result['channels'][0]['status'] == 'closed'
    copies = [r for r in result['relations'] if r['reason'] == 'tma_transaction_complete']
    assert len(copies) == 2
    assert len({tuple(r['source_inner_bindings']) for r in copies}) == 2
    assert sum(r['source_coordinates']['count'] for r in copies) == 4
    for relation in copies:
        assert relation['source_coordinates']['step'] == 1
        assert relation['target_coordinates'] == dict(kind='once', first=0, step=0, count=2)
        assert relation['generations']['count'] == 1 and relation['distance'] is None
    assert not result['coupled_loop_groups']
    # The graph consumes the paired map without creating a new source operation.
    assert not any(r['code'].startswith('ws_handoff_') for r in prepared.graph_analysis.get('requirements', ()))
    graph_copies = [r for r in prepared.graph_analysis.get('relations', ())
                    if 'tma_transaction_complete' in r.get('reasons', ())]
    assert graph_copies, prepared.graph_analysis
