"""Low-level WGMMA: descriptor payloads, warpgroup units and explicit queues."""
import pytest
from conftest import needs_tilelang
from test_frontend_s3 import api
from test_frontend_s5 import bind, profile
from test_frontend_call_effects import intrin, ptr
from tilesight_for_tilelang.frontend.work.integrate import number

pytestmark = needs_tilelang


def fixture(rs=False, threads=128, scale=0, initialized=True, queue=True):
    tvm, t = api()
    a = t.decl_buffer((8192,), 'float16', name='a', scope='local' if rs else 'shared')
    b = t.decl_buffer((16384,), 'float16', name='b', scope='shared')
    c = t.decl_buffer((128,), 'float32', name='c', scope='local')
    da = t.decl_buffer((1,), 'uint64', name='da', scope='local')
    db = t.decl_buffer((1,), 'uint64', name='db', scope='local')
    meta = t.decl_buffer((1,), 'int32', name='meta', scope='shared')
    out = t.decl_buffer((1,), 'int32', name='out')
    tx = t.Var('tx', 'int32')
    rows = [t.IfThenElse(tx == 0, t.BufferStore(meta, 64, [0]), None)]
    if initialized:
        for descriptor, payload in ((db, b),) if rs else ((da, a), (db, b)):
            rows += [t.Evaluate(intrin(t, 'handle', 'tl.initialize_wgmma_descriptor',
                                      descriptor[0], ptr(t, payload, 1), 1, 1, 64)),
                     t.Evaluate(intrin(t, 'handle', 'tl.increase_descriptor_offset', descriptor[0], 256))]
    if rs:
        call = intrin(t, 'handle', 'tl.ptx_wgmma_rs', 'm64n128k16', t.IntImm('bool', True),
                      'fp16', 'fp16', 'fp32', a.data, 8, db.data, 4, c.data, 16, scale, 1, 1)
    else:
        call = intrin(t, 'handle', 'tl.ptx_wgmma_ss', 'm64n128k16', t.IntImm('bool', True), t.IntImm('bool', True),
                      'fp16', 'fp16', 'fp32', da.data, 2, db.data, 4, c.data, 16, scale, 1, 1)
    rows.append(t.Evaluate(call))
    if queue:
        rows += [t.Evaluate(intrin(t, 'handle', 'tl.warpgroup_commit_batch')),
                 t.Evaluate(intrin(t, 'handle', 'tl.warpgroup_wait', 0))]
    rows.append(t.IfThenElse(tx == 0, t.BufferStore(out, meta[0], [0]), None))
    iv = t.IterVar(tvm.ir.Range(0, threads), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    body = t.SeqStmt([t.DeclBuffer(buffer) for buffer in (a, b, c, da, db)] + rows)
    return t.AttrStmt(iv, 'thread_extent', threads, body), (out,)


@pytest.mark.parametrize('rs', [False, True])
@pytest.mark.parametrize('threads', [128, 256])
def test_wgmma_work_is_per_group_and_descriptor_is_not_the_payload(rs, threads):
    from tilesight_for_tilelang.frontend.dependency.facts import Facts
    body, buffers = fixture(rs, threads)
    m = bind(body, buffers)
    op = next(o for o in m.operations.values() if o.semantics['opcode'].startswith('tl.ptx_wgmma_'))
    changed = {m.storages[d.symbol_ref]['name'] for d in m.definitions.values() if d.kind == 'effect'}
    assert changed <= {'da', 'db', 'c'} and 'c' in changed
    assert number(profile(m, op, 'flops')['total'].value) == 2 * 64 * 128 * 16 * (threads // 128)
    source_names = []
    for f in op.semantics['matrix_instruction']['fragments'][:2]:
        operand = op.operands[f['pointer_argument']]
        address = operand.address.value
        source_names.append(m.storages[address['storage_ref']]['name'])
        if f['representation'] == 'descriptor':
            assert address['footprint_precision'] == 'storage_conservative'
            assert not address['offsets']
            assert int(address['descriptor_byte_offset'].value) == 256 + 16 * (4 if f is op.semantics['matrix_instruction']['fragments'][1] else 2)
            assert len(address['descriptor_definition_refs']) == 2
    assert source_names == ['a', 'b']
    event = Facts(m).event(op.instance_id, {}, '')
    access_names = {(m.storages[a.storage_ref]['name'], a.mode) for a in event.accesses}
    assert ('a', 'read') in access_names and ('b', 'read') in access_names
    assert ('db', 'read') in access_names and (rs or ('da', 'read') in access_names)
    assert ('c', 'write') in access_names and ('c', 'read') not in access_names
    c_write = next(a for a in event.accesses if a.mode == 'write')
    assert tuple(map(int, c_write.offsets)) == (16,)
    assert tuple(map(int, c_write.extents)) == (64,)
    assert not event.completion_contract['implicit_commit']
    assert not m.findings


def test_descriptor_failure_keeps_targeted_effects_and_arithmetic_work():
    from tilesight_for_tilelang.frontend.dependency.facts import Facts
    body, buffers = fixture(initialized=False)
    m = bind(body, buffers)
    op = next(o for o in m.operations.values() if o.semantics['opcode'] == 'tl.ptx_wgmma_ss')
    assert op.operands[6].address.reason == 'wgmma_descriptor_source_unresolved'
    assert number(profile(m, op, 'flops')['total'].value) == 262144
    e = Facts(m).event(op.instance_id, {}, '')
    assert not any(a.mode == 'write' and a.storage_ref is None for a in e.accesses)
    assert {m.storages[d.symbol_ref]['name'] for d in m.definitions.values() if d.kind == 'effect'} == {'c'}


@pytest.mark.parametrize('rs', [False, True])
def test_wgmma_explicit_commit_is_shared_by_ordinary_and_ws_queue_parsers(rs):
    from tilesight_for_tilelang.frontend.dependency import analyze_dependencies
    from tilesight_for_tilelang.frontend.dependency.facts import Facts
    from tilesight_for_tilelang.frontend.dependency.ws.prepare import prepare
    from tilesight_for_tilelang.frontend.dependency.ws.queues import analyze
    body, buffers = fixture(rs, scale=1)
    m = bind(body, buffers)
    p = analyze_dependencies(m).dependency_plan
    assert not [q for r in p.regions.values() for q in r.requirements if 'wgmma' in q['code'] or 'async' in q['code']]
    assert any('async_wait_complete' in e.reasons for r in p.regions.values() for e in r.constraints)
    facts = Facts(m)
    prepared = prepare(facts, m.nodes[m.root_ref])
    queues = analyze(facts, prepared)
    assert not queues['requirements']
    assert queues['strands']
    assert any(r['source_event'] == 'done' for s in queues['strands'] for r in s['relations'])


def test_wgmma_requires_a_complete_aligned_128_thread_group():
    body, buffers = fixture(threads=64)
    m = bind(body, buffers)
    op = next(o for o in m.operations.values() if o.semantics['opcode'] == 'tl.ptx_wgmma_ss')
    assert 'matrix_incomplete_warpgroup' in op.work['unresolved_fields']


def test_low_level_submission_without_commit_stays_open():
    from tilesight_for_tilelang.frontend.dependency.facts import Facts
    from tilesight_for_tilelang.frontend.dependency.ws.prepare import prepare
    from tilesight_for_tilelang.frontend.dependency.ws.queues import analyze
    from tilesight_for_tilelang.frontend.dependency import analyze_dependencies
    body, buffers = fixture(queue=False)
    m = bind(body, buffers)
    facts = Facts(m)
    result = analyze(facts, prepare(facts, m.nodes[m.root_ref]))
    strand, = result['strands']
    assert strand['exit_state']['uncommitted']
    assert strand['exit_state']['committed_group_count'] == 0
    p = analyze_dependencies(m).dependency_plan
    assert any('uncommitted' in str(r.boundary) or 'uncommitted' in str(r.requirements)
               for r in p.regions.values())


def test_wgmma_s7_uses_instruction_mnk_and_closed_work():
    from tilesight_for_tilelang.frontend.dependency import analyze_dependencies
    from tilesight_for_tilelang.frontend.assembly.operations import bind as assemble
    body, buffers = fixture()
    m = bind(body, buffers)
    op = next(o for o in m.operations.values() if o.semantics['opcode'] == 'tl.ptx_wgmma_ss')
    plan = analyze_dependencies(m).dependency_plan
    event = next(e for r in plan.regions.values() for e in r.events.values()
                 if e.operation_ref == op.instance_id)
    row, issues = assemble(plan.model, event, ())
    assert not issues
    assert row.family == 'gemm'
    assert all(dict(row.attributes)[k] == v for k, v in zip(('m', 'n', 'k'), (64, 128, 16)))
    assert next(q.value for q in row.quantities if q.metric == 'flops') == 262144
