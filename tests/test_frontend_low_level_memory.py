"""Low-level memory instructions retain targets, units and async obligations."""
import pytest
from conftest import needs_tilelang
from test_frontend_s3 import api
from test_frontend_s5 import bind, profile
from test_frontend_transfer_work import threaded
from test_frontend_call_effects import intrin, ptr
from tilesight_for_tilelang.frontend.work.integrate import number

pytestmark = needs_tilelang


def tma_fixture(rank_mismatch=False, symbolic_box=False, data_type=6, element_stride=1):
    tvm, t = api()
    src = t.decl_buffer((1024, 128), 'float16', name='src')
    dst = t.decl_buffer((16384,), 'float16', name='dst', scope='shared')
    bar = t.decl_buffer((2,), 'uint64', name='bar', scope='shared.barrier')
    n = t.Var('n', 'int32') if symbolic_box else 64
    desc = intrin(t, 'handle', 'tl.create_tma_descriptor', data_type, 2, src.data,
                  128, 1024, t.IntImm('int64', 2), t.IntImm('int64', 256),
                  n, 128, 1, element_stride, 0, 3, 2, 0)
    coords = [0] if rank_mismatch else [0, 128]
    call = intrin(t, 'handle', 'tl.tma_load', desc, bar[1], ptr(t, dst, 2), *coords, 0)
    tx = t.Var('tx', 'int32')
    body = threaded(tvm, t, tx, t.IfThenElse(tx == 0, t.Evaluate(call), None))
    return body, src


def test_tensor_map_targets_pointer_argument_not_dtype_and_counts_box_per_issuer():
    body, src = tma_fixture()
    m = bind(body, (src,))
    op = next(o for o in m.operations.values() if o.semantics['opcode'] == 'tl.tma_load')
    source = next(p for p in op.operands if p.operand_id.endswith('/arg:0')).address
    assert source.state == 'known'
    assert m.storages[source.value['storage_ref']]['name'] == 'src'
    assert tuple(map(int, source.value['extents'])) == (64, 128)
    assert source.value['tensor_map']['rank'] == 2
    assert op.semantics['effects'] == [(0, 'read'), (2, 'write')]
    for metric in ('read_bytes', 'write_bytes'):
        p = profile(m, op, metric)
        assert number(p['total'].value) == 16384
        assert p['quantity']['basis'] == 'scalar_invocation'
    assert not m.findings
    # No extra payload read is attributed to descriptor construction.
    descriptors = [o for o in m.operations.values() if o.semantics['opcode'] == 'tl.create_tma_descriptor']
    assert len(descriptors) == 1 and not descriptors[0].semantics['effects']
    assert descriptors[0].work['disposition'] == 'dependency_only'


def test_tma_load_keeps_explicit_arrival_separate_and_uses_descriptor_transaction_size():
    from test_frontend_s6 import analyze
    body, src = tma_fixture()
    plan = analyze(body, (src,))
    c, = [p['contract'] for r in plan.regions.values() for p in r.boundary.get('tma_protocol_inputs', ())]
    assert c['mechanism'] == 'mbarrier' and not c['missing_fields']
    assert tuple(map(int, c['transaction']['extents'])) == (64, 128)
    assert int(c['resource']['offsets'][0]) == 1
    assert 'emit_arrive' not in c['annotations']
    assert 'implicit_commit' not in c
    assert any(q['code'] == 'tma_completion_generation_unresolved' for r in plan.regions.values() for q in r.requirements)


@pytest.mark.parametrize('code, expected', [(0, 8192), (6, 16384), (13, None)])
def test_tensor_map_encoding_owns_byte_width_not_allocation_dtype(code, expected):
    body, src = tma_fixture(data_type=code)
    m = bind(body, (src,))
    op = next(o for o in m.operations.values() if o.semantics['opcode'] == 'tl.tma_load')
    for metric in ('read_bytes', 'write_bytes'):
        total = profile(m, op, metric)['total']
        if expected is None:
            assert total.state == 'unresolved'
        else:
            assert number(total.value) == expected


def test_descriptor_rank_mismatch_is_a_local_consumer_requirement():
    from test_frontend_s6 import analyze
    body, src = tma_fixture(rank_mismatch=True)
    m = bind(body, (src,))
    op = next(o for o in m.operations.values() if o.semantics['opcode'] == 'tl.tma_load')
    assert profile(m, op, 'read_bytes')['total'].state == 'unresolved'
    plan = analyze(body, (src,))
    c, = [p['contract'] for r in plan.regions.values() for p in r.boundary.get('tma_protocol_inputs', ())]
    assert 'tensor_map_rank' in c['missing_fields']
    assert not any(f['stage'] == 'S1' for f in m.findings)


def store_fixture(read=True, reduction=0):
    tvm, t = api()
    dst = t.decl_buffer((1024, 128), 'float16', name='dst')
    src = t.decl_buffer((8192,), 'float16', name='src', scope='shared')
    meta = t.decl_buffer((1,), 'int32', name='meta', scope='shared')
    out = t.decl_buffer((1,), 'int32', name='out')
    desc = intrin(t, 'handle', 'tl.create_tma_descriptor', 6, 2, dst.data,
                  128, 1024, t.IntImm('int64', 2), t.IntImm('int64', 256),
                  64, 128, 1, 1, 0, 3, 2, 0)
    call = intrin(t, 'handle', 'tl.tma_store', desc, ptr(t, src, 1), 0, 128, reduction, 0)
    wait_args = [0] if read is None else [0, t.IntImm('bool', read)]
    statements = t.SeqStmt([t.BufferStore(meta, 64, [0]), t.Evaluate(call),
        t.Evaluate(intrin(t, 'handle', 'tl.tma_store_arrive')),
        t.Evaluate(intrin(t, 'handle', 'tl.tma_store_wait', *wait_args)),
        t.BufferStore(out, meta[0], [0])])
    tx = t.Var('tx', 'int32')
    return threaded(tvm, t, tx, t.IfThenElse(tx == 0, statements, None)), (dst, out)


@pytest.mark.parametrize('read,scope', [(True, 'source_read'), (False, 'full_transfer'), (None, 'source_read')])
def test_tma_store_limits_writes_and_exports_distinct_completion_scope(read, scope):
    from tilesight_for_tilelang.frontend.dependency.facts import Facts
    from tilesight_for_tilelang.frontend.dependency.completion import protocol_contract
    from test_frontend_s3 import stores, value
    body, buffers = store_fixture(read)
    m = bind(body, buffers)
    ops = {o.semantics['opcode']: o for o in m.operations.values() if o.active}
    op = ops['tl.tma_store']
    assert op.semantics['effects'] == [(1, 'read'), (0, 'write')]
    assert int(value(stores(m)[-1]).value) == 64
    # Queue operations do not manufacture unknown writes to unrelated metadata.
    changed = {m.storages[d.symbol_ref]['name'] for d in m.definitions.values() if d.kind == 'effect'}
    assert changed == {'dst'}
    for metric in ('read_bytes', 'write_bytes'):
        assert number(profile(m, op, metric)['total'].value) == 16384
    f = Facts(m)
    contract = protocol_contract(op, f.event(op.instance_id, {}, ''), f)
    assert contract['mechanism'] == 'tma_store_group' and not contract['missing_fields']
    assert int(contract['transaction']['extents'][0]) == 64
    assert 'implicit_commit' not in contract
    commit, wait = ops['tl.tma_store_arrive'], ops['tl.tma_store_wait']
    assert protocol_contract(commit, f.event(commit.instance_id, {}, ''), f)['action'] == 'commit'
    wc = protocol_contract(wait, f.event(wait.instance_id, {}, ''), f)
    assert wc['action'] == 'wait' and wc['completion_scope'] == scope
    assert not m.findings


def test_tma_reduction_store_is_not_misregistered_as_a_copy():
    body, buffers = store_fixture(reduction=1)
    m = bind(body, buffers)
    op = next(o for o in m.operations.values() if o.semantics['opcode'] == 'tl.tma_store')
    assert op.semantics['kind'] == 'unknown'
    assert op.semantics['transfer'] is None


def test_nonunit_element_stride_does_not_silently_use_unit_stride_volume():
    from test_frontend_s6 import analyze
    body, src = tma_fixture(element_stride=2)
    m = bind(body, (src,))
    op = next(o for o in m.operations.values() if o.semantics['opcode'] == 'tl.tma_load')
    assert profile(m, op, 'read_bytes')['total'].state == 'unresolved'
    plan = analyze(body, (src,))
    c, = [p['contract'] for r in plan.regions.values() for p in r.boundary.get('tma_protocol_inputs', ())]
    assert 'tensor_map_element_stride_geometry' in c['missing_fields']


@pytest.mark.parametrize('matrices', [1, 2, 4])
@pytest.mark.parametrize('transpose', [0, 1])
def test_stmatrix_counts_complete_warps_and_binds_only_shared_write(matrices, transpose):
    from tilesight_for_tilelang.frontend.dependency.facts import Facts
    from tilesight_for_tilelang.frontend.assembly.operations import bind as bind_operation
    tvm, t = api()
    dst = t.decl_buffer((512,), 'float16', name='dst', scope='shared')
    tx = t.Var('tx', 'int32')
    call = intrin(t, 'handle', 'tl.ptx_stmatrix', transpose, matrices, ptr(t, dst, 2),
                  *[t.IntImm('uint32', i) for i in range(matrices)], 'm8n8')
    m = bind(threaded(tvm, t, tx, t.Evaluate(call)))
    op = next(o for o in m.operations.values() if o.semantics['opcode'] == 'tl.ptx_stmatrix')
    assert op.semantics['effects'] == [(2, 'write')]
    assert op.semantics['completion'] == 'synchronous'
    assert number(profile(m, op, 'write_bytes')['total'].value) == matrices * 128
    assert not m.findings
    event = Facts(m).event(op.instance_id, {}, '')
    assert len(event.accesses) == 1 and event.accesses[0].mode == 'write'
    from tilesight_for_tilelang.frontend.dependency import analyze_dependencies
    plan = analyze_dependencies(m).dependency_plan
    event = next(e for r in plan.regions.values() for e in r.events.values()
                 if e.operation_ref == op.instance_id)
    row, issues = bind_operation(plan.model, event, ())
    assert not issues and row.family == 'scalar' and row.name == 'store'
    assert next(q.value for q in row.quantities if q.metric == 'write_bytes') == matrices * 128


def test_partial_warp_does_not_claim_valid_matrix_store_quantity():
    tvm, t = api()
    dst = t.decl_buffer((512,), 'float16', name='dst', scope='shared')
    tx = t.Var('tx', 'int32')
    call = intrin(t, 'handle', 'tl.ptx_stmatrix', 0, 1, ptr(t, dst, 2), t.IntImm('uint32', 0), 'm8n8')
    m = bind(threaded(tvm, t, tx, t.IfThenElse(tx < 16, t.Evaluate(call), None)))
    op = next(o for o in m.operations.values() if o.semantics['opcode'] == 'tl.ptx_stmatrix')
    assert profile(m, op, 'write_bytes')['total'].state == 'unresolved'
    assert 'stmatrix_complete_warp_domain_unresolved' in op.work['unresolved_fields']


def test_thread_election_has_no_memory_mutation_and_is_not_a_numerical_fallback():
    from test_frontend_call_effects import analyze, store_value
    from test_frontend_s4 import run
    from tilesight_for_tilelang.frontend.query import Query
    tvm, t = api()
    local = t.decl_buffer((1,), 'int32', name='local', scope='local')
    out = t.decl_buffer((32,), 'int32', name='out')
    elect = intrin(t, 'bool', 'tl.tl_shuffle_elect', 32)
    m = analyze(t, t.SeqStmt([t.BufferStore(local, 7, [0]), t.Evaluate(ptr(t, local, 3)),
                             t.Evaluate(elect), t.BufferStore(out, local[0], [0])]), (out,))
    assert int(store_value(m).value) == 7
    op = next(o for o in m.operations.values() if o.semantics['opcode'] == 'tl.tl_shuffle_elect')
    assert not op.semantics['effects'] and op.semantics['thread_election']['elected_count_per_active_warp'] == 1
    tx = t.Var('tx', 'int32')
    m = run(threaded(tvm, t, tx, t.IfThenElse(elect, t.BufferStore(out, 1, [tx]),
                                           t.BufferStore(out, 2, [tx]))), (out,))
    branch = next(n for n in m.nodes.values() if n.kind == 'branch')
    assert branch.selected_edge is None
    ctx = m.contexts[branch.entry_context_ref]
    ref = branch.expr_refs['predicate']
    fact = Query(m).resolve(ref, ctx, 'structure')
    assert fact.reason == 'elected_active_lane_identity_unresolved'
    assert branch.attributes['predicate_attribution']['value_axis_ids']
