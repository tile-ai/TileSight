"""Uniform shuffle values use participation facts, not an assumed lane zero."""
import pytest
from conftest import needs_tilelang
from test_frontend_s3 import api, analyze
from test_frontend_call_effects import intrin
from tilesight_for_tilelang.frontend.query import Query

pytestmark = needs_tilelang


@pytest.mark.parametrize('name', ['tl.shfl_sync', 'tirx.tvm_warp_shuffle'])
@pytest.mark.parametrize('mode', ['constant', 'local', 'per_lane', 'partial', 'unknown_shared', 'bad_width'])
def test_uniform_shuffle_requires_known_payload_and_complete_cohorts(name, mode):
    tvm, t = api()
    tx = t.Var('tx', 'int32')
    local = t.decl_buffer((1,), 'int32', name='local', scope='local')
    shared = t.decl_buffer((1,), 'int32', name='shared', scope='shared')
    out = t.decl_buffer((128,), 'int32', name='out')
    value = local[0] if mode == 'local' else tx if mode == 'per_lane' else shared[0] if mode == 'unknown_shared' else 64
    args = [t.IntImm('uint32', 0xffffffff), value, 0, 3 if mode == 'bad_width' else 32]
    if name == 'tirx.tvm_warp_shuffle':args.append(32)
    call = intrin(t, 'int32', name, *args)
    body = t.IfThenElse(tx < (16 if mode == 'partial' else 64), t.BufferStore(out, call, [tx]), None)
    if mode == 'local':body = t.SeqStmt([t.BufferStore(local, 64, [0]), body])
    iv = t.IterVar(tvm.ir.Range(0, 128), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    m = analyze(t.AttrStmt(iv, 'thread_extent', 128, body), (out,))
    op = next(o for o in m.operations.values() if o.semantics['opcode'] == name)
    ref = m.source_operations[op.instance_id]['expr_ref']
    q = Query(m)
    ctx = m.contexts[op.execution_context_ref]
    for view in (ctx, q.session.bound_context(ctx, {ctx.axes[0]['axis_id']: 0})):
        result = q.resolve(ref, view)
        if mode in ('constant', 'local'):
            assert result.state == 'known' and int(result.value) == 64
        else:
            assert result.state == 'unresolved'


def test_published_uniform_shuffle_flows_to_closed_loop_extent():
    tvm, t = api()
    tx, k = t.Var('tx', 'int32'), t.Var('k', 'int32')
    shared = t.decl_buffer((1,), 'int32', name='shared', scope='shared')
    count = t.decl_buffer((1,), 'int32', name='count', scope='local')
    out = t.decl_buffer((128,), 'int32', name='out')
    call = intrin(t, 'int32', 'tl.shfl_sync', t.IntImm('uint32', 0xffffffff), shared[0], 0, 32)
    body = t.SeqStmt([
        t.IfThenElse(tx == 0, t.BufferStore(shared, 8, [0]), None),
        t.Evaluate(intrin(t, 'int32', 'tirx.tvm_storage_sync', 'shared')),
        t.BufferStore(count, call, [0]),
        t.For(k, 0, count[0], t.ForKind.SERIAL, t.BufferStore(out, k, [tx]))])
    iv = t.IterVar(tvm.ir.Range(0, 128), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    m = analyze(t.AttrStmt(iv, 'thread_extent', 128, body), (out,))
    from tilesight_for_tilelang.frontend.scenarios import select_scenarios
    m = select_scenarios(m)
    axes = [a for ctx in m.contexts.values() for a in ctx.axes if a['kind'] == 'temporal_loop']
    assert axes and all(a['extent'].state == 'known' and int(a['extent'].value) == 8 for a in axes)


@pytest.mark.parametrize('local_payload', [False, True])
@pytest.mark.parametrize('lane_dependent', [False, True])
def test_shuffle_keeps_uniform_task_formula_without_binding_lane(local_payload, lane_dependent):
    tvm, t = api()
    tx, k = t.Var('tx', 'int32'), t.Var('k', 'int32')
    local = t.decl_buffer((1,), 'int32', name='local', scope='local')
    out = t.decl_buffer((64,), 'int32', name='out')
    formula = k + (tx if lane_dependent else 3)
    call = intrin(t, 'int32', 'tl.shfl_sync', t.IntImm('uint32', 0xffffffff),
                  local[0] if local_payload else formula, 0, 32)
    body = t.BufferStore(out, call, [tx])
    if local_payload:
        body = t.SeqStmt([t.BufferStore(local, formula, [0]), body])
    body = t.For(k, 0, 8, t.ForKind.SERIAL, body)
    iv = t.IterVar(tvm.ir.Range(0, 64), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    m = analyze(t.AttrStmt(iv, 'thread_extent', 64, body), (out,))
    op = next(o for o in m.operations.values() if o.semantics['opcode'] == 'tl.shfl_sync')
    ref = m.source_operations[op.instance_id]['expr_ref']
    q = Query(m)
    ctx = m.contexts[op.execution_context_ref]
    physical = next(a['axis_id'] for a in ctx.axes if a['kind'] == 'physical_thread')
    for view in (ctx, q.session.bound_context(ctx, {physical: 0})):
        result = q.resolve(ref, view)
        if lane_dependent:
            assert result.state == 'unresolved'
        else:
            assert result.state == 'known'
            assert q.analyzer(view).can_prove(result.value == k + 3)


def test_resolved_boolean_mask_is_a_literal_for_loop_count_consumers():
    _, t = api()
    out = t.decl_buffer((1,), 'int32', name='out')
    mask = intrin(t, 'bool', 'tirx.bitwise_and', t.const(True, 'bool'), t.const(False, 'bool'))
    m = analyze(t.BufferStore(out, t.Cast('int32', mask), [0]), (out,))
    op = next(o for o in m.operations.values() if o.semantics['opcode'] == 'tirx.bitwise_and')
    q = Query(m)
    f = q.resolve(m.source_operations[op.instance_id]['expr_ref'], m.contexts[op.execution_context_ref])
    assert f.state == 'known' and type(f.value).__name__ == 'IntImm' and int(f.value) == 0
