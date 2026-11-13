"""Conditional loops retain backedges; they are never interpreted as one pass."""
import pytest
from conftest import needs_tilelang
from test_frontend_s3 import api, stores, value
from test_frontend_s0 import run, lazy
from tilesight_for_tilelang.frontend.pipeline import analyze_s3

pytestmark = needs_tilelang


@pytest.mark.parametrize('stage', [analyze_s3, None])
def test_while_exit_and_iteration_count_remain_unknown(stage):
    _, t = api()
    state = t.decl_buffer((1,), 'int32', name='state', scope='local')
    out = t.decl_buffer((1,), 'int32', name='out')
    body = t.SeqStmt([t.BufferStore(state, 0, [0]),
        t.While(state[0] < 8, t.BufferStore(state, state[0] + 1, [0])),
        t.BufferStore(out, state[0], [0])])
    m = run(body, (out,), **({'stage': stage} if stage else {}))
    loop = next(n for n in m.nodes.values() if n.kind == 'while')
    assert loop.attributes['condition_evaluation'] == 'entry_and_backedge'
    header = next(d for d in m.definitions.values() if d.kind == 'loop_header')
    exit_ = next(d for d in m.definitions.values() if d.kind == 'loop_exit')
    assert len(header.input_refs) == 2 and header.input_refs[1] != header.input_refs[0]
    assert exit_.loop_ref == loop.node_id
    assert value(stores(m)[-1]).state == 'unresolved'
    assert not any(f['stage'] == 'S1' for f in m.findings)
    assert any(f['code'] == 'conditional_loop_extent_unresolved' for f in m.findings)
    inner = next(o for o in stores(m) if any(a['axis_id'] == loop.attributes['axis_id']
                 for a in m.contexts[o.execution_context_ref].axes))
    ctx = m.contexts[inner.execution_context_ref]
    assert (loop.expr_refs['condition'], True) in ctx.source_reachability
    if stage is None:
        assert all(m.work_profiles[r]['total'].state != 'known' for r in inner.work['profile_refs'])


def test_literal_false_while_preserves_entry_state_and_has_no_active_body():
    _, t = api()
    state = t.decl_buffer((1,), 'int32', name='state', scope='local')
    out = t.decl_buffer((1,), 'int32', name='out')
    m = run(t.SeqStmt([t.BufferStore(state, 3, [0]),
        t.While(t.const(False, 'bool'), t.BufferStore(state, 99, [0])),
        t.BufferStore(out, state[0], [0])]), (out,))
    assert int(value(stores(m)[-1]).value) == 3
    assert len(stores(m)) == 2
    assert not m.findings


def test_lazy_while_condition_is_not_hoisted_outside_backedge():
    _, t = api()
    state = t.decl_buffer((1,), 'int32', name='state', scope='local')
    out = t.decl_buffer((1,), 'int32', name='out')
    condition = lazy(t, state[0] < 4, 1, 0) != 0
    m = run(t.SeqStmt([t.BufferStore(state, 0, [0]),
        t.While(condition, t.BufferStore(state, state[0] + 1, [0])),
        t.BufferStore(out, state[0], [0])]), (out,), stage=analyze_s3)
    loop = next(n for n in m.nodes.values() if n.kind == 'while')
    assert not m.normalizations
    assert m.expressions[loop.expr_refs['condition']].raw.same_as(loop.raw.condition)
    assert value(stores(m)[-1]).state == 'unresolved'


def test_shared_publication_does_not_turn_while_into_one_iteration():
    tvm, t = api()
    shared = t.decl_buffer((1,), 'int32', name='shared', scope='shared')
    out = t.decl_buffer((1,), 'int32', name='out')
    tx = t.Var('tx', 'int32')
    iv = t.IterVar(tvm.ir.Range(0, 32), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    m = run(t.AttrStmt(iv, 'thread_extent', 32, t.SeqStmt([t.BufferStore(shared, 0, [0]),
        t.While(shared[0] < 8, t.BufferStore(shared, shared[0] + 1, [0])),
        t.Evaluate(t.call_intrin('int32', 'tirx.tvm_storage_sync', 'shared')),
        t.BufferStore(out, shared[0], [0])])), (out,), stage=analyze_s3)
    assert any(d.kind == 'publication' for d in m.definitions.values())
    assert value(stores(m)[-1]).state == 'unresolved'
