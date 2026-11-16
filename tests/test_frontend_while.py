"""Conditional loops retain backedges; they are never interpreted as one pass."""
import pytest
from conftest import needs_tilelang
from test_frontend_s3 import api, stores, value
from test_frontend_s0 import run, lazy
from tilesight_for_tilelang.frontend.pipeline import analyze_s3

pytestmark = needs_tilelang


@pytest.mark.parametrize('stage', [analyze_s3, None])
def test_while_source_exit_stays_unknown_with_a_separate_two_round_model(stage):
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
    assert any(f['code'] == 'conditional_loop_extent_unresolved' for f in m.findings) == (stage is analyze_s3)
    inner = next(o for o in stores(m) if any(a['axis_id'] == loop.attributes['axis_id']
                 for a in m.contexts[o.execution_context_ref].axes))
    ctx = m.contexts[inner.execution_context_ref]
    assert (loop.expr_refs['condition'], True) in ctx.source_reachability
    if stage is None:
        axis = next(a for a in ctx.axes if a['axis_id'] == loop.attributes['axis_id'])
        assert int(axis['extent'].value) == 2 and axis['extent'].certainty == 'modeled'
        assert axis['source_extent'].state == 'unresolved'
        assert not axis['extent_model']['is_upper_bound']
        assert (loop.expr_refs['condition'], True) not in ctx.effective_model_guards
        assert inner.work['profile_refs']
        assert all(m.work_profiles[r]['total'].state == 'known' for r in inner.work['profile_refs'])
        from tilesight_for_tilelang.frontend.dependency import analyze_dependencies
        dep = analyze_dependencies(m)
        region = next(r for r in dep.dependency_plan.regions.values() if r.kind == 'pipeline')
        assert not any(f['code'] == 'loop_extent_unresolved' for f in dep.findings)
        assert any(e.distance == 1 and e.source == e.target for e in region.constraints)
        assert value(stores(dep)[-1]).state == 'unresolved'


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


def test_inactive_nested_while_does_not_acquire_two_rounds():
    _, t = api()
    out = t.decl_buffer((1,), 'int32', name='out')
    m = run(t.While(t.const(False, 'bool'), t.While(out[0] < 8,
                 t.BufferStore(out, out[0]+1, [0]))), (out,))
    assert not any(n.attributes.get('extent_model') for n in m.nodes.values())
    assert not any(o.active for o in m.operations.values())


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


def test_two_round_policy_preserves_source_module_and_excludes_ws():
    from tilesight_for_tilelang.frontend.scenarios import select_scenarios
    _, t = api()
    out = t.decl_buffer((1,), 'int32', name='out')
    source = run(t.While(out[0] < 8, t.BufferStore(out, out[0]+1, [0])),
                 (out,), stage=analyze_s3)
    source_findings = list(source.findings)
    model = select_scenarios(source)
    loop = next(n for n in model.nodes.values() if n.kind == 'while')
    assert loop.attributes['extent_model']['count'] == 2
    assert source.findings == source_findings
    assert 'extent_model' not in source.nodes[loop.node_id].attributes
    from tilesight_for_tilelang.frontend.pipeline import validate
    saved = dict(loop.attributes['extent_model'])
    loop.attributes['extent_model']['count'] = 3
    assert any(code == 'model_guard_removed_without_selection' for _, code in validate(model))
    loop.attributes['extent_model'].update(saved)
    assert not validate(model)
    for node in source.nodes.values():
        node.ws_scope = 'test-ws'
    ws = select_scenarios(source)
    assert not any(n.attributes.get('extent_model') for n in ws.nodes.values())
    assert any(f['code'] == 'conditional_loop_extent_unresolved' for f in ws.findings)
