"""Scoped model updates retain evidence and replay only valid structure."""
import pytest
from dataclasses import replace
from conftest import needs_tilelang
from test_frontend_s3 import api, analyze, stores
from test_frontend_call_effects import intrin
from tilesight_for_tilelang.frontend.scenarios import ScenarioBuilder
from tilesight_for_tilelang.frontend.scenario_view import identity
from tilesight_for_tilelang.frontend.query import Query
from tilesight_for_tilelang.frontend.pipeline import validate

pytestmark = needs_tilelang


def check_graph(m):
    for c in m.contexts.values():
        assert c.revision == m.model_revision
        assert c.parent_ref is None or c.parent_ref in m.contexts
        assert all(r in m.definitions for r in (*c.memory_env.values(), *c.lexical_env.values()))
        for axis in c.axes:
            for field in ('lower', 'extent', 'source_extent'):
                f = axis.get(field)
                assert not f or not f.context_ref or f.context_ref in m.contexts
    for d in m.definitions.values():
        assert d.context_ref in m.contexts
        assert all(not r or r in m.definitions for r in (*d.input_refs, *(r for _, r in d.alternatives)))
        if d.publication:
            assert d.publication['revision'] == m.model_revision
            assert d.publication['source_context_ref'] in m.contexts
            assert d.publication['source_version'] in m.definitions
    assert all(r in m.contexts for r in m.expression_contexts.values())
    for op in m.operations.values():
        if op.active:
            assert op.execution_context_ref in m.contexts
            assert all(r in m.definitions for p in op.operands for r in p.definition_refs)


def test_selection_replays_prefix_and_updates_following_definition():
    _, t = api()
    state = t.decl_buffer((1,), 'int32', name='state', scope='local')
    out = t.decl_buffer((1,), 'int32', name='out')
    source = analyze(t.SeqStmt([t.BufferStore(state, 7, [0]),
        t.IfThenElse(state[0] > 0, t.BufferStore(state, 9, [0]), t.BufferStore(state, 3, [0])),
        t.BufferStore(out, state[0], [0])]), (out,))
    before = identity((source.contexts, source.definitions))
    b = ScenarioBuilder(source)
    b.rebind()
    branch = next(n for n in b.m.nodes.values() if n.kind == 'branch')
    first = stores(b.m)[0].execution_context_ref
    assert b.choose(branch)
    snapshot = identity(b.m.selection_snapshots)
    b.rebind()
    check_graph(b.m)
    assert stores(b.m)[0].execution_context_ref == first
    assert b.view.stats['replayed_nodes'] > 0
    assert identity(b.m.selection_snapshots) == snapshot
    assert identity((source.contexts, source.definitions)) == before
    op = stores(b.m)[-1]
    ref = next(p.expr_ref for p in op.operands if p.operand_id.endswith('/value'))
    assert int(b.q.resolve(ref, b.m.contexts[op.execution_context_ref]).value) == 9


def test_changed_loop_replaces_headers_and_preserves_selection_snapshot():
    _, t = api()
    k = t.Var('k', 'int32')
    a = t.decl_buffer((1,), 'int32', name='a', scope='local')
    source = analyze(t.SeqStmt([t.BufferStore(a, 0, [0]),
        t.For(k, 0, 4, t.ForKind.SERIAL,
              t.IfThenElse(k < 2, t.BufferStore(a, a[0] + 1, [0]), t.BufferStore(a, 3, [0])))]))
    b = ScenarioBuilder(source)
    b.rebind()
    old = {r for r, d in b.m.definitions.items() if d.kind == 'loop_header'}
    branch = next(n for n in b.m.nodes.values() if n.kind == 'branch')
    assert b.choose(branch)
    evidence = identity(b.m.selection_snapshots)
    b.rebind()
    check_graph(b.m)
    assert old.isdisjoint(b.m.definitions)
    assert identity(b.m.selection_snapshots) == evidence
    assert all(len(d.input_refs) == 2 for d in b.m.definitions.values() if d.kind == 'loop_header')


def test_closed_loop_replay_and_snapshot_own_mutable_state():
    _, t = api()
    k = t.Var('k', 'int32')
    a = t.decl_buffer((1,), 'int32', name='a', scope='local')
    source = analyze(t.SeqStmt([t.BufferStore(a, 0, [0]),
        t.For(k, 0, 4, t.ForKind.SERIAL, t.BufferStore(a, a[0] + 1, [0]))]))
    b = ScenarioBuilder(source)
    b.rebind()
    b.view.snapshot()
    snapshot = identity(b.m.selection_snapshots)
    old = set(b.m.definitions)
    b.rebind()
    check_graph(b.m)
    assert set(b.m.definitions) == old
    assert b.view.stats['replayed_nodes'] > 0
    # A later refresh must not mutate a saved version's headers or axes.
    header = next(d for d in b.m.definitions.values() if d.kind == 'loop_header')
    header.input_refs = ()
    axis = next(a for c in b.m.contexts.values() for a in c.axes if a['kind'] == 'temporal_loop')
    axis['extent'] = replace(axis['extent'], reason='test_current_mutation')
    assert identity(b.m.selection_snapshots) == snapshot


def test_model_choice_does_not_requery_unused_source_predicate(monkeypatch):
    _, t = api()
    x = t.decl_buffer((1,), 'int32', name='x')
    out = t.decl_buffer((1,), 'int32', name='out')
    source = analyze(t.IfThenElse(x[0] > 0, t.BufferStore(out, 1, [0]),
                                  t.BufferStore(out, 2, [0])), (x, out))
    b = ScenarioBuilder(source)
    b.rebind()
    n = next(n for n in b.m.nodes.values() if n.kind == 'branch')
    assert b.choose(n) and n.selection == 'modeled_first'
    original = Query.resolve
    def resolve(q, ref, ctx, *args, **kwargs):
        assert ref != n.expr_refs['predicate'], 'chosen model predicate queried again'
        return original(q, ref, ctx, *args, **kwargs)
    monkeypatch.setattr(Query, 'resolve', resolve)
    b.rebind()
    check_graph(b.m)


def test_ws_later_consumer_change_recomputes_earlier_protection():
    _, t = api()
    x = t.decl_buffer((1,), 'int32', name='x')
    slot = t.decl_buffer((1,), 'int32', name='slot', scope='local')
    switch = t.decl_buffer((1,), 'int32', name='switch', scope='local')
    bar = t.decl_buffer((2,), 'uint64', name='bar', scope='shared.barrier')
    source = analyze(t.SeqStmt([
        t.BufferStore(switch, 0, [0]),
        t.IfThenElse(x[0] > 0, t.BufferStore(slot, 0, [0]), t.BufferStore(slot, 1, [0])),
        t.IfThenElse(switch[0] > 0,
            t.Evaluate(intrin(t, 'handle', 'tl.mbarrier_wait_parity', bar[slot[0]], 0)), None)]), (x,))
    for n in source.nodes.values():
        n.ws_scope = True
    b = ScenarioBuilder(source)
    b.rebind()
    early, late = [n for n in b.m.nodes.values() if n.kind == 'branch']
    assert not b.choose(early) and early.selected_edge is None
    assert b.choose(late) and late.selected_edge == 'else'
    b.rebind()
    check_graph(b.m)
    assert b.choose(early) and early.selected_edge == 'then'
    assert early.selection == 'modeled_first'


@pytest.mark.parametrize('lower', [0, 3])
@pytest.mark.parametrize('overwrite', [False, True])
def test_new_publication_preserves_unchanged_first_round_element(lower, overwrite):
    tvm, t = api()
    tx, k = t.Var('tx', 'int32'), t.Var('q', 'int32')
    a = t.decl_buffer((9,), 'int32', name='st', scope='shared')
    out = t.decl_buffer((8, 32), 'int32', name='out')
    sync = lambda: t.Evaluate(intrin(t, 'int32', 'tirx.tvm_storage_sync', 'shared'))
    iv = t.IterVar(tvm.ir.Range(0, 32), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    source = analyze(t.AttrStmt(iv, 'thread_extent', 32, t.SeqStmt([
        t.IfThenElse(tx == 0, t.BufferStore(a, 0, [1]), None), sync(),
        t.For(k, lower, 3, t.ForKind.SERIAL, t.SeqStmt([
            t.IfThenElse(a[1] == 0, t.IfThenElse(tx == 0,
                t.BufferStore(a, 9, [1 if overwrite else 4]), None), None),
            t.IfThenElse(a[1] == 0, sync(), None),
            t.BufferStore(out, a[1], [k, tx])]))])), (out,))
    b = ScenarioBuilder(source)
    # Explicit model choice; its truth is not exported as a source fact.
    for n in b.m.nodes.values():
        if n.kind == 'branch' and b.m.expressions[n.expr_refs['predicate']].opcode != 'EQ':
            continue
        if n.kind == 'branch' and 'st[1]' in str(b.m.expressions[n.expr_refs['predicate']].raw):
            n.selected_edge, n.selection = 'then', 'representative_round'
    b.rebind()
    check_graph(b.m)
    op = stores(b.m)[-1]
    ref = next(p.expr_ref for p in op.operands if p.operand_id.endswith('/value'))
    ctx = b.m.contexts[op.execution_context_ref]
    q = Query(b.m)
    aid = next(a['axis_id'] for a in ctx.axes if a['kind'] == 'temporal_loop')
    f = q.resolve(ref, q.session.bound_context(ctx, {aid: lower}))
    assert f.state == 'known' and int(f.value) == (9 if overwrite else 0), f
    if not overwrite:
        later = q.resolve(ref, q.session.bound_context(ctx, {aid: lower + 1}))
        assert later.state == 'unresolved', later
