"""Pending graph facts belong to a builder epoch, never arbitrary queries."""
import pytest
from conftest import needs_tilelang
from test_frontend_query_scopes import joined
from tilesight_for_tilelang.frontend.contracts import Fact
from tilesight_for_tilelang.frontend.queries.contracts import SourceNode
from tilesight_for_tilelang.frontend.queries.evaluate import memory_value

pytestmark = needs_tilelang


@pytest.mark.parametrize('builder', [False, True])
@pytest.mark.parametrize('layer', ['expression', 'source', 'memory'])
def test_pending_is_reused_only_until_builder_epoch_changes(monkeypatch, builder, layer):
    q, ref, ctx = joined()
    calls = []
    pending = [True]
    if builder:
        q.session.begin_construction()
    def result(*args, **kwargs):
        calls.append(1)
        if layer == 'source':
            return SourceNode('test', 'unknown', reason='loop_backedge_pending' if pending[0] else None)
        return Fact.unresolved('loop_backedge_pending', ctx.context_id) if pending[0] else Fact.known(q.t.IntImm('int32', 7), ctx.context_id)
    if layer == 'expression':
        monkeypatch.setattr(q, '_resolve', result)
        read = lambda: q.resolve(ref, ctx)
    elif layer == 'source':
        monkeypatch.setattr(q.sources, '_node', result)
        read = lambda: q.sources.node('test', ref, ctx)
    else:
        import tilesight_for_tilelang.frontend.queries.evaluate as evaluate
        monkeypatch.setattr(evaluate, '_memory_value', result)
        read = lambda: memory_value(q, 'test', ref, ctx, 'value_dependency')
    assert read().reason == 'loop_backedge_pending'
    assert read().reason == 'loop_backedge_pending'
    assert len(calls) == (1 if builder else 2)
    pending[0] = False
    q.invalidate()  # Inner-loop closure also invalidates enclosing pending facts.
    assert read().reason is None
    assert len(calls) == (2 if builder else 3)
    q.invalidate(sealed=True)
    assert not q.session.construction_owner


@pytest.mark.parametrize('transient', ['query_expression_budget', 'query_definition_budget',
                                     'recursive_definition', 'structural_value_pending', 'publication_cycle'])
@pytest.mark.parametrize('layer', ['expression', 'source', 'memory'])
def test_mixed_pending_and_transient_failure_is_not_saved(monkeypatch, transient, layer):
    q, ref, ctx = joined()
    q.session.begin_construction()
    calls = []
    def mixed(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            # An enclosing expression/merge returns A's pending reason while
            # B failed transiently; the shallower second query can prove zero.
            q.session.note_transient(transient)
            return (SourceNode('test', 'unknown', reason='loop_backedge_pending') if layer == 'source'
                    else Fact.unresolved('loop_backedge_pending', ctx.context_id))
        return SourceNode('test', 'input') if layer == 'source' else Fact.known(q.t.IntImm('int32', 0), ctx.context_id)
    if layer == 'expression':
        monkeypatch.setattr(q, '_resolve', mixed)
        read = lambda: q.resolve(ref, ctx)
    elif layer == 'source':
        monkeypatch.setattr(q.sources, '_node', mixed)
        read = lambda: q.sources.node('test', ref, ctx)
    else:
        import tilesight_for_tilelang.frontend.queries.evaluate as evaluate
        monkeypatch.setattr(evaluate, '_memory_value', mixed)
        memo = {}
        read = lambda: memory_value(q, 'test', ref, ctx, 'value_dependency', memo=memo)
    assert read().reason == 'loop_backedge_pending'
    assert read().reason is None
    assert len(calls) == 2


def test_expression_budget_hidden_by_first_unknown_is_retried():
    from dataclasses import replace
    from test_frontend_s3 import api, analyze, stores
    from tilesight_for_tilelang.frontend.query import Query
    _, t = api()
    k = t.Var('k', 'int32')
    a = t.decl_buffer((1,), 'int32', name='a', scope='local')
    b = t.decl_buffer((1,), 'int32', name='b', scope='local')
    c = t.decl_buffer((1,), 'int32', name='c', scope='local')
    out = t.decl_buffer((3,), 'int32', name='out')
    m = analyze(t.SeqStmt([
        t.BufferStore(a, 0, [0]),
        t.BufferStore(c, -1, [0]),
        t.BufferStore(b, c[0] + 1, [0]),
        t.For(k, 0, 3, t.ForKind.SERIAL, t.SeqStmt([
            t.BufferStore(out, a[0] * b[0], [k]),
            t.BufferStore(a, a[0] + 1, [0]),
        ])),
    ]), (out,))
    op = next(op for op in stores(m) if 'out' in str(m.expressions[
        next(p.expr_ref for p in op.operands if p.role == 'address')].raw))
    ref = next(p.expr_ref for p in op.operands if p.operand_id.endswith('/value'))
    ctx = m.contexts[op.execution_context_ref]
    for definition in m.definitions.values():
        if definition.kind == 'loop_header':
            definition.input_refs = definition.input_refs[:1]
    q = Query(m)
    q.session.begin_construction()
    q.session.budget = replace(q.session.budget, expressions=4)
    # Simulate calling the real expression from a deeper query stack. No
    # resolver result or transient notification is mocked.
    q.active.update(('dummy-depth-0', 'dummy-depth-1'))
    first = q.resolve(ref, ctx)
    assert first.reason == 'loop_backedge_pending', first
    assert not any(token[1].expression_ref == ref for token in q.cache)
    q.active.clear()
    second = q.resolve(ref, ctx)
    assert second.state == 'known' and int(second.value) == 0, second
