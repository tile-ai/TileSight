"""Scoped evidence and element-local joins, including competing-lane negatives."""
from dataclasses import replace
import pytest

from conftest import needs_tilelang
from test_frontend_s3 import api, analyze, stores
from test_frontend_call_effects import intrin
from tilesight_for_tilelang.frontend.query import Query
from tilesight_for_tilelang.frontend.contracts import Fact

pytestmark = needs_tilelang


def joined(*, index=1, sibling=False, two_arms=False, loop=False):
    tvm, t = api()
    tx, k = t.Var('tx', 'int32'), t.Var('k', 'int32')
    state = t.decl_buffer((4,), 'int32', name='state', scope='shared')
    out = t.decl_buffer((32,), 'int32', name='out')
    read = t.BufferStore(out, state[0], [tx])
    write = t.BufferStore(state, 99, [index])
    other = read if sibling else (t.BufferStore(state, 88, [2]) if two_arms else None)
    branch = t.IfThenElse(tx == 0, write, other)
    body = branch if sibling else t.SeqStmt([branch, read])
    if loop:
        body = t.For(k, 3, 4, t.ForKind.SERIAL, body)
    sync = t.Evaluate(intrin(t, 'int32', 'tirx.tvm_storage_sync', 'shared'))
    iv = t.IterVar(tvm.ir.Range(0, 32), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    m = analyze(t.AttrStmt(iv, 'thread_extent', 32, t.SeqStmt([
        t.IfThenElse(tx == 0, t.BufferStore(state, 7, [0]), None), sync, body])), (out,))
    op = next(o for o in stores(m) if any(
        p.operand_id.endswith('/value') and m.expressions[p.expr_ref].opcode == 'BufferLoad'
        for p in o.operands))
    ref = next(p.expr_ref for p in op.operands if p.operand_id.endswith('/value'))
    ctx = m.contexts[op.execution_context_ref]
    q = Query(m)
    if loop:
        axis = next(a['axis_id'] for a in ctx.axes if a['kind'] == 'temporal_loop')
        ctx = q.session.bound_context(ctx, {axis: 3})
    return q, ref, ctx


@pytest.mark.parametrize('loop', [False, True])
@pytest.mark.parametrize('two_arms', [False, True])
def test_closed_disjoint_merge_preserves_publication(loop, two_arms):
    q, ref, ctx = joined(loop=loop, two_arms=two_arms)
    before = dict(q.m.contexts)
    result = q.resolve(ref, ctx)
    assert result.state == 'known' and int(result.value) == 7, result
    from tilesight_for_tilelang.frontend.queries.projection import project_sources
    did = ctx.memory_env[q.m.expressions[ref].storage_ref]
    projection = project_sources(q, did, ref, ctx)
    assert projection.kind == 'forward'
    assert any(p[1] == 'alternative' for p in projection.path_proofs)
    assert q.m.contexts == before
    from tilesight_for_tilelang.frontend.attribution import AttributionQuery
    assert AttributionQuery(q).get(ref, ctx)['publication_refs']


@pytest.mark.parametrize('sibling', [False, True])
def test_related_write_cannot_reuse_old_publication(sibling):
    q, ref, ctx = joined(index=0, sibling=sibling)
    result = q.resolve(ref, ctx)
    assert result.state == 'unresolved', result


def test_unclosed_sibling_disjoint_refinement_remains_conservative():
    q, ref, ctx = joined(sibling=True)
    assert ctx.interference_scopes
    assert q.resolve(ref, ctx).state == 'unresolved'


def test_selected_outer_arm_does_not_invent_sibling_writers():
    from tilesight_for_tilelang.frontend.scenarios import select_scenarios
    from test_frontend_s3 import value
    tvm, t = api()
    tx, bx = t.Var('tx', 'int32'), t.Var('bx', 'int32')
    a = t.decl_buffer((1,), 'int32', scope='shared')
    out = t.decl_buffer((32,), 'int32')
    sync = t.Evaluate(intrin(t, 'int32', 'tirx.tvm_storage_sync', 'shared'))
    tiv = t.IterVar(tvm.ir.Range(0, 32), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    biv = t.IterVar(tvm.ir.Range(0, 2), bx, t.IterVar.ThreadIndex, 'blockIdx.x')
    chosen = t.SeqStmt([t.IfThenElse(tx == 0, t.BufferStore(a, 7, [0]), None),
                       sync, t.BufferStore(out, a[0], [tx])])
    source = analyze(t.AttrStmt(biv, 'thread_extent', 2, t.AttrStmt(tiv, 'thread_extent', 32,
        t.IfThenElse(bx == 0, chosen, t.BufferStore(a, 9, [0])))), (out,))
    model = select_scenarios(source)
    op = next(o for o in stores(model) if o.active and any(
        p.operand_id.endswith('/value') and model.expressions[p.expr_ref].opcode == 'BufferLoad'
        for p in o.operands))
    result = value(op)
    assert result.state == 'known' and int(result.value) == 7, result
    assert not model.contexts[op.execution_context_ref].interference_scopes


def test_writer_does_not_inherit_reader_lane_or_out_of_scope_axis():
    q, ref, ctx = joined()
    tx = next(a['axis_id'] for a in ctx.axes if a['kind'] == 'physical_thread')
    read = q.session.bound_context(ctx, {tx: 1})
    store = next(d for d in q.m.definitions.values() if d.kind == 'store')
    writer = q.session.writer_context(store.context_ref, read, inherit_facts=True, relation='independent')
    assert tx not in writer.coordinate_bindings
    assert q.session.identity(read) != q.session.identity(writer)


def test_queries_separate_purpose_and_temporary_context_facts():
    q, ref, ctx = joined()
    assert q.session.request(ref, ctx, 'address') != q.session.request(ref, ctx, 'structure')
    _, t = api()
    changed = replace(ctx, condition_facts=ctx.condition_facts + (t.IntImm('bool', 1),))
    assert q.session.request(ref, ctx) != q.session.request(ref, changed)
    from tilesight_for_tilelang.frontend.attribution import AttributionQuery
    attribution = AttributionQuery(q)
    assert attribution.expression(ref, ctx) != attribution.expression(ref, changed)
    for purpose in ('address', 'structure', 'address'):
        value = q.resolve(ref, ctx, purpose)
        assert value.state == 'known' and int(value.value) == 7


def test_structural_projection_never_opens_publication(monkeypatch):
    q, ref, ctx = joined()
    from tilesight_for_tilelang.frontend.publication import publication_query
    pub = publication_query(q)
    def forbidden(*args, **kwargs):
        raise AssertionError('structural query reentered publication')
    monkeypatch.setattr(pub, 'lookup', forbidden)
    with q.session.structural():
        value = q.resolve(ref, ctx, 'address')
    assert value.state == 'unresolved' and value.reason == 'structural_value_pending'
    assert not q.session.structural_depth


def test_budget_failure_does_not_poison_next_query():
    q, ref, ctx = joined(two_arms=True)
    original = q.session.budget
    q.session.budget = replace(original, definitions=1)
    from tilesight_for_tilelang.frontend.queries.projection import project_sources
    did = ctx.memory_env[q.m.expressions[ref].storage_ref]
    assert project_sources(q, did, ref, ctx).reason == 'query_definition_budget'
    q.session.budget = original
    assert q.resolve(ref, ctx).state == 'known'


@pytest.mark.parametrize('certainty', ['assumed', 'modeled'])
def test_publication_preserves_assumed_writer_value(monkeypatch, certainty):
    q, ref, ctx = joined()
    original = q.resolve
    rhs = {d.rhs_ref for d in q.m.definitions.values() if d.kind == 'store' and d.rhs_ref != ref}
    def resolve(expr, context, purpose='value_dependency'):
        f = original(expr, context, purpose)
        if expr in rhs and f.state == 'known':
            return replace(f, certainty=certainty, origins=f.origins + ('test:selection',))
        return f
    monkeypatch.setattr(q, 'resolve', resolve)
    result = q.resolve(ref, ctx)
    assert result.state == 'known' and result.certainty == 'assumed', result
    assert 'test:selection' in result.origins


@pytest.mark.parametrize('certainty', ['assumed', 'modeled'])
def test_equal_memory_join_preserves_nonexact_evidence(monkeypatch, certainty):
    from tilesight_for_tilelang.frontend.queries.contracts import SourceNode, SourceEdge
    from tilesight_for_tilelang.frontend.queries.evaluate import memory_value
    q, ref, ctx = joined()
    monkeypatch.setattr(q.sources, 'node', lambda *args, **kwargs: SourceNode(
        'join', 'guarded_merge', (SourceEdge('alternative', 'a'), SourceEdge('alternative', 'b')),
        visibility='lexical'))
    literal = q.t.IntImm('int32', 7)
    for did in ('a', 'b'):
        q.session.values[(did, q.session.request(ref, ctx))] = Fact(
            'known', literal, certainty if did == 'a' else 'exact', ctx.context_id,
            origins=('test:selection',) if did == 'a' else ())
    result = memory_value(q, 'join', ref, ctx, 'value_dependency')
    assert result.state == 'known' and int(result.value) == 7
    assert result.certainty == 'assumed' and 'test:selection' in result.origins


def test_selected_model_constant_keeps_assumption_and_source_is_unchanged():
    from tilesight_for_tilelang.frontend.scenarios import select_scenarios
    _, t = api()
    inp = t.decl_buffer((1,), 'int32', name='unknown')
    state = t.decl_buffer((1,), 'int32', scope='local')
    out = t.decl_buffer((1,), 'int32')
    source = analyze(t.SeqStmt([
        t.IfThenElse(inp[0] > 0, t.BufferStore(state, 7, [0]), t.BufferStore(state, 9, [0])),
        t.BufferStore(out, state[0], [0])]), (inp, out))
    model = select_scenarios(source)
    from test_frontend_s3 import value
    result = value(stores(model)[-1])
    assert result.state == 'known' and int(result.value) == 7
    assert result.certainty == 'assumed' and result.origins
    assert value(stores(source)[-1]).state == 'unresolved'


def test_pending_diamond_is_linear_within_request_and_retried_next_time(monkeypatch):
    from tilesight_for_tilelang.frontend.queries.contracts import SourceNode, SourceEdge
    from tilesight_for_tilelang.frontend.queries.evaluate import memory_value
    q, ref, ctx = joined()
    calls = []
    def source(did, read, context, **kwargs):
        calls.append(did)
        level = int(did)
        if not level:
            return SourceNode(did, 'unknown', reason='loop_backedge_pending')
        return SourceNode(did, 'guarded_merge',
            (SourceEdge('alternative', str(level-1)), SourceEdge('alternative', str(level-1))),
            visibility='lexical', reason='loop_backedge_pending')
    monkeypatch.setattr(q.sources, 'node', source)
    for repetition in range(2):
        value = memory_value(q, '12', ref, ctx, 'value_dependency')
        assert value.reason == 'loop_backedge_pending'
        assert len(calls) == 13 * (repetition+1)


def test_publication_writer_guard_uses_applicable_query_round_only():
    tvm, t = api()
    tx, k = t.Var('tx', 'int32'), t.Var('k', 'int32')
    a = t.decl_buffer((1,), 'int32', scope='shared')
    out = t.decl_buffer((2, 32), 'int32')
    sync = lambda: t.Evaluate(intrin(t, 'int32', 'tirx.tvm_storage_sync', 'shared'))
    iv = t.IterVar(tvm.ir.Range(0, 32), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    body = t.SeqStmt([t.IfThenElse(tx == 0, t.BufferStore(a, 7, [0]), None), sync(),
        t.For(k, 0, 2, t.ForKind.SERIAL, t.SeqStmt([
            t.IfThenElse(k == 0, t.IfThenElse(tx == 0, t.BufferStore(a, 9, [0]), None), None),
            sync(), t.BufferStore(out, a[0], [k, tx])]))])
    m = analyze(t.AttrStmt(iv, 'thread_extent', 32, body), (out,))
    op = stores(m)[-1]
    ref = next(p.expr_ref for p in op.operands if p.operand_id.endswith('/value'))
    ctx = m.contexts[op.execution_context_ref]
    axis = next(x['axis_id'] for x in ctx.axes if x['kind'] == 'temporal_loop')
    q = Query(m)
    assert q.resolve(ref, ctx).state == 'unresolved'
    value = q.resolve(ref, q.session.bound_context(ctx, {axis: 0}))
    assert value.state == 'known' and int(value.value) == 9, value
    assert not ctx.coordinate_bindings
