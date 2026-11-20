"""Prove overwrite formulas without executing loop-carried algorithms."""
import pytest
from conftest import needs_tilelang

pytestmark = needs_tilelang


@pytest.mark.parametrize('limit', [7, 2])
def test_previous_overwrite_requires_guard_covering_all_later_iterations(limit):
    from test_frontend_s3 import api, analyze
    from tilesight_for_tilelang.frontend.query import Query
    tvm, t = api()
    k = t.Var('k', 'int32')
    state = t.decl_buffer((1,), 'int32', name='state', scope='local')
    out = t.decl_buffer((8,), 'int32', name='out')
    body = t.SeqStmt([t.BufferStore(state, 3, [0]),
        t.For(k, 0, 8, t.ForKind.SERIAL, t.SeqStmt([
            t.BufferStore(out, state[0], [k]),
            t.IfThenElse(k < limit, t.BufferStore(state, k+4, [0]), None)]))])
    m = analyze(body, (out,))
    op = next(o for o in m.operations.values() if o.semantics['opcode'] == 'buffer_load')
    ref = m.source_operations[op.instance_id]['expr_ref']
    q = Query(m)
    ctx = m.contexts[op.execution_context_ref]
    result = q.resolve(ref, ctx)
    if limit == 7:
        assert result.state == 'known'
        assert q.analyzer(ctx).can_prove(result.value == k+3)
    else:
        assert result.state == 'unresolved'


@pytest.mark.parametrize('mode', ['exact', 'wide_index', 'conditional', 'outside', 'noninjective'])
def test_elementwise_fill_projects_matching_coordinate_not_last_iteration(mode):
    from test_frontend_s3 import api, analyze
    from tilesight_for_tilelang.frontend.query import Query
    _, t = api()
    r, i = t.Var('r', 'int32'), t.Var('i', 'int32')
    limits = t.decl_buffer((2,), 'int32', name='limits', scope='local')
    out = t.decl_buffer((16,), 'int32', name='out')
    write = t.BufferStore(limits, r*8+5, [0 if mode == 'noninjective' else r])
    if mode == 'conditional':
        write = t.IfThenElse(r == 0, write, None)
    index = i+2 if mode == 'outside' else i % 4 // 2
    if mode == 'wide_index':
        index = t.Cast('int64', index)
    m = analyze(t.SeqStmt([t.For(r, 0, 2, t.ForKind.UNROLLED, write),
        t.For(i, 0, 16, t.ForKind.VECTORIZED, t.BufferStore(out, limits[index], [i]))]), (out,))
    op = next(o for o in m.operations.values() if o.semantics['opcode'] == 'buffer_load')
    ref = m.source_operations[op.instance_id]['expr_ref']
    q = Query(m)
    ctx = m.contexts[op.execution_context_ref]
    result = q.resolve(ref, ctx)
    if mode in ('exact', 'wide_index'):
        assert result.state == 'known'
        assert q.analyzer(ctx).can_prove(result.value == (i % 4 // 2)*8+5)
    else:
        assert result.state == 'unresolved'
