"""Constant min/max exits do not supply the state of a generic iteration."""

import pytest

from conftest import needs_tilelang
from tilesight_for_tilelang.semantics.contracts import ExpressionQuery
from tilesight_for_tilelang.semantics.expression_index import build_query_index
from tilesight_for_tilelang.semantics.expression_query import ExpressionResolver
from tilesight_for_tilelang.semantics.structure import extract_structure
from tilesight_for_tilelang.semantics.structure_pass import analyze_structure, structure_report, walk_structure

pytestmark = needs_tilelang


def native():
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.context import ExpressionContext
    return tvm, tvm.tirx, ExpressionContext


def query_value(statement, context=None, which=-1):
    """Explicit value demand replaces assertions about eager scalar tables."""
    _, _, Context = native()
    index = build_query_index(extract_structure(statement))
    reads = [u for u in index.uses if u.operand == 'value'
             and u.source in {n.source for n in walk_structure(extract_structure(statement)) if n.kind == 'evaluate'}]
    return ExpressionResolver(index).resolve(ExpressionQuery(reads[which].use_id), context or Context({}))


@pytest.mark.parametrize('op', ['min', 'max'])
@pytest.mark.parametrize('reverse', [False, True])
@pytest.mark.parametrize('count', [0, 1, 4, 10**9, None])
def test_extrema_exit_and_generic_state_are_separate(op, reverse, count):
    _, t, _ = native()
    s = t.decl_buffer((1,), 'int32', scope='local.var', name='limit')
    k, n = t.Var('k', 'int32'), t.Var('n', 'int32')
    initial = 1000 if op == 'min' else -1000
    read = t.BufferLoad(s, [0])
    rhs = t.IntImm('int32', 64)
    operands = (rhs, read) if reverse else (read, rhs)
    update = t.BufferStore(s, (t.Min if op == 'min' else t.Max)(*operands), [0])
    body = t.SeqStmt([t.Evaluate(read), update])
    statement = t.SeqStmt([t.BufferStore(s, initial, [0]),
        t.For(k, 0, n if count is None else count, t.ForKind.SERIAL, body), t.Evaluate(read)])
    end = query_value(statement)
    if count is None:
        assert end.status == 'unresolved' and not end.loop_summaries
    else:
        assert end.status == 'constant' and int(end.value) == (initial if count == 0 else 64)
        assert bool(end.loop_summaries) == (count > 1)
    if count is None or count > 1:
        before = query_value(statement, which=0)
        assert before.status == 'unresolved' and before.reasons


def test_filled_input_symbolic_index_produces_exit_bound_without_unrolling():
    tvm, t, Context = native()
    from tilesight_for_tilelang.report import render_structure_markdown
    n, bx, j, k = [t.Var(name, 'int32') for name in ('n', 'bx', 'j', 'k')]
    buf = t.decl_buffer((n,), 'int32', name='input')
    s = t.decl_buffer((1,), 'int32', scope='local.var', name='limit')
    ctx = Context({n: 128})
    ctx.contents[buf.data] = ((128,), ('fill', 1024))
    ctx.content_views[buf.data] = buf
    ctx.bind_range(bx, tvm.ir.Range.from_min_extent(0, 32))
    ctx.temporal_vars.add(bx)
    rhs = t.Min(t.BufferLoad(buf, [bx * 4 + j]), t.IntImm('int32', 1024))
    statement = t.SeqStmt([t.BufferStore(s, -2147483648, [0]),
        t.For(j, 0, 4, t.ForKind.SERIAL, t.BufferStore(s, t.Max(t.BufferLoad(s, [0]), rhs), [0])),
        t.For(k, 0, t.BufferLoad(s, [0]) // 64, t.ForKind.SERIAL, t.Evaluate(k))])
    result = analyze_structure(statement, ctx)
    loops = [node for node in walk_structure(result.normalized_root) if node.loop]
    assert loops[1].loop.numeric_extent == 16
    summaries = [s for q in result.queries.results for s in q.loop_summaries]
    assert summaries[0].operand == 1024
    assert not loops[0].diagnostics  # No generic-state value was requested here.
    report = structure_report(result)
    public = [s for q in report['expression_queries']['results'] for s in q['loop_summaries']]
    assert public[0]['kind'] == 'constant_max_exit' and public[0]['final'] == 1024
    assert 'constant_max_exit' in render_structure_markdown({'structure': report})
    assert not ctx.loads and buf.shape[0].same_as(n)


@pytest.mark.parametrize('mode', ['varying', 'runtime', 'source_write', 'source_alias_write',
    'target_alias', 'conditional', 'multiple', 'nested', 'opaque_call', 'annotation_call',
    'pointer_alias', 'pointer_escape', 'opaque_scope', 'parallel', 'uninitialized'])
def test_extrema_shortcut_does_not_hide_unproved_effects(mode):
    tvm, t, Context = native()
    k, j, p = t.Var('k', 'int32'), t.Var('j', 'int32'), t.Var('p', 'bool')
    s = t.decl_buffer((1,), 'int32', scope='local.var', name='s')
    data = t.decl_buffer((4,), 'int32', name='input')
    ctx = Context({})
    ctx.contents[data.data] = ((4,), ('fill', 64))
    ctx.content_views[data.data] = data
    read = t.BufferLoad(s, [0])
    rhs = k if mode == 'varying' else t.BufferLoad(data, [k])
    if mode == 'runtime':
        ctx.contents.clear()
    if mode == 'target_alias':
        alias = t.decl_buffer((1,), 'int32', data=s.data, elem_offset=1, scope='local.var')
        rhs = t.BufferLoad(alias, [0])
    update = t.BufferStore(s, t.Max(read, rhs), [0])
    body = update
    prefix = [] if mode == 'uninitialized' else [t.BufferStore(s, 0, [0])]
    if mode in ('source_write', 'source_alias_write'):
        dest = (data if mode == 'source_write' else
                t.decl_buffer((4,), 'int32', data=data.data, name='source_alias'))
        body = t.SeqStmt([t.BufferStore(dest, 9, [0]), update])
    if mode == 'conditional':
        body = t.IfThenElse(p, update, None)
    if mode == 'multiple':
        body = t.SeqStmt([update, t.BufferStore(s, 3, [0])])
    if mode == 'nested':
        body = t.For(j, 0, 2, t.ForKind.SERIAL, update)
    if mode == 'opaque_call':
        body = t.SeqStmt([t.Evaluate(t.call_extern('int32', 'opaque', data.data)), update])
    if mode == 'annotation_call':
        call = t.Call('int32', tvm.ir.Op.get('tirx.bitwise_and'),
                      [t.IntImm('int32', 1), t.IntImm('int32', 1)],
                      annotations={'hidden': t.call_extern('int32', 'opaque', data.data)})
        body = t.SeqStmt([t.Evaluate(call), update])
    if mode in ('pointer_alias', 'pointer_escape'):
        pointer = t.Var('pointer', 'handle')
        prefix = [t.Bind(pointer, s.data), t.BufferStore(s, 0, [0])]
        if mode == 'pointer_escape':
            body = t.SeqStmt([update, t.Evaluate(t.call_extern('int32', 'opaque', pointer))])
    if mode == 'opaque_scope':
        body = t.AttrStmt(t.IntImm('int32', 0), 'unknown', 1, update)
    statement = t.SeqStmt(prefix + [t.For(k, 0, 4,
        t.ForKind.PARALLEL if mode == 'parallel' else t.ForKind.SERIAL, body), t.Evaluate(read)])
    result = query_value(statement, ctx)
    if mode == 'multiple':
        assert result.status == 'constant' and int(result.value) == 3
        assert [s.kind for s in result.loop_summaries] == ['constant_overwrite_exit']
    elif mode == 'pointer_alias':
        assert result.status == 'constant' and int(result.value) == 64
        assert [s.kind for s in result.loop_summaries] == ['constant_max_exit']
    else:
        assert not result.loop_summaries


def test_frozen_preloop_value_alias_is_not_a_fresh_read():
    _, t, Context = native()
    s = t.decl_buffer((1,), 'int32', scope='local.var')
    v, k = t.Var('frozen', 'int32'), t.Var('k', 'int32')
    ctx = Context({})
    ctx.bind_value(v, t.IntImm('int32', 32), evaluation_scope='before')
    statement = t.SeqStmt([t.BufferStore(s, 0, [0]),
        t.For(k, 0, 4, t.ForKind.SERIAL, t.BufferStore(s, t.Max(t.BufferLoad(s, [0]), v), [0])),
        t.Evaluate(t.BufferLoad(s, [0]))])
    assert query_value(statement, ctx).loop_summaries[0].final == 32


def test_int64_summary_preserves_type_and_definition_identity():
    from dataclasses import replace
    _, t, _ = native()
    s = t.decl_buffer((1,), 'int64', scope='local.var')
    k = t.Var('k', 'int64')
    value = t.IntImm('int64', 2**40)
    statement = t.SeqStmt([t.BufferStore(s, t.IntImm('int64', -2**50), [0]),
        t.For(k, t.IntImm('int64', 0), t.IntImm('int64', 4), t.ForKind.SERIAL,
            t.BufferStore(s, t.Max(t.BufferLoad(s, [0]), value), [0])), t.Evaluate(t.BufferLoad(s, [0]))])
    end = query_value(statement)
    proof = end.loop_summaries[0]
    assert int(end.value) == 2**40 and str(end.value.dtype) == 'int64'
    assert proof == replace(proof) and proof.definition_id


def test_original_rhs_overflow_is_not_cancelled_to_constant():
    _, t, _ = native()
    s = t.decl_buffer((1,), 'int32', scope='local.var')
    k = t.Var('k', 'int32')
    unsafe = t.Add(k, t.IntImm('int32', 2**31 - 1))
    rhs = t.Add(t.Sub(unsafe, unsafe), t.IntImm('int32', 64))
    statement = t.SeqStmt([t.BufferStore(s, 0, [0]),
        t.For(k, 0, 4, t.ForKind.SERIAL,
            t.BufferStore(s, t.Max(t.BufferLoad(s, [0]), rhs), [0])), t.Evaluate(t.BufferLoad(s, [0]))])
    assert not query_value(statement).loop_summaries
