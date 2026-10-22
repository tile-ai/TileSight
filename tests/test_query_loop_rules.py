"""Existing bounded loop rules, requested through the shared use resolver."""

import pytest
from conftest import needs_tilelang
from tilesight_for_tilelang.semantics.contracts import ExpressionQuery
from tilesight_for_tilelang.semantics.expression_index import build_query_index
from tilesight_for_tilelang.semantics.expression_query import ExpressionResolver
from tilesight_for_tilelang.semantics.structure import extract_structure

pytestmark = needs_tilelang


def native():
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.context import ExpressionContext
    return tvm, tvm.tirx, ExpressionContext


def resolve(statement, context=None, *, operand='condition', which=-1):
    _, _, Context = native()
    index = build_query_index(extract_structure(statement))
    use = [u for u in index.uses if u.operand == operand][which]
    return ExpressionResolver(index).resolve(ExpressionQuery(use.use_id), context or Context({}))


@pytest.mark.parametrize('delta', [-2, 0, 3])
@pytest.mark.parametrize('count', [0, 1, 4, 10**6])
def test_constant_step_exit_preserves_previous_capability(delta, count):
    _, t, _ = native()
    s = t.decl_buffer((1,), 'int32', scope='local.var', name='counter')
    k = t.Var('k', 'int32')
    read = t.BufferLoad(s, [0])
    result = resolve(t.SeqStmt([t.BufferStore(s, 10, [0]),
        t.For(k, 2, count, t.ForKind.SERIAL, t.BufferStore(s, read + delta, [0])),
        t.IfThenElse(read == 10 + count * delta, t.Evaluate(1), t.Evaluate(0))]))
    assert result.status == 'constant' and int(result.value) == 1
    if count > 1:
        assert result.loop_summaries[0].kind == 'constant_step_exit'


def test_constant_step_generic_iteration_is_symbolic_not_final():
    tvm, t, Context = native()
    s = t.decl_buffer((1,), 'int32', scope='local.var', name='counter')
    k = t.Var('k', 'int32')
    read = t.BufferLoad(s, [0])
    context = Context({})
    context.bind_range(k, tvm.ir.Range.from_min_extent(2, 4))
    context.temporal_vars.add(k)
    statement = t.SeqStmt([t.BufferStore(s, 10, [0]),
        t.For(k, 2, 4, t.ForKind.SERIAL, t.SeqStmt([
            t.IfThenElse(read > 11, t.Evaluate(1), t.Evaluate(0)),
            t.BufferStore(s, read + 3, [0])]))])
    result = resolve(statement, context)
    assert result.status == 'symbolic' and 'k' in str(result.value)
    assert result.loop_summaries[0].kind == 'constant_step_body'
    assert result.loop_summaries[0].final == 22


@pytest.mark.parametrize('operator', ['min', 'max'])
@pytest.mark.parametrize('reverse', [False, True])
def test_constant_extrema_exit_does_not_supply_generic_state(operator, reverse):
    _, t, _ = native()
    s = t.decl_buffer((1,), 'int32', scope='local.var', name='limit')
    k = t.Var('k', 'int32')
    read, rhs = t.BufferLoad(s, [0]), t.IntImm('int32', 64)
    values = (rhs, read) if reverse else (read, rhs)
    update = t.BufferStore(s, (t.Min if operator == 'min' else t.Max)(*values), [0])
    choice = lambda: t.IfThenElse(read > 60, t.Evaluate(1), t.Evaluate(0))
    # A branch before the update remains outside the old direct-body rule.
    # Generic-body query is made on Evaluate's use without inserting a branch.
    statement = t.SeqStmt([t.BufferStore(s, 1000 if operator == 'min' else -1000, [0]),
        t.For(k, 0, 10**9, t.ForKind.SERIAL, t.SeqStmt([t.Evaluate(read), update])), choice()])
    exit_result = resolve(statement)
    assert exit_result.status == 'constant' and int(exit_result.value) == 1
    assert exit_result.loop_summaries[0].kind == 'constant_' + operator + '_exit'
    index = build_query_index(extract_structure(statement))
    use = next(u for u in index.uses if isinstance(u.expression, t.BufferLoad))
    body_result = ExpressionResolver(index).resolve(ExpressionQuery(use.use_id), native()[2]({}))
    assert body_result.status == 'unresolved' and not body_result.loop_summaries


def test_supplied_filled_input_and_alias_rhs_use_same_query_engine():
    tvm, t, Context = native()
    n, bx, j, k = [t.Var(name, 'int32') for name in ('n', 'bx', 'j', 'k')]
    a = t.decl_buffer((n,), 'int32', name='A')
    s = t.decl_buffer((1,), 'int32', scope='local.var', name='limit')
    rhs_alias = t.Var('cap', 'int32')
    context = Context({n: 128})
    context.contents[a.data] = ((128,), ('fill', 1024))
    context.content_views[a.data] = a
    context.bind_range(bx, tvm.ir.Range.from_min_extent(0, 32))
    context.temporal_vars.add(bx)
    rhs = t.Min(t.BufferLoad(a, [bx * 4 + j]), rhs_alias)
    statement = t.SeqStmt([t.Bind(rhs_alias, 1024), t.BufferStore(s, -2147483648, [0]),
        t.For(j, 0, 4, t.ForKind.SERIAL, t.BufferStore(s, t.Max(t.BufferLoad(s, [0]), rhs), [0])),
        t.For(k, 0, t.BufferLoad(s, [0]) // 64, t.ForKind.SERIAL, t.Evaluate(k))])
    result = resolve(statement, context, operand='extent')
    assert result.status == 'constant' and int(result.value) == 16
    assert result.loop_summaries[0].final == 1024


@pytest.mark.parametrize('mode', ['conditional', 'nested', 'multiple', 'opaque', 'parallel', 'view', 'overflow'])
def test_bounded_rule_does_not_expand_to_unsupported_state(mode):
    _, t, _ = native()
    s = t.decl_buffer((1,), 'int32', scope='local.var', name='s')
    k, j, p = t.Var('k', 'int32'), t.Var('j', 'int32'), t.Var('p', 'bool')
    read = t.BufferLoad(s, [0])
    update = t.BufferStore(s, read + 3, [0])
    body = update
    if mode == 'conditional':
        body = t.IfThenElse(p, update, None)
    elif mode == 'nested':
        body = t.For(j, 0, 2, t.ForKind.SERIAL, update)
    elif mode == 'multiple':
        body = t.SeqStmt([update, update])
    elif mode == 'opaque':
        body = t.SeqStmt([update, t.Evaluate(t.call_extern('int32', 'mutate', t.address_of(read)))])
    elif mode == 'view':
        other = t.decl_buffer((1,), 'uint32', scope='local.var', data=s.data)
        body = t.SeqStmt([t.Evaluate(t.BufferLoad(other, [0])), update])
    initial = 2147483646 if mode == 'overflow' else 0
    statement = t.SeqStmt([t.BufferStore(s, initial, [0]),
        t.For(k, 0, 4, t.ForKind.PARALLEL if mode == 'parallel' else t.ForKind.SERIAL, body),
        t.IfThenElse(read > 0, t.Evaluate(1), t.Evaluate(0))])
    result = resolve(statement)
    assert result.status == 'unresolved' and not result.loop_summaries


@pytest.mark.parametrize('alias_depth', [0, 1, 2])
def test_effect_before_update_cannot_be_erased_by_direct_tail_store(alias_depth):
    _, t, _ = native()
    s = t.decl_buffer((1,), 'int32', scope='local.var', name='s')
    k = t.Var('k', 'int32')
    read = t.BufferLoad(s, [0])
    pointer = t.address_of(read)
    prefix = [t.BufferStore(s, 0, [0])]
    for i in range(alias_depth):
        alias = t.Var('p' + str(i), 'handle')
        prefix.append(t.Bind(alias, pointer))
        pointer = alias
    body = t.SeqStmt([t.Evaluate(t.call_extern('int32', 'mutate', pointer)),
                      t.BufferStore(s, read + 1, [0])])
    statement = t.SeqStmt([*prefix, t.For(k, 0, 4, t.ForKind.SERIAL, body),
        t.IfThenElse(read == 4, t.Evaluate(1), t.Evaluate(0))])
    result = resolve(statement)
    assert result.status == 'unresolved' and not result.loop_summaries


@pytest.mark.parametrize('axis_dtype,start', [('int32', 2), ('int64', 2**40)])
@pytest.mark.parametrize('narrowed', [False, True])
def test_local_rule_range_preserves_dtype_and_original_context(axis_dtype, start, narrowed):
    tvm, t, Context = native()
    from tilesight_for_tilelang.semantics.scoped_context import snapshot_expressions
    s = t.decl_buffer((1,), 'int64', scope='local.var', name='counter')
    k = t.Var('k', axis_dtype)
    read = t.BufferLoad(s, [0])
    statement = t.SeqStmt([t.BufferStore(s, t.IntImm('int64', 2**40), [0]),
        t.For(k, t.IntImm(axis_dtype, start), t.IntImm(axis_dtype, 4), t.ForKind.SERIAL,
            t.BufferStore(s, t.Add(read, t.IntImm('int64', 3)), [0])),
        t.IfThenElse(read == t.IntImm('int64', 2**40 + 12), t.Evaluate(1), t.Evaluate(0))])
    context = Context({})
    context.bind_range(k, tvm.ir.Range.from_min_extent(t.IntImm(axis_dtype, start),
        t.IntImm('int64', 1 if narrowed else 4)))
    context.temporal_vars.add(k)
    before = snapshot_expressions(context)
    first, second = resolve(statement, context), resolve(statement, context)
    assert first.status == second.status == 'constant'
    assert int(first.value) == int(second.value) == 1
    assert first.loop_summaries == second.loop_summaries
    after = snapshot_expressions(context)
    assert before.tables == after.tables and before.sets == after.sets
    assert int(context.ranges[k].extent) == (1 if narrowed else 4)
