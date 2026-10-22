"""Bound shape queries must not specialize canonical access coordinates."""

import pytest

from conftest import needs_tilelang
from tilesight_for_tilelang.semantics.contracts import SourceRef
from tilesight_for_tilelang.semantics.scoped_context import capture_expression

pytestmark = needs_tilelang


def native():
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.context import ExpressionContext
    return tvm, tvm.tirx, ExpressionContext


@pytest.mark.parametrize('dynamic', [False, True])
@pytest.mark.parametrize('recipe', ['fill', 'affine'])
@pytest.mark.parametrize('dtype', ['int32', 'int64'])
def test_shape_binding_preserves_symbolic_index_and_source(dynamic, recipe, dtype):
    tvm, t, Context = native()
    n, bx, j = [t.Var(name, dtype) for name in ('n', 'bx', 'j')]
    extent = n if dynamic else t.IntImm(dtype, 128)
    buf = t.decl_buffer((extent,), dtype, name='input')
    ctx = Context({})
    ctx.vmap[n] = t.IntImm(dtype, 128)
    ctx.bind_range(bx, tvm.ir.Range.from_min_extent(t.IntImm(dtype, 0), t.IntImm(dtype, 32)))
    ctx.bind_range(j, tvm.ir.Range.from_min_extent(t.IntImm(dtype, 0), t.IntImm(dtype, 4)))
    index = bx * 4 + j
    source = t.BufferLoad(buf, [index])
    ctx.contents[buf.data] = ((128,), ('fill', 1024) if recipe == 'fill' else tuple(range(128)))
    result = capture_expression(source, ctx, scope=SourceRef(('test',)), protected_variables=(bx, j))
    assert not result.diagnostics
    assert result.original.same_as(source)
    assert str(result.value.dtype) == dtype
    assert tvm.ir.structural_equal(source.indices[0], index)
    assert buf.shape[0].same_as(extent)
    assert ctx.vmap[n].dtype == dtype
    if recipe == 'fill':
        assert result.integer_value == 1024
    else:
        assert result.integer_value is None
        assert tvm.ir.structural_equal(result.value, index)


@pytest.mark.parametrize('problem', ['missing', 'unavailable', 'protected', 'nonliteral', 'out_of_bounds'])
def test_recipe_length_never_replaces_a_required_bound(problem):
    tvm, t, Context = native()
    n, j = t.Var('n', 'int32'), t.Var('j', 'int32')
    buf = t.decl_buffer((n,), 'int32')
    ctx = Context({n: 128})
    ctx.contents[buf.data] = ((128,), ('fill', 1024))
    ctx.bind_range(j, tvm.ir.Range.from_min_extent(0, 129 if problem == 'out_of_bounds' else 128))
    if problem == 'missing':
        ctx.vmap.pop(n)
    elif problem == 'unavailable':
        ctx.unknown_values[n] = 'stale_binding'
    elif problem == 'protected':
        # Exercise the query itself with the stale literal still present.
        ctx.temporal_vars.add(n)
    elif problem == 'nonliteral':
        ctx.vmap[n] = t.Var('runtime_n', 'int32')
    source = t.BufferLoad(buf, [j])
    assert not ctx._content_load_in_bounds(source)
    result = capture_expression(source, ctx, scope=SourceRef(('test',)), protected_variables=(j,))
    assert result.value is None
    assert any('original load bounds' in reason for reason in result.diagnostics)
    assert buf.shape[0].same_as(n) and source.indices[0].same_as(j)


def test_multidimensional_shape_query_checks_each_dimension():
    tvm, t, Context = native()
    n, i, j = [t.Var(name, 'int32') for name in ('n', 'i', 'j')]
    buf = t.decl_buffer((n, n + 1), 'int32')
    ctx = Context({n: 4})
    ctx.contents[buf.data] = ((4, 5), ('fill', 7))
    ctx.bind_range(i, tvm.ir.Range.from_min_extent(0, 4))
    ctx.bind_range(j, tvm.ir.Range.from_min_extent(0, 5))
    good = capture_expression(t.BufferLoad(buf, [i, j]), ctx, scope=SourceRef(('test',)),
                              protected_variables=(i, j))
    bad = capture_expression(t.BufferLoad(buf, [i, j + 1]), ctx, scope=SourceRef(('test',)),
                             protected_variables=(i, j))
    assert good.integer_value == 7 and bad.value is None


def test_singleton_query_does_not_replace_affine_output_coordinate():
    tvm, t, Context = native()
    n, i = t.Var('n', 'int32'), t.Var('i', 'int32')
    buf = t.decl_buffer((n,), 'int32')
    ctx = Context({n: 4})
    ctx.contents[buf.data] = ((4,), (0, 1, 2, 3))
    ctx.bind_range(i, tvm.ir.Range.from_min_extent(2, 1))
    ctx.vmap[i] = t.IntImm('int32', 2)
    source = t.BufferLoad(buf, [i])
    result = capture_expression(source, ctx, scope=SourceRef(('test',)), protected_variables=(i,))
    assert result.status == 'symbolic' and result.value.same_as(i)
    assert int(ctx.vmap[i]) == 2 and source.indices[0].same_as(i)


class KnownInputShapeDtypeMismatch(Exception):
    """Exact preexisting input-hydration limitation, not a bounds-query failure."""


@pytest.mark.xfail(strict=True, raises=KnownInputShapeDtypeMismatch,
                  reason='input hydration binds an int64 shape Var to int32; entry repairs are separate')
def test_public_input_hydration_accepts_int64_shape_without_rewriting_it():
    tvm, t, _ = native()
    from tilesight_for_tilelang.semantics.context import input_context
    n, i = t.Var('n', 'int64'), t.Var('i', 'int64')
    buf = t.decl_buffer((n,), 'int32', name='input')
    func = t.PrimFunc([buf.data], t.Evaluate(0), buffer_map={buf.data: buf})
    try:
        ctx, records, issues = input_context(func, {'n': 128, 'input': {'fill': 1024}})
    except tvm.error.InternalError as error:
        if 'substituting n:int64 -> 128:int32' not in str(error):
            raise
        raise KnownInputShapeDtypeMismatch(str(error)) from error
    ctx.bind_range(i, tvm.ir.Range.from_min_extent(t.IntImm('int64', 0), t.IntImm('int64', 128)))
    source = t.BufferLoad(buf, [i])
    result = capture_expression(source, ctx, scope=SourceRef(('test',)), protected_variables=(i,))
    assert not issues and ('n', 128) in records
    assert not result.diagnostics and result.integer_value == 1024
    assert buf.shape[0].same_as(n) and str(buf.shape[0].dtype) == 'int64'
    assert source.indices[0].same_as(i) and str(source.indices[0].dtype) == 'int64'
