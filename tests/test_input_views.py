"""Declaration-coordinate recipes and position-aware storage invalidation."""

import pytest
from conftest import needs_tilelang
from test_expression_queries import native, last_query
from tilesight_for_tilelang.semantics.views import dense_strides, same_coordinate_view

pytestmark = needs_tilelang


@pytest.mark.parametrize('shape,expected', [((2, 3), (3, 1)), ((1, 1, 1, 256), (256, 256, 256, 1)),
                                          ((8192, 1), (1, 1)), ((), ())])
def test_dense_stride_construction(shape, expected):
    assert dense_strides(shape) == expected


@pytest.mark.parametrize('stage', ['structure', 'workload', 'dependency'])
@pytest.mark.parametrize('layout', ['implicit', 'explicit', 'strided', 'offset'])
@pytest.mark.parametrize('value_alias', [False, True])
def test_same_declaration_recipe_uses_logical_coordinates(stage, layout, value_alias):
    _, t, Context = native()
    source = t.decl_buffer((2, 2), 'int32', name='A',
        strides=None if layout == 'implicit' else (4, 1) if layout == 'strided' else (2, 1),
        elem_offset=3 if layout == 'offset' else 0)
    ctx = Context({})
    ctx.contents[source.data] = ((2, 2), (10, 20, 30, 40))
    ctx.content_views[source.data] = source
    read = t.BufferLoad(source, [1, 0])
    v = t.Var('v', 'int32')
    branch = t.IfThenElse((v if value_alias else read) == 30, t.Evaluate(1), t.Evaluate(0))
    statement = t.SeqStmt([t.Bind(v, read), branch]) if value_alias else branch
    _, result = last_query(statement, ctx, stage=stage)
    assert result.status == 'constant' and int(result.value) == 1
    assert ctx.content_views[source.data].same_as(source)


@pytest.mark.parametrize('layout', ['implicit_to_dense', 'dense_to_implicit', 'dense', 'strided', 'offset'])
def test_equivalent_distinct_views_read_the_same_recipe(layout):
    _, t, Context = native()
    strides = (4, 1) if layout == 'strided' else (2, 1)
    offset = 3 if layout == 'offset' else 0
    source = t.decl_buffer((2, 2), 'int32', name='A', elem_offset=offset,
                          strides=None if layout == 'implicit_to_dense' else strides)
    target = t.decl_buffer((2, 2), 'int32', data=source.data, name='view', elem_offset=offset,
                          strides=None if layout == 'dense_to_implicit' else strides)
    assert not source.same_as(target) and same_coordinate_view(source, target)
    ctx = Context({})
    ctx.contents[source.data] = ((2, 2), (10, 20, 30, 40))
    ctx.content_views[source.data] = source
    _, result = last_query(t.IfThenElse(t.BufferLoad(target, [1, 1]) == 40,
                                      t.Evaluate(1), t.Evaluate(0)), ctx)
    assert result.status == 'constant' and int(result.value) == 1


@pytest.mark.parametrize('difference', ['dtype', 'shape', 'offset', 'stride', 'storage', 'scope', 'axis_separators'])
def test_different_coordinates_are_not_silently_reinterpreted(difference):
    _, t, _ = native()
    source = t.decl_buffer((2, 2), 'int32', name='A', strides=(2, 1))
    target = t.decl_buffer((4,) if difference == 'shape' else (2, 2),
        'uint32' if difference == 'dtype' else 'int32', name='A',
        data=None if difference in ('storage', 'scope') else source.data,
        scope='shared' if difference == 'scope' else '',
        strides=None if difference == 'shape' else (4, 1) if difference == 'stride' else (2, 1),
        elem_offset=1 if difference == 'offset' else 0,
        axis_separators=(1,) if difference == 'axis_separators' else ())
    assert not same_coordinate_view(source, target)
    assert not same_coordinate_view(None, source)


def test_symbolic_metadata_compares_identity_without_solving_or_string_matching():
    _, t, _ = native()
    n, m, s, other_s = [t.Var(name, 'int32') for name in ('n', 'n', 's', 's')]
    source = t.decl_buffer((n, 2), 'int32', name='A', strides=(s, 1))
    same = t.decl_buffer((n, 2), 'int32', data=source.data, strides=(s, 1))
    other = t.decl_buffer((n, 2), 'int32', data=source.data, strides=(other_s, 1))
    other_shape = t.decl_buffer((m, 2), 'int32', data=source.data, strides=(s, 1))
    assert same_coordinate_view(source, same)
    assert not same_coordinate_view(source, other)
    assert not same_coordinate_view(source, other_shape)


def test_separated_axes_do_not_use_whole_shape_dense_normalization():
    _, t, _ = native()
    source = t.decl_buffer((2, 2), 'int32', name='A', axis_separators=(1,))
    explicit = t.decl_buffer((2, 2), 'int32', data=source.data,
                            strides=(2, 1), axis_separators=(1,))
    implicit = t.decl_buffer((2, 2), 'int32', data=source.data, axis_separators=(1,))
    explicit_copy = t.decl_buffer((2, 2), 'int32', data=source.data,
                                 strides=(2, 1), axis_separators=(1,))
    assert same_coordinate_view(source, source)
    assert same_coordinate_view(source, implicit)
    assert same_coordinate_view(explicit, explicit_copy)
    assert not same_coordinate_view(source, explicit)
    assert not same_coordinate_view(explicit, source)


@pytest.mark.parametrize('effect', ['store', 'pointer_call'])
@pytest.mark.parametrize('stage', ['structure', 'workload', 'dependency'])
def test_view_write_keeps_captured_value_but_invalidates_fresh_load(effect, stage):
    _, t, Context = native()
    source = t.decl_buffer((2,), 'int32', name='A', strides=(1,))
    other_view = t.decl_buffer((1,), 'int32', data=source.data, name='tail', strides=(1,), elem_offset=1)
    read = t.BufferLoad(source, [0])
    value, pointer, alias = t.Var('value', 'int32'), t.Var('pointer', 'handle'), t.Var('alias', 'handle')
    prefix = [t.Bind(value, read)]
    if effect == 'store':
        prefix.append(t.BufferStore(other_view, 30, [0]))
    else:
        prefix += [t.Bind(pointer, source.data), t.Bind(alias, pointer),
                   t.Evaluate(t.call_extern('int32', 'mutate', alias))]
    ctx = Context({})
    ctx.contents[source.data] = ((2,), (10, 20))
    ctx.content_views[source.data] = source
    branch = lambda expression: t.IfThenElse(expression == 10, t.Evaluate(1), t.Evaluate(0))
    _, captured = last_query(t.SeqStmt(prefix + [branch(value)]), ctx, stage=stage)
    _, fresh = last_query(t.SeqStmt(prefix + [branch(read)]), ctx, stage=stage)
    assert captured.status == 'constant' and int(captured.value) == 1
    assert fresh.status == 'unresolved' and 'memory_version_unresolved' in fresh.reasons
    assert fresh.definition_ids
