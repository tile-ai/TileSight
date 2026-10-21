"""B1 captures expressions; it does not enable a second source visitor."""

import json
from dataclasses import FrozenInstanceError

import pytest

from conftest import needs_tilelang
from tilesight_for_tilelang.semantics.contracts import ScopedExpr, SourceRef
from tilesight_for_tilelang.semantics.scoped_context import (
    capture_expression, capture_loop_domain, loop_domain_report, scoped_expression_report,
)
from tilesight_for_tilelang.semantics.structure import extract_structure


def native():
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.context import ExpressionContext
    return tvm, tvm.tirx, ExpressionContext


def assert_detached_json(value):
    assert type(value) in (dict, list, str, int, float, bool, type(None))
    if type(value) is dict:
        assert all(type(key) is str for key in value)
        for child in value.values():
            assert_detached_json(child)
    elif type(value) is list:
        for child in value:
            assert_detached_json(child)


def test_projection_is_pure_and_records_are_frozen():
    captured = ScopedExpr(4, 4, SourceRef(('root',)), status='constant')
    assert json.loads(json.dumps(scoped_expression_report(captured)))['integer_value'] == 4
    with pytest.raises(FrozenInstanceError):
        captured.value = 5


def test_captures_do_not_claim_semantic_equality_from_metadata():
    scope = SourceRef(('root',))
    a = ScopedExpr(4, 4, scope, status='constant')
    b = ScopedExpr(5, 5, scope, status='constant')
    c = ScopedExpr(4, 4, scope, status='constant')
    assert a != b and a != c and a == a


@needs_tilelang
@pytest.mark.parametrize('extent', [0, 1, 7])
def test_numeric_header_is_derived_without_entering_body(extent):
    _, t, Context = native()
    k = t.Var('k', 'int64')
    tree = extract_structure(t.For(k, t.IntImm('int64', 3), t.IntImm('int64', extent),
                                   t.ForKind.SERIAL, t.Evaluate(k)))
    context = Context({})
    domain = capture_loop_domain(tree, context)
    assert domain.numeric_minimum == 3 and domain.numeric_extent == extent
    assert str(domain.extent.value.dtype) == 'int64'
    assert domain.variable.same_as(k)
    assert not context.ranges and not context.temporal_vars
    report = loop_domain_report(domain)
    assert_detached_json(report)
    assert json.loads(json.dumps(report)) == report


@needs_tilelang
def test_singleton_axis_and_lexical_alias_stay_symbolic():
    tvm, t, Context = native()
    i, k, n = (t.Var(name, 'int32') for name in ('i', 'k', 'n'))
    context = Context({})
    context.bind_range(i, tvm.ir.Range.from_min_extent(2, 1))
    context.temporal_vars.add(i)
    context.bind_value(n, i + 1)
    definition = context.definitions[n]
    # Explicit numeric-query bindings must not specialize the protected axis.
    context.vmap[i] = t.IntImm('int32', 2)
    tree = extract_structure(t.For(k, 0, n, t.ForKind.SERIAL, t.Evaluate(k)))
    domain = capture_loop_domain(tree, context, protected_variables=(i,))
    assert tvm.ir.structural_equal(domain.extent.value, i + 1)
    assert domain.numeric_extent is None
    assert definition in domain.extent.definition_refs
    assert_detached_json(loop_domain_report(domain))
    direct = capture_expression(i, context, scope=tree.source, protected_variables=(i,))
    assert direct.value.same_as(i) and direct.status == 'symbolic'
    assert direct.definition_refs == ()
    assert int(context.vmap[i]) == 2 and context.definitions[n] is definition


@needs_tilelang
def test_same_name_variables_are_not_interchangeable():
    _, t, Context = native()
    outer, inner = t.Var('i', 'int32'), t.Var('i', 'int32')
    context = Context({outer: 5})
    captured = capture_expression(inner, context, scope=SourceRef(('body',)),
                                  protected_variables=(inner,))
    assert captured.value.same_as(inner) and captured.integer_value is None
    assert int(context.vmap[outer]) == 5
    domains = [capture_loop_domain(extract_structure(
        t.For(v, 0, 4, t.ForKind.SERIAL, t.Evaluate(v))), Context({}))
        for v in (outer, inner)]
    assert domains[0] != domains[1]


@needs_tilelang
def test_loop_header_freezes_scalar_value_and_definition_before_body_write():
    _, t, Context = native()
    n = t.decl_buffer((1,), 'int32', scope='local.var', name='n')
    k = t.Var('k', 'int32')
    context = Context({})
    context.assign_scalar(n, t.IntImm('int32', 4), evaluation_scope='before')
    definition = context.definitions[n.data]
    tree = extract_structure(t.For(k, t.BufferLoad(n, [0]), t.BufferLoad(n, [0]) + 1,
                                   t.ForKind.SERIAL, t.BufferStore(n, 9, [0])))
    captured = capture_loop_domain(tree, context)
    context.assign_scalar(n, t.IntImm('int32', 9), evaluation_scope='after')
    assert captured.numeric_minimum == 4 and captured.numeric_extent == 5
    assert captured.minimum.definition_refs == (definition,)
    assert captured.extent.definition_refs == (definition,)


@needs_tilelang
def test_unknown_scalar_retains_reason_but_runtime_input_can_remain_symbolic():
    _, t, Context = native()
    scalar = t.decl_buffer((1,), 'int32', scope='local.var', name='n')
    data = t.decl_buffer((4,), 'int32', name='lengths')
    scope = SourceRef(('loop',))
    unknown = capture_expression(t.BufferLoad(scalar, [0]), Context({}), scope=scope)
    assert unknown.status == 'unresolved' and unknown.value is None and unknown.diagnostics
    dynamic = capture_expression(t.BufferLoad(data, [0]), Context({}), scope=scope)
    assert dynamic.status == 'symbolic' and dynamic.integer_value is None
    context = Context({})
    context.contents[data.data] = ((4,), (2, 3, 4, 5))
    known = capture_expression(t.BufferLoad(data, [0]), context, scope=scope)
    assert known.integer_value == 2


@needs_tilelang
def test_effectful_call_is_not_folded_or_turned_into_a_value():
    _, t, Context = native()
    expr = t.call_extern('int32', 'unknown_operation')
    captured = capture_expression(expr, Context({}), scope=SourceRef(('root',)))
    assert captured.original.same_as(expr)
    assert captured.value is None and captured.status == 'unresolved'
    assert any('definition_call_not_value_only' in reason for reason in captured.diagnostics)


@needs_tilelang
def test_unsafe_intermediate_is_retained_not_cancelled_to_constant():
    tvm, t, Context = native()
    k = t.Var('k', 'int32')
    # Algebraic simplification must not erase a potentially zero divisor.
    expr = t.Mul(t.IntImm('int32', 0), t.FloorDiv(t.IntImm('int32', 1), k))
    captured = capture_expression(expr, Context({}), scope=SourceRef(('root',)),
                                  protected_variables=(k,))
    assert captured.status == 'symbolic' and captured.integer_value is None
    assert tvm.ir.structural_equal(captured.value, expr)
