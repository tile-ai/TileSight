"""Structural query entry contract, independent of the old visitor wiring."""

import json
import pytest

from conftest import needs_tilelang
from tilesight_for_tilelang.semantics.structure import extract_structure
from tilesight_for_tilelang.semantics.structure_queries import StructureQuerySession, structure_query_report
from tilesight_for_tilelang.semantics.scoped_context import classify_branch_expression, snapshot_expressions

pytestmark = needs_tilelang


def native():
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.context import ExpressionContext
    return tvm, tvm.tirx, ExpressionContext


def nodes(tree):
    yield tree
    for _, child in tree.children:
        yield from nodes(child)


def test_no_query_for_unreferenced_accum_or_logsum(monkeypatch):
    _, t, _ = native()
    from tilesight_for_tilelang.semantics.expression_query import ExpressionResolver
    def forbidden(*args, **kwargs):
        raise AssertionError('ordinary result became a structural query')
    monkeypatch.setattr(ExpressionResolver, 'resolve', forbidden)
    acc = t.Var('accum', 'float32')
    data = t.decl_buffer((1,), 'float32', name='logsum')
    tree = extract_structure(t.SeqStmt([
        t.Bind(acc, t.call_extern('float32', 'compute')),
        t.BufferStore(data, acc, [0])]))
    log = StructureQuerySession(tree).finish()
    assert not log.root_uses and not log.results
    assert log.index.definitions and log.index.uses


@pytest.mark.parametrize('alias', [False, True])
@pytest.mark.parametrize('kind', ['supplied', 'runtime', 'unresolved'])
def test_control_status_survives_direct_alias_and_issuer_projection(alias, kind):
    _, t, Context = native()
    from tilesight_for_tilelang.semantics.contracts import BranchFact, ContextNode, ContextSnapshot
    from tilesight_for_tilelang.semantics.issuers import bind_issuers
    a = t.decl_buffer((1,), 'int32', name='A')
    x = t.Var('x', 'int32')
    value = (t.call_extern('int32', 'unknown') if kind == 'unresolved' else t.BufferLoad(a, [0]))
    choice = t.IfThenElse((x if alias else value) > 0, t.Evaluate(1), t.Evaluate(0))
    tree = extract_structure(t.SeqStmt([t.Bind(x, value), choice]) if alias else choice)
    branch = next(n for n in nodes(tree) if n.kind == 'branch')
    context = Context({})
    if kind == 'supplied':
        context.contents[a.data] = ((1,), ('fill', 2))
        context.content_views[a.data] = a
    session = StructureQuerySession(tree)
    condition = session.capture(branch.source, 'condition', context, occurrence=(2,))
    expected = 'constant' if kind == 'supplied' else kind
    assert condition.status == expected
    classification = classify_branch_expression(condition, ())
    assert classification == ('uniform' if kind == 'supplied' else kind)
    assert (condition.value is None) == (kind != 'supplied')
    snapshot = ContextSnapshot(branch.source, snapshot_expressions(context))
    child_snapshot = ContextSnapshot(branch.source, snapshot.expressions, predicates=(condition,))
    children = tuple((role, ContextNode('evaluate', source.source, (i,), child_snapshot))
                     for i, (role, source) in enumerate(branch.children))
    root = ContextNode('branch', branch.source, (), snapshot, children,
                       branch=BranchFact(condition, classification))
    issuers = bind_issuers(root)
    if kind != 'supplied':
        assert all(b.status == 'conditional' for b in issuers.bindings[1:])
    else:
        assert all(b.status == 'bound' for b in issuers.bindings)
    report = structure_query_report(session.finish())
    assert report['results'][0]['query_ref'] == condition.query_ref
    assert report['results'][0]['status'] == expected
    json.dumps(report)


def test_occurrence_queries_do_not_share_context_answers():
    _, t, Context = native()
    n = t.Var('n', 'int32')
    tree = extract_structure(t.IfThenElse(n > 2, t.Evaluate(1), t.Evaluate(0)))
    session = StructureQuerySession(tree)
    low = session.capture(tree.source, 'condition', Context({n: 1}), occurrence=(0,))
    high = session.capture(tree.source, 'condition', Context({n: 4}), occurrence=(1,))
    assert low.integer_value == 0 and high.integer_value == 1
    assert low.query_ref != high.query_ref
    assert len(session.finish().results) == 2


@pytest.mark.parametrize('effect_operand', ['minimum', 'extent'])
def test_header_effect_boundary_prevents_stale_zero_trip(effect_operand):
    _, t, Context = native()
    s = t.decl_buffer((1,), 'int32', scope='local.var', name='s')
    k = t.Var('k', 'int32')
    effect = t.call_extern('int32', 'control', t.address_of(t.BufferLoad(s, [0])))
    read = t.BufferLoad(s, [0])
    minimum, extent = (effect, read) if effect_operand == 'minimum' else (read, effect)
    choice = lambda: t.IfThenElse(read == 0, t.Evaluate(1), t.Evaluate(0))
    tree = extract_structure(t.SeqStmt([t.BufferStore(s, 0, [0]),
        t.For(k, minimum, extent, t.ForKind.SERIAL, choice()), choice()]))
    loop = next(n for n in nodes(tree) if n.kind == 'loop')
    session = StructureQuerySession(tree)
    for field in ('minimum', 'extent'):
        result = session.capture(loop.source, field, Context({}))
        assert result.status == 'unresolved' and result.integer_value is None
    for i, branch in enumerate(n for n in nodes(tree) if n.kind == 'branch'):
        result = session.capture(branch.source, 'condition', Context({}), occurrence=(i,))
        assert result.status == 'unresolved' and result.value is None


def test_physical_binding_has_recorded_header_uses():
    tvm, t, Context = native()
    tx = t.Var('tx', 'int32')
    axis = t.IterVar(tvm.ir.Range(0, 256), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    tree = extract_structure(t.AttrStmt(axis, 'thread_extent', 256, t.Evaluate(tx)))
    session = StructureQuerySession(tree)
    expected = {'minimum': 0, 'extent': 256, 'binding_minimum': 0, 'binding_extent': 256}
    for field, number in expected.items():
        assert session.capture(tree.source, field, Context({})).integer_value == number
    log = session.finish()
    assert len(log.root_uses) == len(log.results) == 4


def test_declared_inactive_roots_need_not_execute():
    _, t, Context = native()
    x = t.Var('x', 'int32')
    inner = t.IfThenElse(x > 0, t.Evaluate(1), t.Evaluate(0))
    tree = extract_structure(t.IfThenElse(t.const(False, 'bool'), inner, t.Evaluate(0)))
    session = StructureQuerySession(tree)
    assert session.capture(tree.source, 'condition', Context({})).integer_value == 0
    assert len(session.finish().root_uses) == 2 and len(session.finish().results) == 1


def test_report_does_not_query_again(monkeypatch):
    _, t, Context = native()
    from tilesight_for_tilelang.semantics.expression_query import ExpressionResolver
    tree = extract_structure(t.IfThenElse(t.const(True, 'bool'), t.Evaluate(1), None))
    session = StructureQuerySession(tree)
    session.capture(tree.source, 'condition', Context({}))
    def forbidden(*args, **kwargs):
        raise AssertionError('report invoked query')
    monkeypatch.setattr(ExpressionResolver, 'resolve', forbidden)
    report = structure_query_report(session.finish())
    uses = {u['use_id'] for u in report['uses']}
    definitions = {d['definition_id'] for d in report['definitions']}
    refs = {r['reference_id'] for u in report['uses'] for r in u['references']}
    assert set(report['root_uses']) <= uses
    for result in report['results']:
        assert result['use_id'] in uses
        assert set(result['definition_ids']) <= definitions
        assert set(result['reference_ids']) <= refs


def test_query_report_contains_exact_builtin_values_only():
    _, t, Context = native()
    x = t.Var('x', 'int32')
    tree = extract_structure(t.SeqStmt([t.Bind(x, t.call_extern('int32', 'unknown')),
        t.IfThenElse(x > 0, t.Evaluate(1), None)]))
    session = StructureQuerySession(tree)
    branch = next(n for n in nodes(tree) if n.kind == 'branch')
    session.capture(branch.source, 'condition', Context({}))
    report = structure_query_report(session.finish())
    def exact(value):
        if type(value) is dict:
            assert all(type(key) is str for key in value)
            for child in value.values():
                exact(child)
        elif type(value) is list:
            for child in value:
                exact(child)
        else:
            assert type(value) in (str, bool, int, float, type(None))
    exact(report)
