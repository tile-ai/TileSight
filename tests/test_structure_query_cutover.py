"""Public structural controls use the shared, position-aware query contract."""

import json
import pytest
from conftest import needs_tilelang
from tilesight_for_tilelang.semantics.structure_pass import analyze_structure, structure_report, walk_structure

pytestmark = needs_tilelang


def native():
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.context import ExpressionContext
    return tvm, tvm.tirx, ExpressionContext


@pytest.mark.parametrize('supplied', [False, True])
@pytest.mark.parametrize('alias', [False, True])
def test_public_direct_alias_input_condition_has_identical_rules(supplied, alias):
    _, t, Context = native()
    data = t.decl_buffer((1,), 'int32', name='flags')
    value = t.Var('flag', 'int32')
    read = t.BufferLoad(data, [0])
    branch = t.IfThenElse((value if alias else read) == 0, t.Evaluate(1), t.Evaluate(2))
    statement = t.SeqStmt([t.Bind(value, read), branch]) if alias else branch
    context = Context({})
    if supplied:
        context.contents[data.data] = ((1,), (0,))
        context.content_views[data.data] = data
    result = analyze_structure(statement, context)
    node = next(n for n in walk_structure(result.normalized_root) if n.branch)
    assert node.branch.condition.status == ('constant' if supplied else 'runtime')
    assert node.branch.classification == ('uniform' if supplied else 'runtime')
    assert dict(node.children)['else'].context.empty == supplied
    assert len(result.queries.results) == 1
    assert result.queries.results[0].request.occurrence == node.occurrence
    assert not result.issues


def test_plain_values_are_inventory_only_not_queried_or_eagerly_evaluated(monkeypatch):
    _, t, _ = native()
    from tilesight_for_tilelang.semantics.expression_query import ExpressionResolver
    from tilesight_for_tilelang.semantics.dependencies import scalars
    def forbidden(*args, **kwargs):
        raise AssertionError('eager scalar interpretation')
    monkeypatch.setattr(ExpressionResolver, 'resolve', forbidden)
    monkeypatch.setattr(scalars, 'store_exit', forbidden)
    monkeypatch.setattr(scalars, 'merge', forbidden)
    v = t.Var('random', 'float32')
    acc = t.decl_buffer((1,), 'float32', scope='local.var', name='accum')
    data = t.decl_buffer((32,), 'float32', name='logsum')
    statement = t.SeqStmt([t.Bind(v, t.call_extern('float32', 'random')),
        t.BufferStore(acc, t.BufferLoad(acc, [0]) + v, [0]),
        t.BufferStore(data, t.BufferLoad(acc, [0]), [0])])
    result = analyze_structure(statement)
    assert not result.queries.root_uses and not result.queries.results
    assert len(result.queries.index.definitions) >= 3
    assert result.coverage_status == 'complete'
    assert result.normalized_root.children[0][1].binding.status == 'retained'


def test_same_names_and_same_source_nodes_keep_distinct_use_positions():
    _, t, _ = native()
    a, b = t.Var('same', 'int32'), t.Var('same', 'int32')
    saved = t.Var('saved', 'int32')
    write = t.Bind(a, 2)
    statement = t.SeqStmt([write, t.Bind(saved, a), t.Bind(a, 9), t.Bind(b, 3),
        t.IfThenElse(saved == 2, t.Evaluate(1), t.Evaluate(0)), write,
        t.IfThenElse(a < b, t.Evaluate(1), t.Evaluate(0))])
    result = analyze_structure(statement)
    assert all(n.branch.condition.integer_value == 1 for n in walk_structure(result.normalized_root) if n.branch)
    report = structure_report(result)['expression_queries']
    assert len({s['symbol_id'] for s in report['symbols'] if s['name'] == 'same'}) == 2
    assert report == structure_report(analyze_structure(statement))['expression_queries']


def test_query_references_are_closed_and_repeated_domains_have_distinct_ids():
    tvm, t, _ = native()
    tx, k = t.Var('tx', 'int32'), t.Var('k', 'int32')
    axis = t.IterVar(tvm.ir.Range(0, 32), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    # The then arm becomes two disjoint occurrences of the same source loop.
    statement = t.AttrStmt(axis, 'thread_extent', 32,
        t.IfThenElse(t.Or(tx < 4, tx >= 28), t.For(k, 0, 2, t.ForKind.SERIAL,
            t.IfThenElse(k < 1, t.Evaluate(k), t.Evaluate(0))), t.Evaluate(tx)))
    result = analyze_structure(statement)
    report = json.loads(json.dumps(structure_report(result)))
    queries = report['expression_queries']
    uses = {u['use_id'] for u in queries['uses']}
    definitions = {d['definition_id'] for d in queries['definitions']}
    references = {r['reference_id'] for u in queries['uses'] for r in u['references']}
    results = {r['query_ref']: r for r in queries['results']}
    assert len(results) == len(queries['results'])
    assert set(queries['root_uses']) <= uses
    for q in results.values():
        assert q['use_id'] in uses
        assert set(q['reference_ids']) <= references
        assert set(q['definition_ids']) <= definitions
    repeated = [q for q in results.values() if q['use_id'].endswith(':extent')]
    assert len(repeated) > len({q['use_id'] for q in repeated})
    for node in walk_structure(result.normalized_root):
        expressions = list(node.context.predicates)
        if node.loop:
            expressions += [node.loop.minimum, node.loop.extent]
        if node.branch:
            expressions.append(node.branch.condition)
        for expression in expressions:
            if expression.query_ref is not None:
                assert expression.query_ref in results
    assert not result.missing_sources


def test_inactive_roots_are_declared_but_not_executed():
    _, t, _ = native()
    k = t.Var('k', 'int32')
    statement = t.For(k, 0, 0, t.ForKind.SERIAL,
        t.IfThenElse(t.call_extern('int32', 'opaque') > 0, t.Evaluate(1), t.Evaluate(0)))
    result = analyze_structure(statement)
    assert len(result.queries.root_uses) == 3
    assert len(result.queries.results) == 2
    assert not result.issues


def test_runtime_alias_status_is_visible_in_report_not_used_for_pruning():
    tvm, t, _ = native()
    value = t.Var('shuffled', 'int32')
    shuffled = t.Call('int32', tvm.ir.Op.get('tl.shfl_xor_sync'),
        [t.IntImm('uint32', 0xffffffff), t.IntImm('int32', 1), t.IntImm('int32', 1), t.IntImm('int32', 31)])
    result = analyze_structure(t.SeqStmt([t.Bind(value, shuffled),
        t.IfThenElse(value > 0, t.Evaluate(1), t.Evaluate(0))]))
    branch = result.normalized_root.children[-1][1]
    assert branch.branch.classification == 'runtime'
    assert all(not child.context.empty for _, child in branch.children)
    query = structure_report(result)['expression_queries']['results'][0]
    assert query['status'] == 'runtime' and query['reasons']
