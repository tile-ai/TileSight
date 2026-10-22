"""Consumer-neutral subexpression demands retain original use-site identities."""

import json
import pytest

from conftest import needs_tilelang
from tilesight_for_tilelang.semantics.contracts import ExpressionQuery, StructureQueryLog
from tilesight_for_tilelang.semantics.expression_index import build_query_index
from tilesight_for_tilelang.semantics.expression_query import ExpressionResolver
from tilesight_for_tilelang.semantics.structure import extract_structure
from tilesight_for_tilelang.semantics.structure_queries import query_reference, structure_query_report

pytestmark = needs_tilelang


def native():
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.context import ExpressionContext
    return tvm.tirx, ExpressionContext


def indexed(statement):
    index = build_query_index(extract_structure(statement))
    return index, ExpressionResolver(index), index.uses[-1]


@pytest.mark.parametrize('stage', ['structure', 'workload', 'dependency'])
@pytest.mark.parametrize('path,value', [(('arg:2',), 64), (('arg:2', 'a'), 63)])
def test_selected_argument_does_not_evaluate_opaque_siblings(stage, path, value):
    t, Context = native()
    data = t.decl_buffer((1,), 'float32', name='data')
    n = t.Var('n', 'int32')
    call = t.call_extern('int32', 'opaque', t.BufferLoad(data, [0]), n + 1)
    index, resolver, use = indexed(t.SeqStmt([t.Bind(n, 63), t.Evaluate(call)]))
    request = ExpressionQuery(use.use_id, stage, child_path=path)
    result = resolver.resolve(request, Context({}))
    assert result.status == 'constant' and int(result.value) == value
    expected = [r.reference_id for r in use.references if r.path[:len(path)] == path]
    assert result.reference_ids == tuple(expected)
    assert result.definition_ids and not result.reasons
    whole = resolver.resolve(ExpressionQuery(use.use_id, stage), Context({}))
    assert whole.status != 'constant'
    report = structure_query_report(StructureQueryLog(index, (use.use_id,), (result,)))
    serialized = json.loads(json.dumps(report))['results'][0]
    assert serialized['child_path'] == list(path)
    assert serialized['reference_ids'] == expected


def test_projection_preserves_definition_time_alias_and_shadowed_identity():
    t, Context = native()
    a = t.decl_buffer((1,), 'int32', name='A')
    first, second = t.Var('n', 'int32'), t.Var('n', 'int32')
    statement = t.SeqStmt([t.Bind(first, t.BufferLoad(a, [0])),
                           t.BufferStore(a, 99, [0]), t.Bind(second, 7),
                           t.Evaluate(t.call_extern('int32', 'opaque', first, second))])
    _, resolver, use = indexed(statement)
    context = Context({})
    context.contents[a.data] = ((1,), ('fill', 4))
    context.content_views[a.data] = a
    results = [resolver.resolve(ExpressionQuery(use.use_id, 'workload',
                child_path=(f'arg:{i}',)), context) for i in (1, 2)]
    assert [int(r.value) for r in results] == [4, 7]
    assert all(r.status == 'constant' for r in results)
    assert results[0].definition_ids != results[1].definition_ids


def test_projection_keeps_protected_coordinates_and_query_forms_isolated():
    t, Context = native()
    k = t.Var('k', 'int32')
    _, resolver, use = indexed(t.Evaluate(t.call_extern('int32', 'opaque', k + 1, 9)))
    ctx = Context({k: 3})
    request = ExpressionQuery(use.use_id, 'workload', (0,), child_path=('arg:1',))
    symbolic = resolver.resolve(request, ctx, protected_coordinates=(k,))
    assert symbolic.status == 'symbolic'
    assert resolver.resolve(request, ctx).status == 'constant'
    constant = ExpressionQuery(use.use_id, 'workload', (0,), 'constant', ('arg:1',))
    assert 'requested_constant_unavailable' in resolver.resolve(
        constant, ctx, protected_coordinates=(k,)).reasons
    other = resolver.resolve(request, Context({k: 8}))
    assert int(other.value) == 9
    requests = [request, constant, ExpressionQuery(use.use_id, 'workload', (1,), child_path=('arg:1',)),
                ExpressionQuery(use.use_id, 'workload', (0,), child_path=('arg:2',))]
    assert len({query_reference(r) for r in requests}) == len(requests)


@pytest.mark.parametrize('path', [('arg:99',), ('arg:1', 'missing'), ('missing',)])
def test_invalid_projection_is_local_diagnostic_not_whole_expression(path):
    t, Context = native()
    _, resolver, use = indexed(t.Evaluate(t.call_extern('int32', 'opaque', 42)))
    request = ExpressionQuery(use.use_id, 'workload', child_path=path)
    result = resolver.resolve(request, Context({}))
    assert result.status == 'unresolved' and result.value is None
    assert result.reasons == ('query_child_path_invalid',)
    assert result.reference_ids == result.definition_ids == ()


def test_empty_path_preserves_existing_query_identity_and_behavior():
    t, Context = native()
    _, resolver, use = indexed(t.Evaluate(t.IntImm('int32', 42)))
    request = ExpressionQuery(use.use_id)
    assert int(resolver.resolve(request, Context({})).value) == 42
    assert query_reference(request) == use.use_id + '@root/symbolic'
