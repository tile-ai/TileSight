"""Finite count assumptions retain position-sensitive unresolved source facts."""
import pytest

from conftest import needs_tilelang
from test_pipeline_analysis import native
from test_pipeline_serial_selection import run
from tilesight_for_tilelang.semantics.contracts import ExpressionQuery, QueryResult
from tilesight_for_tilelang.semantics.expression_bounds import explicit_upper_bound

pytestmark = needs_tilelang


def bound(expr, status='unresolved'):
    return explicit_upper_bound(QueryResult(ExpressionQuery('extent-use'), expr, status,
        reference_ids=('reference',), definition_ids=('definition',)), 'extent-query')


def test_cap_and_negative_lower_bound_propagate_without_overflow():
    _, t = native(); x = t.Var('runtime_count', 'int32')
    result = bound((t.Min(x, 4096) + 1023) // 1024)
    assert result.upper == 4
    assert result.lower == (-(2**31) + 1023) // 1024
    assert result.reference_ids == ('reference',) and result.definition_ids == ('definition',)
    assert result.query_ref == 'extent-query'
    assert 'addition_no_overflow' in result.rules


@pytest.mark.parametrize('kind', ['unknown', 'max', 'overflow', 'negative_divisor', 'symbolic'])
def test_no_cap_without_explicit_finite_safe_upper_bound(kind):
    _, t = native(); x = t.Var('runtime_count', 'int32')
    expr = {'unknown': x, 'max': t.Max(x, 4096),
        'overflow': t.Min(x, 2**31-1) + 1023,
        'negative_divisor': t.FloorDiv(t.Min(x, 4096), -1),
        'symbolic': t.Min(x, 4096)}[kind]
    assert bound(expr, 'symbolic' if kind == 'symbolic' else 'unresolved') is None


def test_lossless_cast_and_positive_scale_keep_explicit_cap():
    _, t = native(); x = t.Var('runtime_count', 'int32')
    expr = t.Cast('int64', t.Min(x, 32)) * 3
    assert bound(expr).upper == 96
    assert bound(t.Cast('int16', t.Min(x, 32))) is None


def test_position_resolved_count_is_adopted_only_in_p2():
    _, t = native(); k = t.Var('k', 'int32')
    count = t.decl_buffer((1,), 'int32', scope='shared', name='count')
    local = t.decl_buffer((1,), 'int32', scope='local.var', name='local_count')
    output = t.decl_buffer((1,), 'float32', scope='local', name='output')
    alias = t.Var('bound_alias', 'int32')
    stmt = t.SeqStmt([
        t.BufferStore(local, t.Min(count[0], 4096), [0]),
        t.Bind(alias, local[0]),
        t.For(k, 0, (alias + 1023) // 1024,
            t.ForKind.SERIAL, t.BufferStore(output, output[0]+1, [0])),
        t.BufferStore(local, count[0], [0]),
    ])
    p1, p2, report = run(stmt)
    plan, = p2.plans
    extent = plan.node.original.loop.extent
    assert extent.status in ('runtime', 'unresolved') and extent.value is None
    assert extent.upper_bound.upper == 4
    assert extent.upper_bound.definition_ids and extent.upper_bound.reference_ids
    assert extent.upper_bound.query_ref == extent.query_ref
    assert plan.cross_round.trip_count == 4
    assert plan.cross_round.iteration_treatment.disposition == 'assumed'
    assert not any('pipeline_iteration_domain_unresolved' in str(d) for d in plan.cross_round.diagnostics)
    row = report['scopes'][0]
    assert row['cross_round']['iteration_bound']['upper'] == 4
    assert any(treatment['rule_id'] == 'finite_iteration_upper_bound' for treatment in row['treatments'])


def test_overwrite_before_use_removes_old_cap():
    _, t = native(); k = t.Var('k', 'int32')
    count = t.decl_buffer((1,), 'int32', scope='shared')
    local = t.decl_buffer((1,), 'int32', scope='local.var')
    output = t.decl_buffer((1,), 'float32', scope='local')
    stmt = t.SeqStmt([t.BufferStore(local, t.Min(count[0], 4096), [0]),
        t.BufferStore(local, count[0], [0]),
        t.For(k, 0, (local[0]+1023)//1024, t.ForKind.SERIAL,
            t.BufferStore(output, output[0]+1, [0]))])
    _, p2, _ = run(stmt)
    plan, = p2.plans
    assert plan.node.original.loop.extent.upper_bound is None
    assert plan.cross_round.trip_count is None
    assert plan.cross_round.iteration_treatment is None


def test_same_spelling_symbols_do_not_share_bound_definitions():
    _, t = native(); first, second = t.Var('n', 'int32'), t.Var('n', 'int32')
    k = t.Var('k', 'int32'); count = t.decl_buffer((1,), 'int32', scope='shared')
    output = t.decl_buffer((1,), 'float32', scope='local')
    stmt = t.SeqStmt([t.Bind(first, t.Min(count[0], 4096)), t.Bind(second, count[0]),
        t.For(k, 0, (first+1023)//1024, t.ForKind.SERIAL,
            t.BufferStore(output, output[0]+1, [0]))])
    _, p2, _ = run(stmt)
    assert p2.plans[0].cross_round.trip_count == 4


def test_branch_join_does_not_import_cap_from_one_arm():
    _, t = native(); k = t.Var('k', 'int32')
    count = t.decl_buffer((2,), 'int32', scope='shared')
    local = t.decl_buffer((1,), 'int32', scope='local.var')
    output = t.decl_buffer((1,), 'float32', scope='local')
    # P2 sees a conservative branch choice, but may not re-use one arm's
    # finite bound as a property of the original ambiguous definition.
    stmt = t.SeqStmt([t.IfThenElse(count[1] > 0,
        t.BufferStore(local, t.Min(count[0], 4096), [0]),
        t.BufferStore(local, count[0], [0])),
        t.For(k, 0, (local[0]+1023)//1024, t.ForKind.SERIAL,
            t.BufferStore(output, output[0]+1, [0]))])
    from tilesight_for_tilelang.semantics.structure_pass import analyze_structure
    from test_structure_queries import nodes
    structure = analyze_structure(stmt)
    loops = [n for n in nodes(structure.normalized_root) if n.loop is not None]
    assert len(loops) == 1 and loops[0].loop.extent.upper_bound is None
