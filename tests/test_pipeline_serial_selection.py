"""P2 selects innermost temporal Serial loops without changing P1 ownership."""
import json
from dataclasses import replace

import pytest

from conftest import needs_tilelang
from test_pipeline_analysis import native, pipeline
from tilesight_for_tilelang.semantics.structure_pass import analyze_structure
from tilesight_for_tilelang.semantics.branch_selection import select_branches
from tilesight_for_tilelang.semantics.scheduling_plan import (
    normalize_execution_structure, execution_structure_report,
    analyze_pipeline_scopes, pipeline_analysis_report)

pytestmark = needs_tilelang


def run(stmt, *, infer=True):
    p1 = normalize_execution_structure(select_branches(analyze_structure(stmt)))
    before = json.dumps(execution_structure_report(p1), sort_keys=True)
    p2 = analyze_pipeline_scopes(p1, infer=infer)
    assert json.dumps(execution_structure_report(p1), sort_keys=True) == before
    body = [i for binding in p2.scope_bindings for i in binding.body_instance_ids]
    outside = [i.instance_id for i in p2.outside_instances]
    assert len(body) == len(set(body))
    assert not set(body) & set(outside)
    assert set(body) | set(outside) == {i.instance_id for i in p1.instances}
    assert all(set(binding.header_instance_ids) <= set(outside) for binding in p2.scope_bindings)
    return p1, p2, pipeline_analysis_report(p2)


def test_serial_accumulation_uses_real_axis_and_cross_round_relations():
    _, t = native(); k = t.Var('k', 'int32'); a = t.decl_buffer((1,), 'float32', scope='local')
    p1, p2, report = run(t.For(k, 0, 4, t.ForKind.SERIAL, t.BufferStore(a, a[0] + 1, [0])))
    plan, = p2.plans
    assert plan.origin == 'innermost_serial' and plan.node.kind == 'serial_loop'
    assert plan.node.stages is None
    assert plan.node.original.loop.variable.same_as(k)
    assert all(i.pipeline_id is None for i in p1.instances)
    assert plan.cross_round.trip_count == 4
    assert any(e.distance == 1 for e in plan.cross_round.relations)
    assert report['summary']['scope_origins'] == {'innermost_serial': 1}
    assert report['scope_bindings'][0]['origin'] == 'innermost_serial'


def test_nested_serial_only_selects_inner_and_preserves_outer_parameter():
    _, t = native(); j, k = t.Var('j', 'int32'), t.Var('k', 'int32')
    a = t.decl_buffer((1,), 'int32', scope='local')
    _, p2, _ = run(t.For(j, 0, 3, t.ForKind.SERIAL,
        t.For(k, 2, 4, t.ForKind.SERIAL, t.BufferStore(a, a[0] + j + k, [0]))))
    plan, = p2.plans
    assert plan.node.original.loop.variable.same_as(k)
    assert any(axis.variable.same_as(j) for axis in plan.node.original.context.axes)
    assert plan.cross_round.minimum == 2 and plan.cross_round.trip_count == 4


def test_explicit_pipeline_owns_inner_serial_without_second_selection():
    _, t = native(); j, k = t.Var('j', 'int32'), t.Var('k', 'int32')
    a = t.decl_buffer((1,), 'int32', scope='local')
    _, p2, _ = run(pipeline(t, k, t.For(j, 0, 3, t.ForKind.SERIAL,
        t.BufferStore(a, a[0] + j, [0]))))
    assert [p.origin for p in p2.plans] == ['explicit_pipelined']
    assert any(e.instance.bindings for e in p2.plans[0].endpoints)


def test_outer_serial_with_pipeline_child_is_not_a_leaf_candidate():
    _, t = native(); j, k, m = (t.Var(s, 'int32') for s in ('j', 'k', 'm'))
    a = t.decl_buffer((1,), 'float32', scope='local'); write = t.BufferStore(a, a[0] + 1, [0])
    _, p2, _ = run(t.SeqStmt([
        t.For(j, 0, 3, t.ForKind.SERIAL, pipeline(t, k, write)),
        t.For(m, 0, 5, t.ForKind.SERIAL, write)]))
    assert [p.origin for p in p2.plans] == ['explicit_pipelined', 'innermost_serial']
    assert all(not p.node.original.loop.variable.same_as(j) for p in p2.plans)


@pytest.mark.parametrize('kind', ['PARALLEL', 'VECTORIZED'])
def test_element_domain_is_not_selected_as_temporal_pipeline(kind):
    _, t = native(); k = t.Var('k', 'int32')
    a, b = t.decl_buffer((8,), 'float32'), t.decl_buffer((8,), 'float32')
    _, p2, _ = run(t.For(k, 0, 8, getattr(t.ForKind, kind), t.BufferStore(a, b[k] + 1, [k])))
    assert not p2.plans


def test_source_serial_preserves_structure_temporal_classification():
    # Current structure capture marks SERIAL temporal even for pointwise stores.
    # P2 consumes that fact; it does not run the legacy element classifier.
    _, t = native(); k = t.Var('k', 'int32')
    a, b = t.decl_buffer((8,), 'float32'), t.decl_buffer((8,), 'float32')
    _, p2, _ = run(t.For(k, 0, 8, t.ForKind.SERIAL, t.BufferStore(a, b[k] + 1, [k])))
    assert [p.origin for p in p2.plans] == ['innermost_serial']


def test_unrolled_temporal_loop_is_not_promoted_as_source_serial():
    _, t = native(); k = t.Var('k', 'int32'); a = t.decl_buffer((1,), 'float32')
    _, p2, _ = run(t.For(k, 0, 4, t.ForKind.UNROLLED, t.BufferStore(a, a[0] + 1, [0])))
    assert not p2.plans


@pytest.mark.parametrize('explicit', [False, True])
def test_header_expression_keeps_outer_execution_owner(explicit):
    _, t = native(); k, n = t.Var('k', 'int32'), t.Var('n', 'int32')
    a = t.decl_buffer((1,), 'float32'); body = t.BufferStore(a, a[0] + 1, [0])
    stmt = pipeline(t, k, body, extent=n + 1) if explicit else t.For(k, 0, n + 1, t.ForKind.SERIAL, body)
    p1, p2, _ = run(stmt)
    plan, = p2.plans
    # Current structure inventory excludes For bounds from tile operations.
    assert not plan.header_instances
    assert plan.cross_round.trip_count is None
    # Exercise the P2 ownership contract independently of that inventory limit:
    # an explicitly registered once-only header must remain outside the body.
    sample = p1.instances[0]
    header = replace(sample, instance_id='header-fixture', owner=p1.root.node_id)
    p1 = replace(p1, root=replace(p1.root, operations=(header.instance_id,)),
                 instances=p1.instances + (header,))
    p2 = analyze_pipeline_scopes(p1, infer=False)
    plan, = p2.plans
    assert plan.header_instances == (header,)
    headers = {i.instance_id for i in plan.header_instances}
    assert headers.isdisjoint(e.endpoint_id for e in plan.endpoints)
    assert headers <= {i.instance_id for i in p2.outside_instances}


def test_deferred_child_blocks_parent_but_not_serial_sibling():
    from tilesight_for_tilelang.semantics.structure import WS_SCOPE_ATTRIBUTE
    _, t = native(); j, k, m = (t.Var(s, 'int32') for s in ('j', 'k', 'm'))
    a = t.decl_buffer((1,), 'float32'); write = t.BufferStore(a, a[0] + 1, [0])
    deferred = t.AttrStmt(t.IntImm('int32', 0), WS_SCOPE_ATTRIBUTE, 1,
                         t.For(k, 0, 4, t.ForKind.SERIAL, write))
    _, p2, _ = run(t.For(j, 0, 3, t.ForKind.SERIAL,
        t.SeqStmt([deferred, t.For(m, 0, 5, t.ForKind.SERIAL, write)])))
    plan, = p2.plans
    assert plan.node.original.loop.variable.same_as(m)
    assert any(i.disposition == 'deferred' for i in p2.outside_instances)


def test_deferred_ws_is_not_searched_for_serial_fallback():
    from tilesight_for_tilelang.semantics.structure import WS_SCOPE_ATTRIBUTE
    _, t = native(); k = t.Var('k', 'int32'); a = t.decl_buffer((1,), 'float32')
    stmt = t.AttrStmt(t.IntImm('int32', 0), WS_SCOPE_ATTRIBUTE, 1,
        t.For(k, 0, 4, t.ForKind.SERIAL, t.BufferStore(a, a[0] + 1, [0])))
    _, p2, _ = run(stmt)
    assert not p2.plans
    assert all(i.disposition == 'deferred' for i in p2.outside_instances)


def test_deferred_explicit_pipeline_does_not_reveal_serial_descendants():
    _, t = native(); j, k = t.Var('j', 'int32'), t.Var('k', 'int32')
    a = t.decl_buffer((1,), 'float32')
    stmt = t.For(k, 0, 8, t.ForKind.SERIAL,
        t.For(j, 0, 4, t.ForKind.SERIAL, t.BufferStore(a, a[0] + 1, [0])),
        annotations={'tl_pipelined_num_stages': -1})
    _, p2, _ = run(stmt)
    assert not p2.plans and p2.deferred_scopes


@pytest.mark.parametrize('count', [0, 1])
def test_zero_one_trip_serial_has_no_cross_round_execution_edges(count):
    _, t = native(); k = t.Var('k', 'int32'); a = t.decl_buffer((1,), 'float32')
    _, p2, report = run(t.For(k, 0, count, t.ForKind.SERIAL, t.BufferStore(a, a[0] + 1, [0])))
    assert all(not p.cross_round.relations for p in p2.plans)
    if count == 1:
        assert len(p2.plans) == 1
    else:
        assert not any(p.endpoints for p in p2.plans)
        assert report['source_accounting']['source_mapping']
