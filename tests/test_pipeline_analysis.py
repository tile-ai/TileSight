"""P2 inventory follows P1 ownership, without asserting schedule semantics."""
from dataclasses import replace
import json

import pytest

from conftest import needs_tilelang
from tilesight_for_tilelang.semantics.scheduling_plan import (
    normalize_execution_structure, analyze_pipeline_scopes, pipeline_analysis_report,
    execution_structure_report)
from tilesight_for_tilelang.semantics.structure_pass import analyze_structure
from tilesight_for_tilelang.semantics.branch_selection import select_branches


def native():
    from tilelang import tvm
    return tvm, tvm.tirx


def pipeline(t, variable, body, extent=8, minimum=0):
    return t.For(variable, minimum, extent, t.ForKind.SERIAL, body,
                 annotations={'tl_pipelined_num_stages': 2})


def run(stmt, mode='cap16'):
    p1 = normalize_execution_structure(select_branches(analyze_structure(stmt)), inner_loop_mode=mode)
    before = json.dumps(execution_structure_report(p1), sort_keys=True)
    result = analyze_pipeline_scopes(p1, infer=False)
    report = pipeline_analysis_report(result)
    assert json.dumps(execution_structure_report(p1), sort_keys=True) == before
    assert result.input_identity == p1.input_identity == report['input_identity']
    assert report['summary']['inventory_status'] == 'completed'
    assert report['summary']['relation_analysis'] == 'not_run'
    assert report['summary']['boundary_analysis'] == 'not_applicable'
    assert report['summary']['region_composition_policy'] == 'serial_regions'
    assert report['summary']['region_composition_execution'] == 'not_run'
    assert report['summary']['program_emission'] == 'not_run'
    return p1, result, report


def test_requires_p1_product():
    with pytest.raises(TypeError, match='ExecutionStructure'):
        analyze_pipeline_scopes(object())


@needs_tilelang
def test_no_pipeline_preserves_external_inventory_without_synthesizing_scope():
    _, t = native(); a = t.decl_buffer((1,), 'float32')
    p1, result, report = run(t.BufferStore(a, a[0] + 1, [0]))
    assert not result.plans
    assert result.outside_instances == p1.instances
    assert report['summary']['coverage_status'] == 'not_applicable'


@needs_tilelang
def test_sequential_pipelines_keep_distinct_instances_and_no_cross_scope_edges():
    _, t = native(); a = t.decl_buffer((1,), 'float32', scope='local')
    k, j = t.Var('k', 'int32'), t.Var('k', 'int32')
    body = t.BufferStore(a, a[0] + 1, [0])
    _, result, report = run(t.SeqStmt([pipeline(t, k, body), pipeline(t, j, body)]))
    assert len(result.plans) == 2
    first, second = result.plans
    assert first.scope_id != second.scope_id
    assert not {e.endpoint_id for e in first.endpoints} & {e.endpoint_id for e in second.endpoints}
    assert report['summary']['coverage_status'] == 'not_assessed'
    for plan in report['scopes']:
        assert plan['relations'] is None and plan['boundary'] is None
        assert len(plan['issuer_refs']) == 1


@needs_tilelang
def test_expression_sites_are_not_implicitly_serialized_or_renamed_as_phases():
    _, t = native(); a = t.decl_buffer((2,), 'float32'); k = t.Var('k', 'int32')
    p1, result, report = run(pipeline(t, k, t.BufferStore(a, a[0] + a[1], [0])))
    assert len(result.plans[0].endpoints) == 4  # two loads, add, store
    assert {e.endpoint_id for e in result.plans[0].endpoints} == {i.instance_id for i in p1.instances}
    assert report['scopes'][0]['relations'] is None
    assert 'actor_sequence' not in report['scopes'][0]


@needs_tilelang
@pytest.mark.parametrize('mode,extent,instances', [('full', 20, 20), ('cap16', 20, 16), ('cap16', 4, 4)])
def test_expanded_instances_preserve_source_axis_address_and_cost_weights(mode, extent, instances):
    _, t = native(); a = t.decl_buffer((32,), 'float32'); k, j = t.Var('k', 'int32'), t.Var('j', 'int32')
    stmt = pipeline(t, k, t.For(j, 2, extent, t.ForKind.SERIAL,
        t.BufferStore(a, t.FloatImm('float32', 1), [j])), minimum=3)
    p1, result, report = run(stmt, mode)
    endpoints = result.plans[0].endpoints
    assert len(endpoints) == instances
    assert len({e.operation.operation_id for e in endpoints}) == 1
    assert all(e.operation.site.accesses[0].offsets[0].same_as(j) for e in endpoints)
    assert all(e.instance == p1.instances[n] for n, e in enumerate(endpoints))
    assert result.plans[0].node.original.loop.variable.same_as(k)
    assert report['scopes'][0]['loop']['numeric_minimum'] == 3
    if instances < extent:
        assert all(e.instance.bindings[0].actual_value is None for e in endpoints)
        assert all(e.instance.cost_weight == (5, 4) for e in endpoints)
    else:
        assert [e.instance.bindings[0].actual_value for e in endpoints] == list(range(2, 2 + extent))


@needs_tilelang
def test_segments_preserve_distinct_scope_domains_and_instance_identity():
    _, t = native(); a = t.decl_buffer((1,), 'float32'); k = t.Var('k', 'int32')
    stmt = pipeline(t, k, t.IfThenElse(k < 4,
        t.BufferStore(a, t.FloatImm('float32', 1), [0]),
        t.BufferStore(a, t.FloatImm('float32', 2), [0])))
    _, result, report = run(stmt)
    assert len(result.plans) == 2
    assert len({p.node.segment_id for p in result.plans}) == 2
    assert all(p.node.effective_domain is not None for p in result.plans)
    stores = [e for p in result.plans for e in p.endpoints if e.operation.site.kind == 'store']
    assert len({e.endpoint_id for e in stores}) == 2
    # P1 also retains the condition evaluation in both segment occurrences.
    conditions = [e for p in result.plans for e in p.endpoints if e.operation.site.kind != 'store']
    assert len({e.operation.operation_id for e in conditions}) == 1
    assert len({e.endpoint_id for e in conditions}) == 2
    assert all(p['effective_domain'] is not None for p in report['scopes'])


@needs_tilelang
def test_nested_pipeline_deferred_sources_do_not_become_outer_endpoints():
    _, t = native(); a = t.decl_buffer((1,), 'float32')
    k, j, m = (t.Var(name, 'int32') for name in ('k', 'j', 'm'))
    write = t.BufferStore(a, t.FloatImm('float32', 1), [0])
    # Both inner Pipeline records survive, although P1 retains their entire
    # subtree at a single deferred target node.
    stmt = pipeline(t, k, t.SeqStmt([write, pipeline(t, j, pipeline(t, m, write))]))
    p1, result, report = run(stmt)
    assert len(result.plans) == 1 and len(result.deferred_scopes) == 2
    plan = result.plans[0]
    assert len(plan.endpoints) == 1 and len(plan.deferred_instances) == 1
    assert len(plan.deferred_regions) == 1
    assert set(e.endpoint_id for e in plan.endpoints).isdisjoint(
        i.instance_id for i in plan.deferred_instances)
    assert any(s.node_id not in {plan.node.node_id, plan.deferred_regions[0].node_id}
               for s in result.deferred_scopes)
    assert report['scopes'][0]['inherited_diagnostics']
    assert len(p1.instances) == 2


@needs_tilelang
def test_ws_and_source_only_pipeline_records_are_deferred_without_ordinary_plan():
    from tilesight_for_tilelang.semantics.structure import WS_SCOPE_ATTRIBUTE
    _, t = native(); a = t.decl_buffer((1,), 'float32'); k = t.Var('k', 'int32')
    stmt = t.AttrStmt(t.IntImm('int32', 0), WS_SCOPE_ATTRIBUTE, 1,
        pipeline(t, k, t.BufferStore(a, t.FloatImm('float32', 1), [0])))
    _, result, report = run(stmt)
    assert not result.plans and len(result.execution.ws_scopes) == 1
    assert all(i.disposition == 'deferred' for i in result.outside_instances)
    assert any(d['code'] == 'ws_role_domains_unresolved' for d in report['inherited_context']['p1_diagnostics'])
    assert report['summary']['ws_prepared_scope_count'] == 1


@needs_tilelang
def test_zero_iteration_body_sources_remain_accounted_for():
    _, t = native(); a = t.decl_buffer((1,), 'float32'); k = t.Var('k', 'int32')
    p1, result, report = run(pipeline(t, k, t.BufferStore(a, t.FloatImm('float32', 1), [0]), extent=0))
    assert not any(plan.endpoints for plan in result.plans)
    assert report['source_accounting']['source_mapping']
    assert report['source_accounting']['inactive_operation_ids'] == [o.operation_id for o in p1.operations]


@needs_tilelang
def test_report_is_detached_and_includes_original_access_and_issuer_context():
    _, t = native(); a = t.decl_buffer((8,), 'float32'); k = t.Var('k', 'int32')
    _, result, report = run(pipeline(t, k, t.BufferStore(a, t.FloatImm('float32', 1), [k])))
    first = report['scopes'][0]['endpoints'][0]
    assert first['issuer_ref'] == 'issuer:cta'
    assert first['source']['accesses'][0]['offsets'][0]['expression'] == 'k'
    assert first['context_ref']
    expected = json.dumps(report, sort_keys=True)
    first['source']['accesses'].clear()
    report['scopes'].clear()
    assert json.dumps(pipeline_analysis_report(result), sort_keys=True) == expected


@needs_tilelang
def test_broken_instance_contract_is_an_execution_error_not_semantic_diagnostic():
    _, t = native(); a = t.decl_buffer((1,), 'float32'); k = t.Var('k', 'int32')
    p1, _, _ = run(pipeline(t, k, t.BufferStore(a, t.FloatImm('float32', 1), [0])))
    with pytest.raises(ValueError, match='no source operation'):
        analyze_pipeline_scopes(replace(p1, instances=(replace(p1.instances[0], source_operation_id='missing'),)))
    with pytest.raises(ValueError, match='owner differs'):
        analyze_pipeline_scopes(replace(p1, instances=(replace(p1.instances[0], owner='missing'),)))
    with pytest.raises(ValueError, match='no identified scope'):
        analyze_pipeline_scopes(replace(p1, pipeline_scopes=()))


@needs_tilelang
def test_inherited_structure_findings_keep_reasons_without_new_p1_diagnostic():
    from tilesight_for_tilelang.semantics.contracts import StructureIssue
    _, t = native(); a = t.decl_buffer((1,), 'float32'); k = t.Var('k', 'int32')
    p1, _, _ = run(pipeline(t, k, t.BufferStore(a, t.FloatImm('float32', 1), [0])))
    source = p1.selected.raw_root.source
    issue = StructureIssue(source, 'input_value_unavailable', 'unresolved')
    selected = replace(p1.selected, issues=(issue,), retained_sources=(source,), missing_sources=(source,))
    result = analyze_pipeline_scopes(replace(p1, selected=selected))
    report = pipeline_analysis_report(result)
    assert report['inherited_context']['p1_diagnostics'] == []
    summary = report['inherited_context']['selected_structure_summary']
    assert summary['issues'][0]['reason'] == 'input_value_unavailable'
    assert summary['retained_sources'] == summary['missing_sources'] == [source.node_id]


@needs_tilelang
def test_native_products_do_not_claim_value_equality_across_p1_identities():
    _, t = native(); a = t.decl_buffer((1,), 'float32')
    p1, first, _ = run(t.BufferStore(a, t.FloatImm('float32', 1), [0]))
    second = analyze_pipeline_scopes(replace(p1, input_identity='other_input'))
    assert first != second
