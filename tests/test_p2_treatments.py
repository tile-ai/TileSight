"""Directed fallback and treatment reports preserve unresolved uses independently."""
import csv
from dataclasses import replace
from conftest import needs_tilelang
from tilesight_for_tilelang.semantics.scheduling_plan.conservative.policy import access_treatment
from tilesight_for_tilelang.semantics.scheduling_plan.pipeline_participants import ParticipantDomain, IssueFrontier
from tilesight_for_tilelang.semantics.scheduling_plan.pipeline_state import EventEdges
from tilesight_for_tilelang.semantics.scheduling_plan.pipeline_closure import close_issue_order
from tilesight_for_tilelang.semantics.dependency_pass.geometry import Box
from tools.tileops_cases.pipeline_stage import project, outcome, write_ledger, summary
from tools.tileops_cases.run import write_csv


def test_equal_reasons_on_different_uses_do_not_share_disposition():
    reason = ('address_unknown',)
    represented = access_treatment('read:a', reason, True)
    pending = access_treatment('read:b', reason, False)
    assert represented.disposition == 'assumed' and represented.output_refs == ('read:a',)
    assert pending.disposition == 'unresolved' and not pending.output_refs
    assert represented.reasons == pending.reasons == reason
    assert access_treatment('read:c', reason, True, active=False).disposition == 'inactive'


def test_unknown_domains_keep_branch_frontiers_without_sibling_issue_edges():
    edges = EventEdges(); root = IssueFrontier(edges)
    d = ParticipantDomain(('tx',), None, False, False)
    root.statement(('before',), ('before',), d)
    left, right = root.fork(), root.fork()
    left.statement(('L',), ('L',), d); right.statement(('R',), ('R',), d)
    root.join((left, right)); root.statement(('after',), ('after',), d)
    pairs = {(e.source, e.target) for e in edges.snapshot()}
    assert ('L', 'R') not in pairs and ('R', 'L') not in pairs
    assert {('before', 'L'), ('before', 'R'), ('L', 'after'), ('R', 'after')} <= pairs
    assert all(e.source_event == 'start' for e in edges.snapshot())


def test_round_varying_boxes_cannot_prove_cyclic_disjointness():
    a = ParticipantDomain(('tx',), Box(((0, 16),)), True, False)
    b = ParticipantDomain(('tx',), Box(((16, 32),)), True, False)
    first, last = ((('A',), a),), ((('B',), b),)
    assert not close_issue_order(first, last, ('A', 'B')).relations
    edge, = close_issue_order(first, last, ()).relations
    assert (edge.source, edge.target, edge.distance) == ('B', 'A', 1)
    assert edge.decisions[0].rule_id == 'issue_possible_participation'


def test_report_classification_preserves_sources_and_changes_only_p2_disposition(tmp_path):
    artifact = dict(summary=dict(treatment_schema='p2-treatment/v1', identified_scope_count=1,
        assumption_record_count=2, relation_analysis='partial'),
        inherited_context=dict(p1_diagnostics=[{'code': 'source_unknown'}]),
        scopes=[dict(same_round=dict(diagnostics=[], source_findings=[['A', 'address_unknown']]),
                     cross_round=dict(diagnostics=[], source_findings=[['A', 'query_unknown']]))])
    row = dict(case_id='example', op='Example', kernel='kernel', status='complete', analysis_scope='pipeline-analysis',
        passes={'pipeline-analysis': {'execution_status': 'completed'}}, pipeline_analysis=project(artifact))
    assert not row['pipeline_analysis']['diagnostic_counts']
    assert row['pipeline_analysis']['source_finding_counts'] == {'same_round': 1, 'cross_round': 1, 'p1_diagnostics': 1}
    assert outcome(row) == 'completed_with_assumptions'
    assert row['pipeline_analysis']['relation_analysis'] == 'partial'
    write_csv([row], tmp_path/'coverage.csv');write_ledger([row], tmp_path/'coverage.md', summary([row]))
    saved, = csv.DictReader((tmp_path/'coverage.csv').open())
    assert saved['pipeline_assumption_records'] == '2'
    assert 'p1_diagnostics' in saved['pipeline_source_findings']
    assert 'completed_with_assumptions' in (tmp_path/'coverage.md').read_text()
    artifact['scopes'][0]['same_round']['diagnostics'] = [['B', 'address_unknown']]
    row['pipeline_analysis'] = project(artifact)
    assert outcome(row) == 'completed_with_diagnostics'
    assert row['pipeline_analysis']['source_finding_counts']['same_round'] == 1


@needs_tilelang
def test_native_unknown_read_address_is_recorded_without_manufacturing_memory_edges():
    from test_pipeline_closure import inspect
    from test_pipeline_analysis import native, pipeline
    _, t = native(); k = t.Var('k', 'int32')
    data = t.decl_buffer((64,), 'float32'); indices = t.decl_buffer((1,), 'int32')
    result, report = inspect(pipeline(t, k, t.Evaluate(data[indices[0]])))
    scope = report['scopes'][0]
    assert scope['same_round']['source_findings']
    assert not scope['same_round']['diagnostics']
    assert any(x['purpose'] == 'memory_access' and x['disposition'] == 'assumed' for x in scope['treatments'])
    assert not any(r[0] in ('RAW', 'WAR', 'WAW') for e in result.plans[0].same_round.relations for r in e.reasons)
    assert outcome(dict(passes={'pipeline-analysis': {'execution_status': 'completed'}},
                        pipeline_analysis=project(report))) == 'completed_with_assumptions'


@needs_tilelang
def test_native_uninterpreted_access_effect_stays_unresolved(monkeypatch):
    from test_pipeline_closure import inspect
    from test_pipeline_analysis import native, pipeline
    import tilesight_for_tilelang.semantics.scheduling_plan.access_regions.projection as projection
    original = projection.project_accesses
    def with_missing_effect(*args, **kwargs):
        product = original(*args, **kwargs)
        return replace(product, accesses=tuple(replace(a, description=replace(a.description, mode='uninterpreted'))
                                               for a in product.accesses))
    monkeypatch.setattr(projection, 'project_accesses', with_missing_effect)
    _, t = native(); k = t.Var('k', 'int32'); data = t.decl_buffer((64,), 'float32')
    _, report = inspect(pipeline(t, k, t.Evaluate(data[0])))
    scope = report['scopes'][0]
    assert scope['same_round']['diagnostics']
    assert any(x['disposition'] == 'unresolved' for x in scope['treatments'])
    assert scope['treatment_summary']['status'] == 'unresolved'


@needs_tilelang
def test_inventory_and_cross_round_assumptions_keep_stage_ownership():
    from test_pipeline_closure import inspect
    from test_pipeline_analysis import native, pipeline
    from tilesight_for_tilelang.semantics.scheduling_plan import analyze_pipeline_scopes, pipeline_analysis_report
    from tilesight_for_tilelang.semantics.scheduling_plan.pipeline_closure import CyclicOrdering
    from tilesight_for_tilelang.semantics.scheduling_plan.conservative.contracts import SourceCertainty
    from tilesight_for_tilelang.semantics.scheduling_plan.conservative.policy import decide_dependency
    _, t = native(); k = t.Var('k', 'int32'); a = t.decl_buffer((1,), 'float32')
    result, original = inspect(pipeline(t, k, t.BufferStore(a, t.FloatImm('float32', 1), [0])))
    inventory = pipeline_analysis_report(analyze_pipeline_scopes(result.execution, infer=False))
    assert inventory['scopes'][0]['treatment_summary']['status'] == 'not_run'
    assert outcome(dict(passes={'pipeline-analysis': {'execution_status': 'completed'}},
                        pipeline_analysis=project(inventory))) == 'relation_inventory_only'
    plan = result.plans[0]
    partial = pipeline_analysis_report(replace(result, plans=(replace(plan, cross_round=None),)))
    assert partial['scopes'][0]['treatment_summary']['status'] == 'partial'
    endpoint = plan.endpoints[0].endpoint_id
    edges = EventEdges();edges.add(endpoint, endpoint, distance=1, kind='issue_order', source_event='start',
                                  decision=decide_dependency(SourceCertainty(False, 'cross only')))
    closed = replace(plan.cross_round, relations=edges.snapshot(), issue=CyclicOrdering(edges.snapshot()))
    altered = pipeline_analysis_report(replace(result, plans=(replace(plan, cross_round=closed),)))
    assert altered['scopes'][0]['same_round']['coverage_status'] == original['scopes'][0]['same_round']['coverage_status']
