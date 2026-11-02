"""P2 public stage and full-catalog outcome contracts."""
import pytest
from conftest import needs_tilelang
from tilesight_for_tilelang import api
from tilesight_for_tilelang.report import write_bundle
from tools.tileops_cases.pipeline_stage import outcome, project, summary


def test_entry_failure_keeps_requested_report(tmp_path):
    result = api.profile_source_file('/missing/kernel.py', 'kernel', stop_after='pipeline-analysis', pipeline_inner_loop_mode='full')
    payload = result.payload()
    assert payload['passes']['entry']['execution_status'] == 'failed'
    assert payload['passes']['pipeline-analysis']['execution_status'] == 'not_run'
    bundle = write_bundle(result, tmp_path)
    assert 'markdown' in bundle and 'perfetto' not in bundle
    assert 'P2 analyzes Pipeline-local' in bundle['markdown'].read_text()


def test_scan_keeps_applicability_failures_and_partial_separate():
    def row(scopes, deferred=0, diagnostics=None):
        return dict(status='complete', report_status='completed',
            passes={'pipeline-analysis': {'execution_status': 'completed'}},
            pipeline_analysis=dict(identified_scope_count=scopes, deferred_scope_count=deferred,
                relation_analysis='partial', diagnostic_counts=diagnostics or {}))
    rows = [row(0), row(0, 1), row(1), row(1, diagnostics={'memory': 3}), row(1, 1),
            dict(status='failed', stage='timeout'),
            dict(status='refused', passes={'capture': {'execution_status': 'failed'}})]
    assert [outcome(r) for r in rows] == ['no_pipeline_scope', 'deferred_scopes_only',
        'completed_no_reported_diagnostics', 'completed_with_diagnostics', 'analyzed_and_deferred_scopes',
        'timeout', 'capture_failed']
    assert summary(rows)['p2_executed'] == 5
    assert project({'summary': {'relation_analysis': 'partial'}, 'scopes': []})['relation_analysis'] == 'partial'


def test_assumptions_are_visible_without_becoming_diagnostics(tmp_path):
    import csv
    from tilesight_for_tilelang.report import render_pipeline_analysis_markdown
    from tools.tileops_cases.pipeline_stage import write_ledger
    from tools.tileops_cases.run import write_csv
    artifact = dict(summary=dict(identified_scope_count=1, condition_assumption_count=2,
        recurrence_assumption_count=3), conditional_values=[dict(policy='conservative_union')])
    row = dict(case_id='example', op='Example', kernel='kernel', status='complete',
        analysis_scope='pipeline-analysis', passes={'pipeline-analysis': {'execution_status': 'completed'}},
        pipeline_analysis=project(artifact))
    totals = summary([row])
    assert totals['assumption_cases']['condition_assumption_count'] == 1
    assert totals['assumptions']['recurrence_assumption_count'] == 3
    assert not totals['diagnostic_cases']
    assert 'conservative_union' in render_pipeline_analysis_markdown({'pipeline_analysis': artifact})
    write_ledger([row], tmp_path/'coverage.md', totals)
    assert '2 / 3' in (tmp_path/'coverage.md').read_text()
    write_csv([row], tmp_path/'coverage.csv')
    with (tmp_path/'coverage.csv').open() as stream:
        saved = next(csv.DictReader(stream))
    assert saved['condition_assumptions'] == '2' and saved['recurrence_assumptions'] == '3'


@needs_tilelang
@pytest.mark.parametrize('fail', [False, True])
def test_public_p2_consumes_same_p1_and_preserves_stage_failure(monkeypatch, tmp_path, fail):
    from tilelang import tvm
    from tilesight_for_tilelang.capture import Capture, DeviceFacts
    from tilesight_for_tilelang.semantics import scheduling_plan, dependency_pass, workload
    t=tvm.tirx; a=t.decl_buffer((1,), 'float32'); k=t.Var('k','int32')
    prim=t.PrimFunc([],t.For(k,0,4,t.ForKind.SERIAL,t.BufferStore(a,a[0]+1,[0]),annotations={'tl_pipelined_num_stages':2}))
    monkeypatch.setattr(api, 'capture', lambda *a, **k: Capture(prim, DeviceFacts('test',(1,1,1),(128,1,1),0,()),'sm_90a',(),()))
    def forbidden(*a, **k): raise AssertionError('unrequested downstream stage')
    monkeypatch.setattr(api,'translate',forbidden)
    monkeypatch.setattr(api.backend,'load',forbidden)
    monkeypatch.setattr(dependency_pass,'analyze_dependencies',forbidden)
    monkeypatch.setattr(workload,'extract_operation_work',forbidden)
    normalize=scheduling_plan.normalize_execution_structure
    analyze=scheduling_plan.analyze_pipeline_scopes
    objects=[]
    def p1(*a, **k):
        result=normalize(*a,**k); objects.append(result); return result
    def p2(value):
        assert len(objects)==1 and value is objects[0]
        if fail: raise RuntimeError('injected P2 failure')
        return analyze(value)
    monkeypatch.setattr(scheduling_plan,'normalize_execution_structure',p1)
    monkeypatch.setattr(scheduling_plan,'analyze_pipeline_scopes',p2)
    result=api.profile_primfunc(prim,stop_after='pipeline-analysis')
    payload=result.payload()
    assert payload['passes']['execution-structure']['execution_status']=='completed'
    assert payload['passes']['pipeline-analysis']['execution_status']==('failed' if fail else 'completed')
    assert result.estimate is None
    assert payload['passes']['program']['execution_status']=='not_run'
    if not fail:
        assert payload['pipeline_analysis']['input_identity']==objects[0].input_identity
        assert payload['pipeline_analysis']['summary']['identified_scope_count']==1
        output = payload['pipeline_analysis']['output']
        assert output['schema']=='tilesight-pipeline-output/v1'
        assert output['summary']['plan_count']==1
        assert output['plans'][0]['trip_count']==4
    assert 'markdown' in write_bundle(result,tmp_path)


def test_ws_without_pipeline_annotation_is_still_deferred():
    p2=project({'summary': {'identified_scope_count':0,'deferred_scope_count':0},
                'inherited_context': {'p1_diagnostics':[{'code':'ws_conversion_deferred'}]}})
    assert p2['ws_deferred_count']==1
    assert outcome({'passes':{'pipeline-analysis':{'execution_status':'completed'}},'pipeline_analysis':p2})=='deferred_scopes_only'


@needs_tilelang
def test_inactive_pipeline_is_not_reported_as_missing_support():
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.structure_pass import analyze_structure
    from tilesight_for_tilelang.semantics.branch_selection import select_branches
    from tilesight_for_tilelang.semantics.scheduling_plan import normalize_execution_structure, analyze_pipeline_scopes, pipeline_analysis_report
    from dataclasses import replace
    t=tvm.tirx; k=t.Var('k','int32'); a=t.decl_buffer((1,), 'float32')
    stmt=t.For(k,0,4,t.ForKind.SERIAL,t.BufferStore(a,t.FloatImm('float32',1),[0]),annotations={'tl_pipelined_num_stages':2})
    execution=normalize_execution_structure(select_branches(analyze_structure(stmt)))
    result=analyze_pipeline_scopes(execution)
    scope=replace(execution.pipeline_scopes[0],status='inactive')
    plan=result.plans[0]
    instance=replace(plan.endpoints[0].instance,disposition='inactive')
    result=replace(result,plans=(replace(plan,deferred_instances=(instance,)),),deferred_scopes=(scope,))
    report=pipeline_analysis_report(result)
    assert report['summary']['deferred_scope_count']==0
    assert report['summary']['inactive_scope_count']==1
    assert report['summary']['deferred_instance_count']==0
    assert report['scopes'][0]['deferred_instances']==[]
    assert len(report['scopes'][0]['inactive_instances'])==1
    inactive_only=project(pipeline_analysis_report(replace(result,plans=())))
    assert outcome({'passes':{'pipeline-analysis':{'execution_status':'completed'}},'pipeline_analysis':inactive_only})=='no_pipeline_scope'
