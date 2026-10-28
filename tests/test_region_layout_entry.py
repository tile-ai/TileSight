"""Public P3-A reporting and isolated scan contracts."""
import csv
import pytest
from conftest import needs_tilelang
from tilesight_for_tilelang import api
from tilesight_for_tilelang.report import write_bundle
from tools.tileops_cases.region_stage import outcome, project, summary, write_ledger


def test_entry_failure_preserves_requested_layout_stage(tmp_path):
    result = api.profile_source_file('/missing/kernel.py', 'kernel', stop_after='region-layout')
    payload = result.payload()
    assert payload['passes']['entry']['execution_status'] == 'failed'
    assert payload['passes']['region-layout']['execution_status'] == 'not_run'
    bundle = write_bundle(result, tmp_path)
    assert 'perfetto' not in bundle
    assert 'P3-A preserves loop containment' in bundle['markdown'].read_text()


def test_scan_reports_deferred_and_inherited_separately(tmp_path):
    from tools.tileops_cases.run import write_csv, coverage_summary
    row = dict(case_id='case', op='op', kernel='kernel', status='complete', report_status='completed',
               analysis_scope='region-layout', passes={'region-layout': {'execution_status': 'completed'}},
               region_layout=project(dict(summary=dict(segment_count=2, empty_region_count=1, analyzed_loop_count=1,
                   outer_loop_count=1, deferred_region_count=1, instance_count=5, ownership_count=5),
                   inherited_context=dict(p1_diagnostics=[{'code': 'ws_conversion_deferred'}],
                                          p2_summary={'unresolved_requirement_count': 3}))))
    assert outcome(row) == 'layout_with_deferred_regions'
    totals = coverage_summary([row], 'region-layout')
    assert totals == summary([row])
    assert totals['totals']['inherited_p2_unresolved'] == 3
    write_ledger([row], tmp_path/'coverage.md', totals)
    write_csv([row], tmp_path/'coverage.csv')
    with (tmp_path/'coverage.csv').open() as stream:
        saved = next(csv.DictReader(stream))
    assert saved['region_outcome'] == 'layout_with_deferred_regions'
    assert saved['region_segments'] == '2'
    assert saved['region_empty_regions'] == '1'
    assert '1 / 3' in (tmp_path/'coverage.md').read_text()


@needs_tilelang
@pytest.mark.parametrize('fail', [False, True])
def test_public_layout_consumes_exact_p2_and_stops_before_model(monkeypatch, tmp_path, fail):
    from tilelang import tvm
    from tilesight_for_tilelang.capture import Capture, DeviceFacts
    from tilesight_for_tilelang.semantics import scheduling_plan, workload, dependency_pass
    from tilesight_for_tilelang.semantics.scheduling_plan import composition
    t = tvm.tirx; a = t.decl_buffer((1,), 'float32'); j, k = t.Var('j', 'int32'), t.Var('k', 'int32')
    prim = t.PrimFunc([], t.For(j, 0, 3, t.ForKind.SERIAL,
        t.For(k, 0, 4, t.ForKind.SERIAL, t.BufferStore(a, a[0] + 1, [0]))))
    monkeypatch.setattr(api, 'capture', lambda *a, **k: Capture(prim, DeviceFacts('test', (1,1,1), (128,1,1),0,()), 'sm_90a',(),()))
    def forbidden(*a, **k): raise AssertionError('unrequested interpretation or backend')
    monkeypatch.setattr(api, 'translate', forbidden)
    monkeypatch.setattr(api.backend, 'load', forbidden)
    monkeypatch.setattr(workload, 'extract_operation_work', forbidden)
    monkeypatch.setattr(dependency_pass, 'analyze_dependencies', forbidden)
    original = scheduling_plan.analyze_pipeline_scopes
    partition = composition.reduce_regions
    monkeypatch.setattr(composition, 'partition_regions', forbidden)
    monkeypatch.setattr(composition, 'analyze_segments', forbidden)
    monkeypatch.setattr(composition, 'assemble_regions', forbidden)
    observed = []
    def p2(*a, **k):
        value = original(*a, **k); observed.append(value); return value
    def layout(value):
        assert len(observed) == 1 and value is observed[0]
        if fail: raise RuntimeError('injected layout failure')
        return partition(value)
    monkeypatch.setattr(scheduling_plan, 'analyze_pipeline_scopes', p2)
    monkeypatch.setattr(composition, 'reduce_regions', layout)
    result = api.profile_primfunc(prim, stop_after='region-layout')
    payload = result.payload()
    assert payload['passes']['pipeline-analysis']['execution_status'] == 'completed'
    assert payload['passes']['region-layout']['execution_status'] == ('failed' if fail else 'completed')
    assert payload['passes']['region-composition']['execution_status'] == 'not_run'
    assert result.estimate is None
    if not fail:
        artifact = payload['region_layout']
        assert artifact['schema'] == 'tilesight-region-reduction/v1'
        assert artifact['canonical_product'] == 'reduction_chains'
        assert artifact['root_chain'] in artifact['chains'] and len(artifact['loops']) == 2
        assert artifact['summary']['outer_loop_count'] == 1
        assert artifact['summary']['analyzed_loop_count'] == 1
        assert artifact['summary']['instance_count'] == artifact['summary']['ownership_count']
        assert artifact['input_identity'] == observed[0].input_identity
        inherited = artifact['inherited_context']
        assert inherited['structure_summary'] == payload['structure']['summary']
        assert inherited['selection_summary'] == payload['selection']['summary']
        assert inherited['selected_structure_summary'] == payload['pipeline_analysis']['inherited_context']['selected_structure_summary']
    bundle = write_bundle(result, tmp_path)
    assert 'html' in bundle
    if not fail:
        text = bundle['markdown'].read_text()
        assert 'Region domains and grouping' in text and 'numeric_extent' in text
        assert 'selected_structure_summary' in text


@needs_tilelang
def test_native_participant_container_with_two_selected_loops():
    from tilelang import tvm
    from test_pipeline_serial_selection import run
    from tilesight_for_tilelang.semantics.scheduling_plan.composition import partition_regions, region_layout_report
    from test_region_layout import walk
    t = tvm.tirx; tx = t.Var('tx', 'int32'); k = t.Var('k', 'int32'); j = t.Var('j', 'int32')
    a = t.decl_buffer((64,), 'float32', scope='shared')
    branch = t.IfThenElse(tx < 32,
        t.For(k, 0, 8, t.ForKind.SERIAL, t.BufferStore(a, a[tx] + 1, [tx])),
        t.For(j, 0, 8, t.ForKind.SERIAL, t.BufferStore(a, a[tx] + 2, [tx])))
    iv = t.IterVar(tvm.ir.Range(0, 64), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    _, p2, _ = run(t.AttrStmt(iv, 'thread_extent', 64, branch))
    layout = partition_regions(p2)
    groups = [n for n in walk(layout.root) if n.source_node.kind == 'participant_group']
    assert len(groups) == 1 and groups[0].kind == 'group'
    assert [r for r, _ in groups[0].children] == ['then', 'else']
    assert len([n for n in walk(layout.root) if n.kind == 'analyzed_loop']) == 2
    artifact = region_layout_report(layout)
    assert artifact['summary']['instance_count'] == len(p2.execution.instances)
    from tilesight_for_tilelang.semantics.issuers import context_reference
    def rows(n):
        yield n
        for child in n['children']:
            yield from rows(child['node'])
    group = next(n for n in rows(artifact['tree']) if n['source']['kind'] == 'participant_group')
    assert group['source']['context_ref'] == context_reference(groups[0].source_node.occurrence)
    assert group['source']['participation'] is not None


@needs_tilelang
def test_native_empty_participant_arm_has_no_segment_but_keeps_context():
    from tilelang import tvm
    from test_pipeline_serial_selection import run
    from test_region_layout import walk
    from tilesight_for_tilelang.semantics.scheduling_plan.composition import partition_regions, region_layout_report
    t=tvm.tirx; tx=t.Var('tx','int32'); k=t.Var('k','int32'); a=t.decl_buffer((64,),'float32')
    stmt=t.IfThenElse(tx<32,t.For(k,0,0,t.ForKind.SERIAL,t.BufferStore(a,a[tx]+1,[tx])),None)
    iv=t.IterVar(tvm.ir.Range(0,64),tx,t.IterVar.ThreadIndex,'threadIdx.x')
    _,p2,_=run(t.AttrStmt(iv,'thread_extent',64,stmt))
    layout=partition_regions(p2)
    group=next(n for n in walk(layout.root) if n.source_node.kind=='participant_group')
    assert group.children[1][0]=='else' and group.children[1][1].kind=='empty'
    assert group.children[0][1].kind=='analyzed_loop'
    assert group.children[0][1].source_node.original.loop.numeric_extent==0
    report=region_layout_report(layout)
    assert report['summary']['empty_region_count']==1
    assert all(s.instance_ids for s in layout.segments)
