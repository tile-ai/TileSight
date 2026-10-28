"""P3-B public stage, native upstream products and independent consumption."""
import csv
import pytest
from conftest import needs_tilelang
from tilesight_for_tilelang import api
from tilesight_for_tilelang.report import write_bundle
from tools.tileops_cases.composition_stage import project, outcome


def test_failed_entry_keeps_composition_report_and_not_run_stages(tmp_path):
    profile = api.profile_source_file('/missing/kernel.py', 'kernel', stop_after='region-composition')
    payload = profile.payload()
    assert payload['passes']['entry']['execution_status'] == 'failed'
    assert payload['passes']['region-composition']['execution_status'] == 'not_run'
    bundle = write_bundle(profile, tmp_path)
    assert 'perfetto' not in bundle
    assert 'Region composition report' in bundle['markdown'].read_text()


def test_scan_preserves_assumptions_deferred_and_gaps_separately(tmp_path):
    from tools.tileops_cases.run import write_csv, coverage_summary
    row = dict(case_id='case', op='op', kernel='kernel', status='complete', report_status='completed',
        analysis_scope='region-composition', passes={'region-composition': {'execution_status': 'completed'}},
        region_composition=project(dict(summary=dict(segment_count=1, relation_count=3,
            assumption_count=2, deferred_region_count=1, diagnostic_count=0, inherited_requirement_count=4))))
    assert outcome(row) == 'composition_with_deferred_regions'
    assert coverage_summary([row], 'region-composition')['totals']['assumption_count'] == 2
    assert coverage_summary([row], 'region-composition')['totals']['inherited_p2_unresolved'] == 4
    write_csv([row], tmp_path/'coverage.csv')
    with (tmp_path/'coverage.csv').open() as stream:
        saved = next(csv.DictReader(stream))
    assert saved['composition_outcome'] == 'composition_with_deferred_regions'
    assert saved['composition_relations'] == '3' and None not in saved


@needs_tilelang
@pytest.mark.parametrize('fail', [False, True])
def test_public_composition_consumes_layout_once_and_never_reopens_solvers(monkeypatch, tmp_path, fail):
    from tilelang import tvm
    from tilesight_for_tilelang.capture import Capture, DeviceFacts
    from tilesight_for_tilelang.semantics import scheduling_plan, workload, dependency_pass
    from tilesight_for_tilelang.semantics.scheduling_plan import composition, pipeline_relations
    t = tvm.tirx; a = t.decl_buffer((1,), 'float32'); j, k = t.Var('j', 'int32'), t.Var('k', 'int32')
    body = t.SeqStmt([t.BufferStore(a, 1., [0]),
        t.For(k, 0, 4, t.ForKind.SERIAL, t.BufferStore(a, a[0] + 1, [0])), t.Evaluate(a[0])])
    prim = t.PrimFunc([], t.For(j, 0, 3, t.ForKind.SERIAL, body))
    monkeypatch.setattr(api, 'capture', lambda *a, **k: Capture(prim, DeviceFacts('test', (1,1,1), (128,1,1),0,()), 'sm_90a',(),()))
    def forbidden(*a, **k): raise AssertionError('unrequested or repeated solver')
    for obj, attr in ((api,'translate'), (api.backend,'load'), (workload,'extract_operation_work'),
                      (dependency_pass,'analyze_dependencies')):
        monkeypatch.setattr(obj, attr, forbidden)
    from tilesight_for_tilelang.semantics.scheduling_plan.composition import assembly
    compose, partition = assembly.assemble_chains, composition.reduce_regions
    observed = []
    def layout(value):
        output = partition(value); observed.append(output); return output
    def consume(value, segment_result):
        assert len(observed) == 1 and value is observed[0]
        if fail: raise RuntimeError('injected composition failure')
        monkeypatch.setattr(scheduling_plan, 'analyze_pipeline_scopes', forbidden)
        monkeypatch.setattr(pipeline_relations, 'analyze_same_round', forbidden)
        return compose(value, segment_result)
    monkeypatch.setattr(composition, 'reduce_regions', layout)
    monkeypatch.setattr(assembly, 'assemble_chains', consume)
    profile = api.profile_primfunc(prim, stop_after='region-composition')
    payload = profile.payload()
    assert payload['passes']['region-layout']['execution_status'] == 'completed'
    assert payload['passes']['region-composition']['execution_status'] == ('failed' if fail else 'completed')
    assert payload['passes']['analysis']['execution_status'] == 'not_run' and profile.estimate is None
    if not fail:
        report = payload['region_composition']
        assert report['schema'] == 'tilesight-chain-composition/v1'
        assert payload['region_layout']['schema'] == 'tilesight-region-reduction/v1'
        assert payload['region_segments']['schema'] == 'tilesight-chain-analysis/v1'
        assert report['summary']['outer_loop_count'] == 1
        def walk(n):
            yield n
            for _, child in n['children']: yield from walk(child)
        outer = next(n for n in walk(report['tree']) if n['kind'] == 'outer_loop')
        assert outer['ordering']=='serial_repetition'
        assert payload['passes']['region-segments']['execution_status']=='completed'
        assert payload['region_segments']['summary']['consumed_instance_count'] > 0
        bundle = write_bundle(profile, tmp_path)
        assert bundle['html'].is_file() and bundle['markdown'].is_file()


@needs_tilelang
def test_native_participant_loop_and_zero_trip_preserve_identity():
    from tilelang import tvm
    from test_pipeline_serial_selection import run
    from tilesight_for_tilelang.semantics.scheduling_plan.composition import partition_regions, analyze_segments, assemble_regions
    t=tvm.tirx; tx,k=t.Var('tx','int32'),t.Var('k','int32'); a=t.decl_buffer((64,),'float32',scope='shared')
    stmt=t.IfThenElse(tx//32==0,t.For(k,0,0,t.ForKind.SERIAL,t.BufferStore(a,a[tx]+1,[tx])),None)
    iv=t.IterVar(tvm.ir.Range(0,64),tx,t.IterVar.ThreadIndex,'threadIdx.x')
    _,p2,_=run(t.AttrStmt(iv,'thread_extent',64,stmt))
    layout=partition_regions(p2)
    b=analyze_segments(layout)
    result=assemble_regions(layout,b)
    def walk(n):
        yield n
        for _,c in n.children: yield from walk(c)
    atomic=next(n for n in walk(result.root) if n.kind=='analyzed_loop')
    assert atomic.loop_domain['resolved']['trip_count']==0
    assert atomic.loop_completion is None


@needs_tilelang
def test_native_scalar_index_use_is_a_completion_dependency():
    from tilelang import tvm
    from test_pipeline_serial_selection import run
    from tilesight_for_tilelang.semantics.scheduling_plan.composition import partition_regions, analyze_segments, assemble_regions
    t=tvm.tirx; idx=t.Var('idx','int32'); a=t.decl_buffer((16,),'int32',scope='shared')
    stmt=t.SeqStmt([t.Bind(idx,t.call_extern('int32','unknown_index')),t.BufferStore(a,1,[idx])])
    _,p2,_=run(stmt)
    layout=partition_regions(p2)
    b=analyze_segments(layout)
    result=assemble_regions(layout,b)
    def walk(n):
        yield n
        for _,c in n.children: yield from walk(c)
    assert any(e.kind=='scalar_value' and e.source_event=='done' for u in b.segments.values() for e in u.dependencies)
    assert any(d[-1]=='operation_effects_uninterpreted' for u in b.segments.values() for d in u.diagnostics)


@needs_tilelang
@pytest.mark.parametrize('with_gap', [False, True])
def test_p3_completion_policy_does_not_change_p2_protocol_or_diagnostic_products(with_gap):
    import json
    from dataclasses import replace
    from tilelang import tvm
    from test_pipeline_serial_selection import run
    from tilesight_for_tilelang.semantics.scheduling_plan import pipeline_analysis_report
    from tilesight_for_tilelang.semantics.scheduling_plan.composition import partition_regions, analyze_segments, assemble_regions, region_composition_report
    t=tvm.tirx; k=t.Var('k','int32')
    stmt=t.For(k,0,3,t.ForKind.SERIAL,t.Evaluate(t.call_intrin('handle','tirx.ptx_commit_group')))
    _,p2,_=run(stmt)
    if with_gap:
        plan=p2.plans[0]
        finding=(plan.endpoints[0].endpoint_id,'preserved_upstream_requirement')
        p2=replace(p2,plans=(replace(plan,same_round=replace(plan.same_round,
                   diagnostics=(*plan.same_round.diagnostics,finding))),))
    before=json.dumps(pipeline_analysis_report(p2),sort_keys=True)
    layout=partition_regions(p2)
    b=analyze_segments(layout)
    result=assemble_regions(layout,b)
    assert json.dumps(pipeline_analysis_report(p2),sort_keys=True)==before
    report=region_composition_report(result)
    assert report['summary']['loop_completion_assumption_count']==1
    assert not hasattr(result.root,'boundary')
    assert result.root.p2_ref==p2.plans[0].scope_id
    assert not any(d[-1]=='whole_loop_protocol_transfer_pending' for d in report['diagnostics'])
    if with_gap:
        assert finding in result.root.inherited['findings']
        assert report['summary']['coverage_status']=='limited'


@needs_tilelang
def test_b_stop_writes_reports_without_c(monkeypatch,tmp_path):
    from tilelang import tvm
    from tilesight_for_tilelang.capture import Capture,DeviceFacts
    from tilesight_for_tilelang.semantics.scheduling_plan import composition
    t=tvm.tirx;a=t.decl_buffer((1,),'float32');prim=t.PrimFunc([],t.BufferStore(a,1.,[0]))
    monkeypatch.setattr(api,'capture',lambda *a,**kw:Capture(prim,DeviceFacts('test',(1,1,1),(32,1,1),0,()),'sm_90a',(),()))
    def forbidden(*a,**kw):raise AssertionError('B invoked C')
    monkeypatch.setattr(composition,'assemble_regions',forbidden)
    profile=api.profile_primfunc(prim,stop_after='region-segments')
    payload=profile.payload()
    assert payload['passes']['region-segments']['execution_status']=='completed'
    assert payload['passes']['region-composition']['execution_status']=='not_run'
    assert payload['region_segments']['schema']=='tilesight-chain-analysis/v1'
    bundle=write_bundle(profile,tmp_path)
    assert 'Region segment analysis report' in bundle['markdown'].read_text()
    assert 'perfetto' not in bundle
