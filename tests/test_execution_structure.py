"""P1 owns each selected operation without inventing schedule or work."""
import json

import pytest
from conftest import needs_tilelang
from tilesight_for_tilelang.semantics.scheduling_plan import (
    normalize_execution_structure, execution_structure_report)
from tilesight_for_tilelang.semantics.structure_pass import analyze_structure
from tilesight_for_tilelang.semantics.branch_selection import select_branches, branch_selection_report


def native():
    from tilelang import tvm
    return tvm, tvm.tirx


def run(stmt):
    selected = select_branches(analyze_structure(stmt))
    before = json.dumps(branch_selection_report(selected), sort_keys=True)
    result = normalize_execution_structure(selected)
    report = execution_structure_report(result)
    assert json.dumps(branch_selection_report(selected), sort_keys=True) == before
    assert len(result.operations) == len(selected.operation_sites)
    assert len({o.operation_id for o in result.operations}) == len(result.operations)
    assert report['summary']['program_emission'] == 'not_assessed'
    return result, report


def tree(node):
    yield node
    for _, child in node.children:
        yield from tree(child)


@needs_tilelang
@pytest.mark.parametrize('stages,kind', [(None, 'serial_loop'), (0, 'serial_loop'), (3, 'pipeline_loop')])
def test_native_temporal_loop_classification(stages, kind):
    _, t = native()
    k = t.Var('k', 'int32'); a = t.decl_buffer((4,), 'float32', scope='local')
    annotations = {} if stages is None else {'tl_pipelined_num_stages': t.IntImm('int32', stages)}
    result, report = run(t.For(k, 2, 4, t.ForKind.SERIAL, t.BufferStore(a, t.FloatImm('float32', 1), [0]), annotations=annotations))
    assert result.root.kind == kind
    assert report['target_tree']['loop']['numeric_minimum'] == 2
    assert not report['diagnostics']


@needs_tilelang
def test_source_expression_sites_do_not_become_serial_children():
    _, t = native(); a = t.decl_buffer((2,), 'float32')
    result, _ = run(t.BufferStore(a, a[0] + a[1], [0]))
    assert result.root.kind == 'operation'
    assert len(result.root.operations) > 1 and not result.root.children


@needs_tilelang
def test_element_domain_is_preserved_without_temporal_multiplication():
    _, t = native(); i = t.Var('i', 'int32'); a = t.decl_buffer((8,), 'float32')
    result, report = run(t.For(i, 0, 8, t.ForKind.PARALLEL, t.BufferStore(a, a[i] * 2, [i])))
    assert result.root.kind == 'deferred_region' and result.root.reason == 'element_aggregation_pending'
    assert all(o.disposition == 'deferred' for o in result.operations)
    assert all(o['execution_domain'][0]['execution'] == 'parallel_element' for o in report['operations'])
    assert report['retained_regions'][0]['source_tree']['loop']['numeric_extent'] == 8


@needs_tilelang
def test_slot_branch_remains_local_with_both_arms_and_symbolic_loop():
    _, t = native(); k = t.Var('k', 'int32'); a = t.decl_buffer((2,), 'float32', scope='shared')
    result, report = run(t.For(k, 0, 8, t.ForKind.SERIAL,
        t.IfThenElse(k % 2 == 0, t.BufferStore(a, t.FloatImm('float32', 1), [0]),
                     t.BufferStore(a, t.FloatImm('float32', 2), [1]))))
    retained = [n for n in tree(result.root) if n.kind == 'deferred_region']
    assert len(retained) == 1 and retained[0].reason == 'coordinate_branch_deferred'
    assert sum(o.site.kind == 'store' for o in result.operations) == 2
    assert result.root.kind == 'serial_loop'
    assert report['retained_regions'][0]['source_tree']['execution_condition']['coordinate_kinds'] == ['loop']


@needs_tilelang
def test_nested_pipeline_is_deferred_but_its_sibling_is_preserved():
    _, t = native(); k, j = t.Var('k', 'int32'), t.Var('j', 'int32')
    a = t.decl_buffer((1,), 'float32', scope='local')
    write = t.BufferStore(a, t.FloatImm('float32', 1), [0])
    outer = t.For(k, 0, 8, t.ForKind.SERIAL, t.For(j, 0, 4, t.ForKind.SERIAL, write),
                  annotations={'tl_pipelined_num_stages': t.IntImm('int32', 2)})
    result, _ = run(t.SeqStmt([outer, write]))
    assert result.root.children[0][1].reason == 'pipeline_body_not_normalized'
    assert result.root.children[1][1].kind == 'operation'
    assert [o.disposition for o in result.operations] == ['deferred', 'retained']
    deferred = {n.node_id for n in tree(result.root.children[0][1])}
    assert all(status == 'deferred' for _, _, target, status in result.source_mapping if target in deferred)


@needs_tilelang
def test_ws_is_recognized_before_role_conversion():
    from tilesight_for_tilelang.semantics.structure import WS_SCOPE_ATTRIBUTE
    tvm, t = native(); tx = t.Var('tx', 'int32'); a = t.decl_buffer((128,), 'float32', scope='shared')
    thread = t.IterVar(tvm.ir.Range(0, 128), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    stmt = t.AttrStmt(thread, 'thread_extent', 128,
        t.AttrStmt(t.IntImm('int32', 0), WS_SCOPE_ATTRIBUTE, 1,
            t.IfThenElse(tx < 64, t.BufferStore(a, t.FloatImm('float32', 1), [tx]),
                         t.Evaluate(a[tx]))))
    result, report = run(stmt)
    assert result.root.kind == 'sequence'  # physical thread binding is not a serial loop
    assert report['summary']['diagnostic_codes'] == {'ws_conversion_deferred': 1}
    assert all(o.issuer is not None for o in result.operations)
    assert not any(n.kind == 'pipeline_loop' for n in tree(result.root))
    assert report['ws_groups']


@needs_tilelang
def test_resolved_branch_exclusions_and_report_detachment():
    _, t = native(); a = t.decl_buffer((1,), 'float32')
    result, report = run(t.IfThenElse(t.IntImm('bool', 1),
        t.BufferStore(a, t.FloatImm('float32', 1), [0]), t.Evaluate(a[0])))
    assert report['excluded_sources']
    assert not any(n.kind == 'deferred_region' for n in tree(result.root))
    report['operations'].clear()
    assert execution_structure_report(result)['operations']


def test_entry_failure_and_bundle_still_name_new_stage(tmp_path):
    from tilesight_for_tilelang.api import profile_request
    from tilesight_for_tilelang.entry import KernelRequest
    from tilesight_for_tilelang.report import write_bundle
    profile = profile_request(KernelRequest('/missing/kernel.py', 'kernel'), stop_after='execution-structure')
    payload = profile.payload()
    assert payload['passes']['entry']['execution_status'] == 'failed'
    assert payload['passes']['execution-structure']['execution_status'] == 'not_run'
    assert payload['passes']['pipeline-analysis']['execution_status'] == 'not_run'
    bundle = write_bundle(profile, tmp_path)
    assert 'markdown' in bundle and 'perfetto' not in bundle
    assert 'P1 structural normalization' in bundle['markdown'].read_text()


@needs_tilelang
def test_public_entry_does_not_call_any_dependency_workload_or_backend(monkeypatch, tmp_path):
    from tilesight_for_tilelang import api
    from tilesight_for_tilelang.capture import Capture, DeviceFacts
    from tilesight_for_tilelang.semantics import dependency_pass, workload
    from tilesight_for_tilelang.report import write_bundle
    _, t = native(); a = t.decl_buffer((1,), 'float32'); prim = t.PrimFunc([], t.Evaluate(a[0]))
    monkeypatch.setattr(api, 'capture', lambda *a, **k: Capture(prim, DeviceFacts('test', (1,1,1), (128,1,1), 0, ()), 'sm_90a', (), ()))
    def forbidden(*a, **k):
        raise AssertionError('P1 ran a downstream stage')
    monkeypatch.setattr(api, 'translate', forbidden)
    monkeypatch.setattr(api.backend, 'load', forbidden)
    monkeypatch.setattr(dependency_pass, 'analyze_dependencies', forbidden)
    monkeypatch.setattr(workload, 'extract_operation_work', forbidden)
    result = api.profile_primfunc(prim, stop_after='execution-structure')
    assert result.status == 'complete'
    assert result.payload()['execution_structure']['summary']['execution_status'] == 'completed'
    assert result.estimate is None
    assert 'markdown' in write_bundle(result, tmp_path)


def test_scan_summary_distinguishes_execution_from_semantic_gaps():
    from tools.tileops_cases.run import coverage_summary
    rows = [dict(status='complete', passes={'execution-structure': {'execution_status': 'completed'}},
                 execution_structure={'coverage_status': value, 'diagnostic_codes': {}})
            for value in ('complete', 'limited')]
    rows.append(dict(status='refused', passes={'capture': {'execution_status': 'failed'}}))
    summary = coverage_summary(rows, 'execution-structure')
    assert summary['outcomes'] == {'execution_structure_complete': 1, 'execution_structure_limited': 1,
                                  'entry_or_capture_failed': 1}
