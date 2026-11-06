"""One request path can intentionally finish at P0 without model admission."""
import json
from pathlib import Path

import pytest

from conftest import needs_tilelang
from tilesight_for_tilelang import api
from tilesight_for_tilelang.capture import Capture, DeviceFacts
from tilesight_for_tilelang.entry import KernelRequest
from tilesight_for_tilelang.errors import Refusal
from tools.tileops_cases.run import coverage_summary


def test_structure_ledger_does_not_count_intentional_stops_as_missing_latency():
    rows = [dict(status='complete', passes={'structure': {'execution_status': 'completed'}},
                 structure={'coverage_status': c, 'issues': [], 'missing_sources': []})
            for c in ('complete', 'limited')]
    rows += [dict(status='refused', refusal={'code': 'CAPTURE_FAILURE'},
                  passes={'capture': {'execution_status': 'failed'}})]
    summary = coverage_summary(rows, 'structure')
    assert summary['outcomes'] == {'structure_complete': 1, 'structure_limited': 1, 'entry_or_capture_failed': 1}
    assert 'no_latency' not in summary['outcomes']


def test_entry_failure_still_has_stage_record():
    profile = api.profile_request(KernelRequest('/missing/source.py', 'kernel'), stop_after='structure')
    payload = profile.payload()
    assert payload['analysis_scope'] == 'structure'
    assert payload['passes']['entry']['execution_status'] == 'failed'
    assert payload['passes']['capture']['execution_status'] == 'not_run'
    assert payload['passes']['structure']['execution_status'] == 'not_run'


@needs_tilelang
def test_structure_entry_stops_before_every_downstream_and_hydrates_shapes(monkeypatch, tmp_path):
    from tilelang import tvm
    from tilesight_for_tilelang.report import write_bundle
    from tilesight_for_tilelang.semantics import structure_pass
    from tilesight_for_tilelang.semantics import analyze as semantic_analysis
    from tilesight_for_tilelang.semantics.dependencies import recursive
    t = tvm.tirx
    n, k, handle = t.Var('n', 'int32'), t.Var('k', 'int32'), t.Var('input', 'handle')
    buffer = t.decl_buffer((n,), 'float32', name='input')
    prim = t.PrimFunc([handle], t.For(k, 0, n, t.ForKind.SERIAL, t.Evaluate(k)), buffer_map={handle: buffer})
    def capture(*a, **kw):
        return Capture(prim, DeviceFacts('test', (1,1,1), (128,1,1), 0, ()), 'sm_90a', (), ())
    monkeypatch.setattr(api, 'capture', capture)
    def forbidden(*args, **kwargs):
        raise AssertionError('P0 invoked model code')
    monkeypatch.setattr(api, 'translate', forbidden)
    monkeypatch.setattr(recursive, 'interpret', forbidden)
    monkeypatch.setattr(semantic_analysis, '_Walker', forbidden)
    monkeypatch.setattr(api.backend, 'load', forbidden)
    monkeypatch.setattr(api, 'solve_residency', forbidden)
    profile = api.profile_primfunc(prim, bindings={'n': 7}, stop_after='structure')
    payload = profile.payload()
    assert profile.status == 'complete' and profile.estimate is None
    assert payload['structure']['summary']['coverage_status'] == 'complete'
    assert payload['structure']['schema_version'] == 10
    assert payload['structure']['summary']['issuers']['binding_count'] > 0
    assert payload['structure']['issuers']['scopes'][0]['kind'] == 'cta_default'
    assert payload['structure']['input_bindings'] == {'n': 7}
    for stage in ('entry', 'capture', 'structure'):
        assert payload['passes'][stage]['execution_status'] == 'completed'
    for stage in ('semantics', 'dependencies', 'program', 'analysis'):
        assert payload['passes'][stage] == {'execution_status':'not_run', 'reason':'requested_stage_stop'}
    assert payload['source_coverage']['source_semantics_complete'] is None
    # A prior owned full report must not leave its execution trace/tables here.
    (tmp_path / 'report.json').write_text(json.dumps({'schema': api.SCHEMA}))
    (tmp_path / 'trace.perfetto.json').write_text('{}')
    (tmp_path / 'tables').mkdir()
    (tmp_path / 'tables' / 'ops.csv').write_text('stale')
    bundle = write_bundle(profile, tmp_path)
    assert 'markdown' in bundle and 'perfetto' not in bundle
    assert not (tmp_path / 'trace.perfetto.json').exists()
    assert not (tmp_path / 'tables' / 'ops.csv').exists()
    assert 'latency were not analyzed' in (tmp_path / 'report.md').read_text()
    # Missing input is retained rather than filled with a guessed count.
    limited = api.profile_primfunc(prim, stop_after='structure').payload()
    assert limited['structure']['summary']['coverage_status'] == 'limited'
    assert limited['structure']['input_issues'][0]['code'] == 'UNBOUND_SYMBOL'
    assert limited['passes']['structure']['execution_status'] == 'completed'
    # A failed context normalizer still publishes the earlier raw-tree artifact.
    monkeypatch.setattr(structure_pass, 'normalize_structure', forbidden)
    failed = api.profile_primfunc(prim, stop_after='structure').payload()
    assert failed['status'] == 'failed'
    assert failed['structure']['raw_tree']['kind'] == 'loop'
    assert failed['structure']['schema_version'] == 10
    assert failed['passes']['structure']['execution_status'] == 'failed'


@needs_tilelang
def test_shared_hydration_keeps_strict_default_and_explicit_tensor_inputs():
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.context import input_context
    t = tvm.tirx
    n, handle = t.Var('n', 'int32'), t.Var('flags', 'handle')
    buffer = t.decl_buffer((n,), 'int32', name='flags')
    prim = t.PrimFunc([handle], t.Evaluate(0), buffer_map={handle: buffer})
    with pytest.raises(Refusal, match='bind the shape'):
        input_context(prim, {})
    ctx, records, issues = input_context(prim, {'n': 2, 'flags': [1, 0]})
    assert not issues and ctx.contents[buffer.data] == ((2,), (1, 0))
    assert int(ctx.subst(t.BufferLoad(buffer, [1]))) == 0
    with pytest.raises(Refusal, match='contents of flags'):
        input_context(prim, {'n': 2, 'flags': [1]})
    ctx, _, issues = input_context(prim, {'n': 2, 'flags': [1]}, require_complete=False)
    assert issues and buffer.data not in ctx.contents


def test_background_structure_option_reaches_detached_worker(tmp_path, monkeypatch):
    from types import SimpleNamespace as NS
    from tools.tileops_cases import background
    monkeypatch.setattr(background, 'provenance', lambda _: {})
    calls = []
    monkeypatch.setattr(background.subprocess, 'Popen', lambda cmd, **kw: calls.append(cmd) or NS(pid=1))
    args = NS(output=tmp_path/'run', jobs=1, timeout=30, tilesight_source_root=None,
              case=['abs-regcopy-bf16-67108864'], stop_after='structure')
    background.start(args)
    assert calls[0][calls[0].index('--stop-after')+1] == 'structure'


def test_isolated_scan_structure_option_reaches_case_worker(tmp_path, monkeypatch):
    from tools.tileops_cases import run
    calls = []
    def subprocess_run(cmd, **kw):
        calls.append(cmd)
        (tmp_path/'result.json').write_text(json.dumps({'status':'complete', 'analysis_scope':'structure',
            'attempt':cmd[cmd.index('--attempt')+1]}))
    monkeypatch.setattr(run.subprocess, 'run', subprocess_run)
    result = run.run_isolated('example', tmp_path, None, 30, 'structure')
    assert result['analysis_scope'] == 'structure'
    assert calls[0][-2:] == ['--stop-after','structure']


def test_crashed_worker_cannot_reuse_previous_complete_result(tmp_path, monkeypatch):
    from tools.tileops_cases import run
    (tmp_path/'result.json').write_text(json.dumps({'status':'complete', 'attempt':'old'}))
    monkeypatch.setattr(run.subprocess, 'run', lambda *a, **kw: None)
    result = run.run_isolated('example', tmp_path, None, 30, 'structure')
    assert result['status'] == 'failed' and result['error']['type'] == 'StaleWorkerResult'


def test_structure_payload_is_an_independent_snapshot():
    profile = api.Profile('complete', {}, stop_after='structure',
        structure_report={'summary': {'coverage_status': 'limited'}},
        stage_results={'structure': {'execution_status': 'completed'}})
    payload = profile.payload()
    payload['structure']['summary']['coverage_status'] = 'complete'
    payload['passes']['structure']['execution_status'] = 'failed'
    again = profile.payload()
    assert again['structure']['summary']['coverage_status'] == 'limited'
    assert again['passes']['structure']['execution_status'] == 'completed'


def test_report_failure_retains_completed_structure_facts(tmp_path, monkeypatch):
    from types import SimpleNamespace as NS
    from tools.tileops_cases import run
    from tilesight_for_tilelang import report
    profile = api.Profile('complete', {}, stop_after='structure',
        structure_report={'summary': {'coverage_status': 'limited', 'issues': []}},
        stage_results={'structure': {'execution_status': 'completed'}})
    monkeypatch.setattr(run, 'find_case', lambda *args: ({}, {}))
    monkeypatch.setattr(run, 'build_source', lambda *args: (None, NS(script=lambda: 'tir')))
    monkeypatch.setattr(run, 'identity', lambda *a: {})
    monkeypatch.setattr(run, 'profile_case', lambda *a, **kw: profile)
    def fail_output(*a, **kw):
        raise OSError('test output failure')
    monkeypatch.setattr(report, 'write_bundle', fail_output)
    args = NS(case='example', output=tmp_path, stop_after='structure', tilesight_source_root=None)
    assert run.model_worker(args) == 2
    result = json.loads((tmp_path/'result.json').read_text())
    assert result['report_status'] == 'failed' and result['analysis_status'] == 'complete'
    assert result['passes']['structure']['execution_status'] == 'completed'
    summary = run.coverage_summary([result], 'structure')
    assert summary['outcomes'] == {'structure_limited': 1}
    assert summary['report_failures'] == 1


def test_unobserved_worker_stage_is_not_attributed_to_capture(tmp_path):
    from tools.tileops_cases.run import write_structure_ledger
    rows = [dict(case_id=stage, op='Example', status='failed', stage=stage)
            for stage in ('timeout', 'worker', 'build')]
    summary = coverage_summary(rows, 'structure')
    assert summary['outcomes'] == {'execution_stage_unknown': 2, 'entry_or_capture_failed': 1}
    write_structure_ledger(rows, tmp_path/'coverage.md', summary)
    assert '| timeout | not_observed | not_observed | not_observed |' in (tmp_path/'coverage.md').read_text()
