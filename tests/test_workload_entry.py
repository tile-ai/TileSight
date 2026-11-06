"""Workload is a standalone observed stage, not a request for latency."""
import json
from types import SimpleNamespace as NS
import pytest

from conftest import needs_tilelang, example_request
from tilesight_for_tilelang import api
from tilesight_for_tilelang.capture import Capture, DeviceFacts
from tilesight_for_tilelang.report import write_bundle
from tools.tileops_cases.run import coverage_summary, write_workload_ledger


def fake_capture(monkeypatch, prim):
    monkeypatch.setattr(api, 'capture', lambda *a, **kw:
        Capture(prim, DeviceFacts('test', (1, 1, 1), (128, 1, 1), 0, ()), 'sm_90a', (), ()))


@needs_tilelang
def test_workload_stop_preserves_limited_structure_and_never_calls_downstream(monkeypatch, tmp_path):
    from tilelang import tvm
    t = tvm.tirx
    n = t.Var('n', 'int32')
    handle = t.Var('input', 'handle')
    a = t.decl_buffer((n,), 'float32', name='input')
    prim = t.PrimFunc([handle], t.BufferStore(a, t.Add(a[0], a[0]), [0]), buffer_map={handle: a})
    fake_capture(monkeypatch, prim)
    def forbidden(*a, **kw):
        raise AssertionError('downstream invoked')
    monkeypatch.setattr(api, 'translate', forbidden)
    monkeypatch.setattr(api.backend, 'load', forbidden)
    monkeypatch.setattr(api, 'solve_residency', forbidden)
    profile = api.profile_primfunc(prim, stop_after='workload')
    payload = profile.payload()
    assert profile.status == 'complete' and profile.estimate is None
    assert payload['structure']['summary']['coverage_status'] == 'limited'
    assert payload['workload']['inherited_context']['input_issues']
    assert payload['workload']['summary']['coverage_status'] == 'complete'
    for stage in ('aggregation', 'semantics', 'dependencies', 'program', 'analysis'):
        assert payload['passes'][stage]['execution_status'] == 'not_run'
    assert payload['workload']['summary']['operation_count'] == 4
    # Returned payloads are detached snapshots.
    payload['workload']['summary']['coverage_status'] = 'changed'
    assert profile.payload()['workload']['summary']['coverage_status'] == 'complete'
    (tmp_path / 'report.json').write_text(json.dumps({'schema': api.SCHEMA}))
    (tmp_path / 'trace.perfetto.json').write_text('{}')
    (tmp_path / 'tables').mkdir()
    (tmp_path / 'tables' / 'ops.csv').write_text('old')
    (tmp_path / 'notes.txt').write_text('user file')
    bundle = write_bundle(profile, tmp_path)
    assert set(bundle) == {'json', 'html', 'markdown'}
    assert not (tmp_path / 'trace.perfetto.json').exists() and not (tmp_path / 'tables' / 'ops.csv').exists()
    assert (tmp_path / 'notes.txt').read_text() == 'user file'
    for suffix in ('md', 'html'):
        text = (tmp_path / ('report.' + suffix)).read_text(encoding='utf-8')
        assert 'per invocation' in text and 'Inherited context' in text and 'issuer_ref' in text


@needs_tilelang
def test_workload_exception_preserves_completed_structure(monkeypatch):
    from tilelang import tvm
    from tilesight_for_tilelang.semantics import workload
    prim = tvm.tirx.PrimFunc([], tvm.tirx.Evaluate(0))
    fake_capture(monkeypatch, prim)
    def fail(*a, **kw):
        raise RuntimeError('test extractor failure')
    monkeypatch.setattr(workload, 'extract_operation_work', fail)
    payload = api.profile_primfunc(prim, stop_after='workload').payload()
    assert payload['status'] == 'failed'
    assert payload['passes']['workload']['execution_status'] == 'failed'
    assert payload['passes']['structure']['execution_status'] == 'completed'
    assert payload['structure']['summary']['execution_status'] == 'completed'
    assert payload['workload'] is None
    assert payload['refusal']['code'] == 'WORKLOAD_STAGE_ERROR'


@needs_tilelang
def test_workload_import_failure_is_not_a_structure_failure(monkeypatch):
    import builtins
    from tilelang import tvm
    prim = tvm.tirx.PrimFunc([], tvm.tirx.Evaluate(0))
    fake_capture(monkeypatch, prim)
    original = builtins.__import__
    def importing(name, *a, **kw):
        if name.endswith('semantics.workload'):
            raise ImportError('test stage setup failure')
        return original(name, *a, **kw)
    monkeypatch.setattr(builtins, '__import__', importing)
    payload = api.profile_primfunc(prim, stop_after='workload').payload()
    assert payload['passes']['structure']['execution_status'] == 'completed'
    assert payload['structure']['summary']['execution_status'] == 'completed'
    assert payload['passes']['workload']['execution_status'] == 'failed'


@needs_tilelang
def test_empty_workload_and_structure_failure_are_distinct(monkeypatch):
    from tilelang import tvm
    from tilesight_for_tilelang.semantics import structure_pass
    prim = tvm.tirx.PrimFunc([], tvm.tirx.Evaluate(0))
    fake_capture(monkeypatch, prim)
    payload = api.profile_primfunc(prim, stop_after='workload').payload()
    assert payload['workload']['summary']['operation_count'] == 0
    assert payload['passes']['workload']['execution_status'] == 'completed'
    def fail(*a, **kw):
        raise RuntimeError('test structure failure')
    monkeypatch.setattr(structure_pass, 'normalize_structure', fail)
    failed = api.profile_primfunc(prim, stop_after='workload').payload()
    assert failed['passes']['structure']['execution_status'] == 'failed'
    assert failed['passes']['workload']['execution_status'] == 'not_run'
    assert failed['structure']['raw_tree'] and failed['workload'] is None


def test_workload_entry_failure_never_becomes_zero_work():
    payload = api.profile_request(api.KernelRequest('/missing/kernel.py', 'kernel'), stop_after='workload').payload()
    assert payload['passes']['entry']['execution_status'] == 'failed'
    assert payload['passes']['workload']['execution_status'] == 'not_run'
    assert payload['workload'] is None


def test_main_cli_accepts_workload_without_estimate(tmp_path, monkeypatch, capsys):
    from tilesight_for_tilelang import cli
    calls = []
    def profile(*a, **kw):
        calls.append(kw)
        return api.Profile('complete', {}, stop_after='workload',
            workload_report={'summary': {'coverage_status': 'limited'}},
            stage_results={'workload': {'execution_status': 'completed'}})
    monkeypatch.setattr(cli, 'profile_source_file', profile)
    args = ['file.py:kernel', '--target', 'sm_90a', '--stop-after', 'workload',
            '--output', str(tmp_path/'report.json')]
    assert cli.main(args) == 0 and calls[0]['stop_after'] == 'workload'
    assert 'workload completed: limited' in capsys.readouterr().out
    with pytest.raises(SystemExit):
        cli.main(args + ['--observation', 'observation.json'])


def test_workload_ledger_classifies_execution_separately_from_coverage(tmp_path):
    rows = []
    for coverage in ('complete', 'limited'):
        rows.append(dict(case_id=coverage, op='Op', status='complete',
            passes={'workload': {'execution_status': 'completed'}},
            workload={'coverage_status': coverage, 'diagnostic_codes': {'local_gap': 1} if coverage == 'limited' else {}},
            structure={'coverage_status': 'limited', 'issues': [{'reason': 'context_gap'}]}))
    for stage in ('entry', 'capture', 'structure', 'workload'):
        rows.append(dict(case_id=stage, op='Op', status='failed', passes={stage: {'execution_status': 'failed'}}))
    rows += [dict(case_id=s, op='Op', status='failed', stage=s) for s in ('timeout', 'worker')]
    rows[0].update(report_status='failed', status='failed')
    summary = coverage_summary(rows, 'workload')
    assert summary['outcomes'] == dict(workload_complete=1, workload_limited=1, entry_or_capture_failed=2,
                                     structure_failed=1, workload_failed=1, timeout=1, worker_or_stage_unknown=1)
    assert summary['report_failures'] == 1
    assert summary['inherited_context_reasons'] == {'context_gap': 2}
    assert 'context_gap' not in summary['local_or_execution_reasons']
    assert 'no_latency' not in summary['outcomes']
    write_workload_ledger(rows, tmp_path/'coverage.md', summary)
    assert 'no aggregate work or latency' in (tmp_path/'coverage.md').read_text()


def test_workload_options_reach_background_and_isolated_worker(tmp_path, monkeypatch):
    from tools.tileops_cases import background, run
    monkeypatch.setattr(background, 'provenance', lambda _: {})
    calls = []
    monkeypatch.setattr(background.subprocess, 'Popen', lambda cmd, **kw: calls.append(cmd) or NS(pid=1))
    background.start(NS(output=tmp_path/'scan', jobs=1, timeout=30, tilesight_source_root=None,
                        case=['abs-regcopy-bf16-67108864'], stop_after='workload'))
    assert calls[0][calls[0].index('--stop-after')+1] == 'workload'
    def execute(cmd, **kw):
        calls.append(cmd)
        out = tmp_path/'case'/'result.json'
        out.write_text(json.dumps({'status': 'complete', 'attempt': cmd[cmd.index('--attempt')+1],
                                   'analysis_scope': 'workload'}))
    monkeypatch.setattr(run.subprocess, 'run', execute)
    result = run.run_isolated('example', tmp_path/'case', None, 30, 'workload')
    assert result['analysis_scope'] == 'workload' and calls[-1][-2:] == ['--stop-after', 'workload']


def test_single_case_stdout_and_csv_preserve_workload_and_inherited_findings(tmp_path, monkeypatch, capsys):
    import csv
    from tools.tileops_cases import run
    row = dict(case_id='sample', op='SampleOp', kernel='kernel', status='complete', analysis_scope='workload',
               workload={'coverage_status': 'limited', 'diagnostic_codes': {'local_gap': 1}},
               structure={'coverage_status': 'limited', 'issues': [{'reason': 'context_gap'}]},
               input_issues=[{'code': 'UNBOUND_SYMBOL', 'message': 'missing size'}], report_status='completed')
    monkeypatch.setattr(run, 'run_isolated', lambda *a, **kw: row)
    assert run.main(['model', '--case', 'sample', '--stop-after', 'workload', '--output', str(tmp_path)]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed['workload'] == row['workload'] and printed['analysis_scope'] == 'workload'
    assert printed['report_status'] == 'completed'
    run.write_csv([row], tmp_path/'coverage.csv')
    with (tmp_path/'coverage.csv').open(newline='', encoding='utf-8') as stream:
        saved = next(csv.DictReader(stream))
    assert json.loads(saved['workload_diagnostics']) == {'local_gap': 1}
    assert json.loads(saved['inherited_context_findings']) == {
        'structure_issues': row['structure']['issues'], 'input_issues': row['input_issues']}


def test_workload_report_failure_keeps_analysis_summary(tmp_path, monkeypatch):
    from tools.tileops_cases import run
    from tilesight_for_tilelang import report
    p = api.Profile('complete', {}, stop_after='workload',
        structure_report={'summary': {'coverage_status': 'limited', 'issues': []}},
        workload_report={'summary': {'coverage_status': 'complete', 'diagnostic_codes': {}}},
        stage_results={'structure': {'execution_status': 'completed'}, 'workload': {'execution_status': 'completed'}})
    monkeypatch.setattr(run, 'find_case', lambda *args: ({}, {}))
    monkeypatch.setattr(run, 'build_source', lambda *args: (None, NS(script=lambda: 'tir')))
    monkeypatch.setattr(run, 'identity', lambda *a: {})
    monkeypatch.setattr(run, 'profile_case', lambda *a, **kw: p)
    def fail(*a, **kw):
        raise OSError('test output failure')
    monkeypatch.setattr(report, 'write_bundle', fail)
    assert run.model_worker(NS(case='example', output=tmp_path, stop_after='workload', tilesight_source_root=None)) == 2
    row = json.loads((tmp_path/'result.json').read_text())
    assert row['analysis_status'] == 'complete' and row['report_status'] == 'failed'
    assert coverage_summary([row], 'workload')['outcomes'] == {'workload_complete': 1}


@needs_tilelang
@pytest.mark.parametrize('name', ['gemm', 'gqa', 'gelu', 'sum'])
def test_primary_workload_public_entry(name, monkeypatch, tmp_path):
    def forbidden(*a, **kw):
        raise AssertionError('public workload entry invoked model path')
    monkeypatch.setattr(api, 'translate', forbidden)
    monkeypatch.setattr(api.backend, 'load', forbidden)
    profile = api.profile_request(example_request(name), stop_after='workload')
    payload = profile.payload()
    assert profile.status == 'complete', payload['refusal']
    assert payload['passes']['workload']['execution_status'] == 'completed'
    assert payload['workload']['operations']
    assert profile.estimate is None and profile.program is None
    assert set(write_bundle(profile, tmp_path)) == {'json', 'html', 'markdown'}
