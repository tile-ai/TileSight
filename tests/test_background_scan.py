import json
from types import SimpleNamespace as NS

import pytest

from tools.tileops_cases import background, core, run


def args(path, **changes):
    return NS(output=path, jobs=1, timeout=20, case=None, tilesight_source_root=None, **changes)


def test_scan_checkpoints_keep_qualified_estimates_and_worker_failures(tmp_path, monkeypatch):
    cases = [{'id': n, 'op': 'SampleOp', 'kernel': {'symbol': n}} for n in ('good', 'gap', 'crash')]
    monkeypatch.setattr(run, 'load_suite', lambda root: ({'cases': cases}, {}))
    def isolated(case_id, *unused):
        if case_id == 'crash': raise RuntimeError('worker startup failed')
        return {'case_id': case_id, 'status': 'complete', 'estimate_us': 1.0,
                'source_coverage': {'source_semantics_complete': case_id == 'good', 'limitations': []}}
    monkeypatch.setattr(run, 'run_isolated', isolated)
    states, write = [], run.write_json
    def observe(path, value):
        if path.name == 'coverage.json': states.append((value['state'], value['summary']['cases']))
        write(path, value)
    monkeypatch.setattr(run, 'write_json', observe)
    assert run.coverage(args(tmp_path)) == 0
    assert states == [('running', 0), ('running', 1), ('running', 2), ('running', 3), ('finished', 3)]
    result = json.loads((tmp_path / 'coverage.json').read_text())
    assert result['total_cases'] == 3
    assert result['summary']['outcomes'] == {'latency_complete_semantics': 1, 'latency_with_gaps': 1, 'no_latency': 1}
    assert json.loads((tmp_path / 'crash/result.json').read_text())['error']['type'] == 'RuntimeError'


def test_scan_forwards_explicit_staged_route(tmp_path, monkeypatch):
    cases = [{'id': 'plain', 'op': 'SampleOp', 'kernel': {'symbol': 'Kernel'}}]
    monkeypatch.setattr(run, 'load_suite', lambda root: ({'cases': cases}, {}))
    observed = []
    def isolated(case_id, output, source, timeout, stop_after, loop_mode, model_route, suite_name):
        assert suite_name == 'baseline'
        observed.append((case_id, stop_after, loop_mode, model_route))
        return {'case_id': case_id, 'status': 'complete', 'estimate_us': 1.0,
                'model_route': model_route, 'staged': {'scope_kind': 'non_ws', 'ws_scope_count': 0,
                                                       'requirement_count': 0, 'source_finding_count': 0},
                'source_coverage': {'source_semantics_complete': True, 'limitations': []}}
    monkeypatch.setattr(run, 'run_isolated', isolated)
    config = args(tmp_path)
    config.model_route = 'staged'
    assert run.coverage(config) == 0
    assert observed == [('plain', None, None, 'staged')]
    report = json.loads((tmp_path / 'coverage.json').read_text())
    assert report['model_route'] == 'staged'
    assert report['summary']['outcomes'] == {'latency_complete_semantics': 1}
    assert report['summary']['staged']['scope_kinds'] == {'non_ws': 1}


@pytest.mark.parametrize('deferred', sorted(run.DEFERRED_FULL_SCAN_CASES))
def test_full_scan_defers_scalability_cases_but_explicit_audit_can_run_them(
        tmp_path, monkeypatch, deferred):
    cases = [{'id': name, 'op': 'SampleOp', 'kernel': {'symbol': name}}
             for name in ('ordinary', deferred)]
    monkeypatch.setattr(run, 'load_suite', lambda root: ({'cases': cases}, {}))
    observed = []
    monkeypatch.setattr(run, 'run_isolated', lambda case_id, *unused: (
        observed.append(case_id) or {'case_id': case_id, 'status': 'complete', 'estimate_us': 1.0,
                                     'source_coverage': {'source_semantics_complete': True}}))

    assert run.coverage(args(tmp_path / 'full')) == 0
    report = json.loads((tmp_path / 'full/coverage.json').read_text())
    assert observed == ['ordinary']
    assert report['catalog_cases'] == 2
    assert report['total_cases'] == 1
    assert report['deferred_cases'] == [deferred]

    observed.clear()
    focused = args(tmp_path / 'focused')
    focused.case = [deferred]
    assert run.coverage(focused) == 0
    assert observed == [deferred]


def test_staged_summary_attributes_partial_to_requirements():
    result = run.coverage_summary([
        {'status': 'partial', 'stage': 'done', 'model_route': 'staged',
         'staged': {'scope_kind': 'non_ws', 'requirement_count': 2,
                    'operation_finding_count': 1, 'source_finding_count': 0},
         'source_coverage': {'source_semantics_complete': False}},
    ])
    assert result['staged']['failure_stages'] == {'requirements': 1}
    assert result['staged']['operation_finding_cases'] == 1
    assert result['staged']['operation_finding_count'] == 1


def test_staged_worker_keeps_route_on_early_case_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(run, 'find_case', lambda *unused: (_ for _ in ()).throw(RuntimeError('early')))
    config = NS(case='broken', output=tmp_path, attempt='attempt', model_route='staged',
                stop_after=None, pipeline_inner_loop_mode=None, tilesight_source_root=None)
    assert run.model_worker(config) == 2
    result = json.loads((tmp_path / 'result.json').read_text())
    assert result['model_route'] == 'staged'
    assert result['stage'] == 'case'


def test_unknown_selection_does_not_report_empty_success(tmp_path, monkeypatch):
    monkeypatch.setattr(run, 'load_suite', lambda root: ({'cases': []}, {}))
    with pytest.raises(ValueError, match='unknown or empty'):
        run.coverage(args(tmp_path))


def test_start_is_detached_unique_and_does_not_overwrite_fast_completion(tmp_path, monkeypatch):
    output = tmp_path / 'new'
    monkeypatch.setattr(background, 'provenance', lambda _: {'test': True})
    calls = []
    def spawn(command, **kwargs):
        calls.append((command, kwargs))
        assert kwargs['env']['CUDA_VISIBLE_DEVICES'] == ''
        assert kwargs.get('start_new_session') or kwargs.get('creationflags')
        run.write_json(output / 'state.json', {'state': 'finished', 'exit_code': 0})
        return NS(pid=123)
    monkeypatch.setattr(background.subprocess, 'Popen', spawn)
    config = args(output)
    config.case = ['abs-regcopy-bf16-67108864']
    assert background.start(config) == 0
    assert json.loads((output / 'state.json').read_text())['state'] == 'finished'
    assert json.loads((output / 'launch.json').read_text())['pid'] == 123
    assert calls[0][0][-2:] == ['--case', config.case[0]]
    assert calls[0][0][calls[0][0].index('--model-route') + 1] == 'legacy'
    with pytest.raises(FileExistsError): background.start(config)


def test_worker_failure_has_terminal_state_and_status_is_read_only(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(background, 'coverage', lambda _: (_ for _ in ()).throw(RuntimeError('missing environment')))
    assert background.worker(args(tmp_path)) == 1
    before = (tmp_path / 'state.json').read_bytes()
    capsys.readouterr()
    assert background.main(['status', '--output', str(tmp_path)]) == 0
    state = json.loads(capsys.readouterr().out)
    assert state['state'] == 'failed' and state['exit_code'] == 1
    assert (tmp_path / 'state.json').read_bytes() == before


def test_case_identity_allows_a_content_hashed_non_git_overlay(monkeypatch):
    monkeypatch.setattr(core.subprocess, 'run', lambda *args, **kwargs: NS(
        returncode=128, stdout='', stderr='not a git repository'))
    assert core.adapter_revision() is None
