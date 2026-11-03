import json
from types import SimpleNamespace as NS

import pytest

from tools.tileops_cases import background, core, run


def args(path, **changes):
    return NS(output=path, jobs=1, timeout=20, case=None, tilesight_source_root=None, **changes)


def test_scan_checkpoints_keep_qualified_estimates_and_worker_failures(tmp_path, monkeypatch):
    cases = [{'id': n, 'op': 'SampleOp', 'kernel': {'symbol': n}} for n in ('good', 'gap', 'crash')]
    monkeypatch.setattr(run, 'load_suite', lambda: ({'cases': cases}, {}))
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


def test_unknown_selection_does_not_report_empty_success(tmp_path, monkeypatch):
    monkeypatch.setattr(run, 'load_suite', lambda: ({'cases': []}, {}))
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
