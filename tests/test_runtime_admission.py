import json
import subprocess
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from tilesight_for_tilelang.runtime import admission


def test_initialization_finishes_before_work_and_holds_no_probe_tensor(tmp_path, monkeypatch):
    calls = []
    class Probe:
        def __del__(self):
            calls.append('free')
    def empty(*a, **kw):
        calls.append('allocate')
        return Probe()
    torch = NS(empty=empty, uint8='uint8', cuda=NS(
        synchronize=lambda: calls.append('sync'), empty_cache=lambda: calls.append('release_cached_memory')))
    monkeypatch.setenv('TILESIGHT_ADMISSION_TOKEN', 'current')
    path = tmp_path/'state.json'
    admission.initialize_cuda(torch, path)
    assert calls == ['allocate', 'sync', 'free', 'release_cached_memory']
    assert json.loads(path.read_text())['status'] == 'ready'
    assert json.loads(path.read_text())['token'] == 'current'


@pytest.mark.parametrize('message,state', [('CUDA device(s) busy or unavailable', 'busy'),
                                           ('CUDA out of memory', 'failed'), ('illegal memory access', 'failed')])
def test_only_initialization_unavailable_is_retryable(tmp_path, message, state):
    def fail(*a, **kw):
        raise RuntimeError(message)
    path = tmp_path/'state.json'
    with pytest.raises(RuntimeError):
        admission.initialize_cuda(NS(empty=fail, uint8='uint8'), path)
    assert json.loads(path.read_text())['status'] == state


def setup_request(tmp_path):
    return dict(device={'uuid': 'GPU-test'}, gpu_admission=dict(
        wait_seconds=30, poll_seconds=.001, status_path=str(tmp_path/'status.json')))


def test_busy_retry_preserves_attempts_and_uses_fresh_token(tmp_path, monkeypatch):
    monkeypatch.setattr(admission.tempfile, 'gettempdir', lambda: str(tmp_path))
    req, tokens, provenance = setup_request(tmp_path), [], {}
    def run(command, *, env, timeout):
        tokens.append(env['TILESIGHT_ADMISSION_TOKEN'])
        state = dict(token=tokens[-1], phase='cuda_initialization', status='busy' if len(tokens)==1 else 'ready')
        Path(req['gpu_admission']['status_path']).write_text(json.dumps(state))
        code = 1 if len(tokens)==1 else 0
        return subprocess.CompletedProcess(command, code, 'output', 'busy' if code else '')
    result, report, command = admission.collect(run, ['ncu', '--export', 'capture'], request=req,
        directory=tmp_path, env={}, timeout=20, provenance=provenance)
    assert result.returncode == 0 and len(set(tokens)) == 2
    assert report == tmp_path/'attempt-002/capture.ncu-rep'
    assert (tmp_path/'attempt-001/capture.stderr').read_text() == 'busy'
    assert provenance['gpu_admission']['status'] == 'collected'
    assert len(provenance['gpu_admission']['attempts']) == 2


@pytest.mark.parametrize('state', ['ready', 'failed', 'stale_busy'])
def test_runtime_errors_and_stale_receipts_are_not_retried(tmp_path, monkeypatch, state):
    monkeypatch.setattr(admission.tempfile, 'gettempdir', lambda: str(tmp_path))
    req, calls = setup_request(tmp_path), []
    def run(command, *, env, timeout):
        calls.append(command)
        Path(req['gpu_admission']['status_path']).write_text(json.dumps(dict(
            token='stale' if state=='stale_busy' else env['TILESIGHT_ADMISSION_TOKEN'],
            phase='cuda_initialization', status='busy' if state=='stale_busy' else state)))
        return subprocess.CompletedProcess(command, 1, '', 'runtime failure')
    result, _, _ = admission.collect(run, ['ncu','--export','capture'], request=req,
        directory=tmp_path, env={}, timeout=20, provenance={})
    assert result.returncode == 1 and len(calls) == 1


def test_busy_timeout_is_bounded_and_releases_lock(tmp_path, monkeypatch):
    monkeypatch.setattr(admission.tempfile, 'gettempdir', lambda: str(tmp_path))
    now = [0]
    monkeypatch.setattr(admission.time, 'monotonic', lambda: now[0])
    req, provenance = setup_request(tmp_path), {}
    def run(command, *, env, timeout):
        now[0] = 31
        Path(req['gpu_admission']['status_path']).write_text(json.dumps(dict(
            token=env['TILESIGHT_ADMISSION_TOKEN'], phase='cuda_initialization', status='busy')))
        return subprocess.CompletedProcess(command, 1, '', 'unavailable')
    with pytest.raises(admission.AdmissionTimeout):
        admission.collect(run, ['ncu','--export','capture'], request=req,
            directory=tmp_path, env={}, timeout=20, provenance=provenance)
    assert provenance['gpu_admission']['status'] == 'timeout'
    with admission.gpu_lock('GPU-test', 40, .001):
        pass
