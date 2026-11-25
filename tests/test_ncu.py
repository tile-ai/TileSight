"""NCU contract: CSV import, units, request and observation validation (no GPU, no TileLang)."""

import copy
import json
import subprocess

import pytest

from conftest import FIXTURES
from tilesight_for_tilelang import ncu

REQUEST = {"schema_version": ncu.REQUEST_SCHEMA, "target": {"symbol": "main_kernel", "name_base": "function",
                                                            "launch_skip": 0},
           "device": {"uuid": "GPU-00000000-0000-0000-0000-000000000000"},
           "capture": {"cache_control": "none", "clock_control": "none", "replay_mode": "application", "warmup": 5,
                       "profile_from_start": "off"},
           "command": ["python", "driver.py"]}


def _long_csv(rows):
    lines = ['"ID","Process ID","Kernel Name","Context","Stream","Device","Metric Name","Metric Unit","Metric Value"']
    lines += ['"0","1","main_kernel","1","7","0","%s","%s","%s"' % row for row in rows]
    return "\n".join(lines) + "\n"


def test_long_csv_import_normalizes_units(tmp_path):
    path = tmp_path / "capture.csv"
    path.write_text(_long_csv([("gpu__time_duration.sum", "usecond", "37.888"),
                               ("dram__bytes_read.sum", "Mbyte", "134.23488"),
                               ("lts__t_sectors_op_read.sum", "sector", "6,294,211"),
                               ("sm__cycles_elapsed.avg.per_second", "cycle/nsecond", "1.768741"),
                               ("launch__grid_dim_x", "", "4096")]))
    observation = ncu.import_csv(path, REQUEST)
    assert observation["status"] == "partial"           # most registered metrics are absent here
    assert ncu.metric(observation, "duration_s") == pytest.approx(37.888e-6)
    assert ncu.metric(observation, "dram_read_bytes") == pytest.approx(134234880.0)
    assert ncu.metric(observation, "l2_read_sectors") == 6294211.0
    assert ncu.metric(observation, "sm_frequency_hz") == pytest.approx(1.768741e9)
    assert ncu.metric(observation, "grid_x") == 4096.0
    assert ncu.metric(observation, "dram_write_bytes") is None   # missing is never zero
    ncu.validate_observation(observation)


def test_wide_csv_and_unit_mismatch(tmp_path):
    path = tmp_path / "wide.csv"
    path.write_text('"ID","Process ID","Kernel Name","Context","Stream","Device","gpu__time_duration.sum","dram__bytes_read.sum"\n'
                    '"","","","","","","msecond","cycle"\n'
                    '"0","1","main_kernel","1","7","0","0.5","10"\n')
    observation = ncu.import_csv(path, REQUEST)
    assert ncu.metric(observation, "duration_s") == pytest.approx(0.5e-3)
    assert observation["metrics"]["dram_read_bytes"]["status"] == "invalid"


def test_csv_rejects_other_kernel_and_two_launches(tmp_path):
    path = tmp_path / "capture.csv"
    path.write_text(_long_csv([("gpu__time_duration.sum", "second", "1")]).replace("main_kernel", "other_kernel"))
    with pytest.raises(ValueError, match="differs from the requested"):
        ncu.import_csv(path, REQUEST)
    text = _long_csv([("gpu__time_duration.sum", "second", "1")])
    path.write_text(text + text.splitlines()[1].replace('"0","1"', '"1","1"', 1) + "\n")
    with pytest.raises(ValueError, match="one kernel launch"):
        ncu.import_csv(path, REQUEST)


@pytest.mark.parametrize("change", [
    lambda r: r["target"].update(symbol="regex:main.*"),
    lambda r: r["device"].update(uuid="0"),
    lambda r: r["capture"].update(replay_mode="range"),
    lambda r: r.update(command="python driver.py"),
    lambda r: r.update(metric_keys=["no_such_metric"]),
])
def test_request_validation(change):
    request = copy.deepcopy(REQUEST)
    change(request)
    with pytest.raises(ValueError):
        ncu.validate_request(request)


def test_recorded_observation_is_valid_and_tamper_evident():
    observation = json.loads((FIXTURES / "sum-h200nvl-observation.json").read_text())
    ncu.validate_observation(observation)
    observation["request"]["target"]["launch_skip"] = 1
    with pytest.raises(ValueError, match="digest"):
        ncu.validate_observation(observation)


def test_capture_profiles_preserve_request_and_explicit_keys():
    original = copy.deepcopy(REQUEST)
    request = ncu.capture_request(REQUEST)
    assert REQUEST == original
    assert request['metric_profile'] == 'joint'
    hardware = {k for k in request['metric_keys'] if ncu.BY_KEY[k].category != 'A'}
    assert hardware == {'duration_s', 'sm_frequency_hz', 'dram_read_bytes', 'dram_write_bytes',
                        'l2_read_sectors', 'l2_write_sectors', 'local_read_sectors', 'local_write_sectors'}
    assert set(ncu.capture_request(dict(REQUEST, metric_profile='full'))['metric_keys']) == set(ncu.BY_KEY)
    assert ncu.capture_request(dict(REQUEST, metric_keys=['duration_s']))['metric_keys'] == ['duration_s']
    with pytest.raises(ValueError, match='metric_profile'):
        ncu.capture_request(dict(REQUEST, metric_profile='typo'))


def test_requested_completeness_and_unrequested_diagnostics(tmp_path):
    path = tmp_path / 'capture.csv'
    path.write_text(_long_csv([('gpu__time_duration.sum', 'second', '1')]))
    req = dict(REQUEST, metric_keys=['duration_s'])
    obs = ncu.import_csv(path, req, available={'gpu__time_duration.sum'})
    assert obs['status'] == 'complete'
    assert obs['metrics']['ipc']['status'] == 'missing'
    assert obs['metrics']['ipc']['reason'] == 'not requested by metric_keys'
    req['metric_keys'].append('local_read_sectors')
    obs = ncu.import_csv(path, req, available={'gpu__time_duration.sum'})
    assert obs['status'] == 'partial'
    assert ncu.metric(obs, 'local_read_sectors') is None


def test_targeted_metric_query_cache_and_invalidation(tmp_path, monkeypatch):
    calls = []
    def run(argv, **kwargs):
        calls.append(argv)
        return subprocess.CompletedProcess(argv, 0, '"Metric name"\n"gpu__time_duration.sum"\n', '')
    monkeypatch.setattr(ncu, '_run', run)
    def query(**changes):
        opts = dict(requested=['duration_s'], version='2025.3', chip='gh100', cache_directory=tmp_path / 'cache')
        opts.update(changes)
        return ncu._available_metrics('ncu', tmp_path, {}, **opts)
    names, first = query()
    assert names == {'gpu__time_duration.sum'}
    assert not first['cache_hit']
    assert calls[0][-2:] == ['--chips', 'gh100']
    assert calls[0][calls[0].index('--metrics')+1] == 'gpu__time_duration'
    assert 'all' not in calls[0]
    assert query()[1]['cache_hit'] and len(calls) == 1
    query(version='2026'); query(chip='gb100'); query(requested=['dram_read_bytes'])
    assert len(calls) == 4
    query(chip=None); query(chip=None)
    assert len(calls) == 6  # never reuse a device query under a guessed chip


def test_query_failure_does_not_cache_empty_support(tmp_path, monkeypatch):
    monkeypatch.setattr(ncu, '_run', lambda argv, **kw: subprocess.CompletedProcess(argv, 1, '', 'Unknown Error'))
    with pytest.raises(RuntimeError, match='Unknown Error'):
        ncu._available_metrics('ncu', tmp_path, {}, requested=['duration_s'],
            version='2025.3', chip='gh100', cache_directory=tmp_path / 'cache')
    assert not list((tmp_path / 'cache').glob('*.json'))


def test_capture_uses_joint_profile_and_records_replay(tmp_path, monkeypatch):
    names = {ncu.BY_KEY[k].name for k in ncu.JOINT_METRIC_KEYS if ncu.BY_KEY[k].category != 'A'}
    def available(*args, **kw):
        (tmp_path / 'capture' / 'metric-query.csv').write_text('"Metric name"\n')
        return names, dict(cache_hit=False)
    monkeypatch.setattr(ncu, '_available_metrics', available)
    commands = []
    def run(argv, **kwargs):
        commands.append(argv)
        if '--version' in argv:
            text = '2025.3'
        elif '--export' in argv:
            (tmp_path / 'capture' / 'capture.ncu-rep').write_bytes(b'report')
            text = '==PROF== Application replay pass 1\n'
        else:
            units = {'count': '', 'hertz': 'cycle/second'}
            text = _long_csv([(ncu.BY_KEY[k].name, units.get(ncu.BY_KEY[k].unit, ncu.BY_KEY[k].unit), '1')
                              for k in ncu.JOINT_METRIC_KEYS])
        return subprocess.CompletedProcess(argv, 0, text, '')
    monkeypatch.setattr(ncu, '_run', run)
    obs = ncu.capture(REQUEST, tmp_path / 'capture')
    assert obs['status'] == 'complete'
    assert obs['provenance']['application_replay_passes'] == 1
    argv = next(c for c in commands if '--export' in c)
    assert set(argv[argv.index('--metrics')+1].split(',')) == names
    assert argv[argv.index('--launch-count')+1] == '1'
    assert argv[argv.index('--replay-mode')+1] == 'application'
