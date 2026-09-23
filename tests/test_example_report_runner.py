"""The example wrapper must keep model and measured paths explicitly separate."""

import importlib.util
import ast
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("example_report_runner", ROOT / "examples/run.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def test_four_cases_reuse_the_model_parameters():
    assert set(runner.cases()) == {"gemm", "gqa", "sum", "gelu"}
    defaults = runner.read(runner.ROOT / "runtime_config.json")
    assert set(defaults["cases"]) == set(runner.cases())
    for name, (factory, specialization) in runner.cases().items():
        config = runner.runtime_config(name, "/tilesight", "GPU-example")
        entry = config["cases"][0]["entry"]
        assert entry["factory_args"] == runner.read(runner.ROOT / "configs" / factory)
        assert entry["specialization"] == (runner.read(runner.ROOT / "configs" / specialization) if specialization else {})
        assert Path(entry["file"]).is_file()
    assert defaults["capture"] == dict(cache_control="none", clock_control="none",
                                       replay_mode="application", warmup=5, profile_from_start="off")


def test_registered_compile_options_match_example_decorators():
    defaults = runner.read(runner.ROOT / "runtime_config.json")
    for name in runner.cases():
        tree = ast.parse((runner.ROOT / "kernels" / (name + ".py")).read_text(encoding="utf-8"))
        values = {target.id: node.value for node in ast.walk(tree) if isinstance(node, ast.Assign)
                  for target in node.targets if isinstance(target, ast.Name)}
        decorators = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
                      and isinstance(node.func, ast.Attribute) and node.func.attr == "jit"]
        assert len(decorators) == 1
        actual = {}
        for keyword in decorators[0].keywords:
            if keyword.arg not in {"pass_configs", "compile_flags"}:
                continue
            expression = values[keyword.value.id] if isinstance(keyword.value, ast.Name) else keyword.value
            if keyword.arg == "pass_configs":
                actual[keyword.arg] = {(key.value if isinstance(key, ast.Constant) else
                    {"TL_ENABLE_FAST_MATH": "tl.enable_fast_math",
                     "TL_DISABLE_THREAD_STORAGE_SYNC": "tl.disable_thread_storage_sync"}[key.attr]): ast.literal_eval(value)
                    for key, value in zip(expression.keys, expression.values)}
            else:
                actual[keyword.arg] = ast.literal_eval(expression)
        assert defaults["cases"][name]["runtime_compile_options"] == actual


@pytest.mark.parametrize("mode,no_joint", [("runtime", True), ("joint", False)])
def test_runtime_modes_reuse_collector_without_extra_model_run(tmp_path, monkeypatch, mode, no_joint):
    calls = []
    monkeypatch.setattr(runner, "check_device", lambda *a: {"uuid": "GPU-example"})
    def run(command, log, env, timeout):
        calls.append(command)
        directory = Path(command[command.index("--output") + 1])
        directory.mkdir()
        runner.write(directory / "results.json", [{"status": "partial"}])
        assert env["CUDA_VISIBLE_DEVICES"] == "GPU-example"
        return {"exit_code": 0}
    monkeypatch.setattr(runner, "run_process", run)
    assert runner.main(["gemm", "--mode", mode, "--device-uuid", "GPU-example",
                        "--tilesight-source-root", "/tilesight", "--output-dir", str(tmp_path / mode)]) == 0
    assert len(calls) == 1
    assert "validate_ncu_joint.py" in calls[0][1]
    assert ("--no-joint" in calls[0]) is no_joint


@pytest.mark.parametrize("mode", ["runtime", "joint", "all"])
def test_runtime_requires_explicit_device_before_creating_output(tmp_path, mode):
    with pytest.raises(SystemExit):
        runner.main(["gemm", "--mode", mode, "--tilesight-source-root", "/tilesight",
                     "--output-dir", str(tmp_path / "output")])
    assert not (tmp_path / "output").exists()


def test_model_mode_never_queries_device_or_collects(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(runner, "check_device", lambda *a: pytest.fail("model queried GPU"))
    def run(command, log, env, timeout):
        calls.append((command, env))
        return {"command": command, "exit_code": 0}
    monkeypatch.setattr(runner, "run_process", run)
    assert runner.main(["all", "--mode", "model", "--tilesight-source-root", "/tilesight",
                        "--output-dir", str(tmp_path / "out")]) == 0
    assert len(calls) == 4
    assert all("python_api.py" in cmd[1] and env["CUDA_VISIBLE_DEVICES"] == "" for cmd, env in calls)
    page = (tmp_path / 'out/index.html').read_text(encoding='utf-8')
    assert all(name.upper() in page for name in runner.cases())
    assert 'https://ui.perfetto.dev/' in page


def test_failure_stops_and_preserves_status(tmp_path, monkeypatch):
    calls = []
    def run(command, log, env, timeout):
        calls.append(command)
        return {"exit_code": 3}
    monkeypatch.setattr(runner, "run_process", run)
    output = tmp_path / "out"
    assert runner.main(["all", "--tilesight-source-root", "/tilesight", "--output-dir", str(output)]) == 1
    assert len(calls) == 1
    assert json.loads((output / "results.json").read_text())[0]["status"] == "failed"
    with pytest.raises(FileExistsError):
        runner.main(["gemm", "--tilesight-source-root", "/tilesight", "--output-dir", str(output)])


def test_busy_gpu_rejected(monkeypatch):
    outputs = iter(["GPU-example, NVIDIA H200, 1500, 3201, driver\n", "GPU-example, 1234\n"])
    monkeypatch.setattr(runner.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=next(outputs)))
    with pytest.raises(RuntimeError, match="occupied"):
        runner.check_device("GPU-example", 1500, 3201)


def test_all_preserves_complete_model_when_runtime_not_eligible(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "check_device", lambda *a: pytest.fail("ineligible model queried GPU"))
    def run(command, log, env, timeout):
        assert "python_api.py" in command[1]
        directory = Path(command[command.index("--output-dir") + 1])
        directory.mkdir()
        runner.write(directory / "model.json", {"compiled_execution": {
            "runtime_eligibility": {"status": "not_eligible", "reason_code": "RUNTIME_ASSOCIATION_UNPROVED"}}})
        return {"exit_code": 0}
    monkeypatch.setattr(runner, "run_process", run)
    output = tmp_path / "optional"
    assert runner.main(["gemm", "--mode", "all", "--device-uuid", "GPU-example",
        "--tilesight-source-root", "/tilesight", "--output-dir", str(output)]) == 0
    record = runner.read(output / "results.json")[0]
    assert record["status"] == record["runtime_status"] == "not_eligible"
    assert record["model_status"] == "complete"


def test_empty_gpu_and_frequency_checks(monkeypatch):
    outputs = iter(["GPU-example, NVIDIA H200, 1500, 3201, driver\n", ""])
    monkeypatch.setattr(runner.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=next(outputs)))
    assert runner.check_device("GPU-example", 1500, 3201)["sm_clock_mhz"] == 1500
    monkeypatch.setattr(runner.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout="GPU-example, NVIDIA H200, 1200, 3201, driver\n"))
    with pytest.raises(ValueError, match="SM clock"):
        runner.check_device("GPU-example", 1500)


@pytest.mark.parametrize('path', [None, 'middle-ir', 'high-ir', 'auto'])
def test_explicit_example_path_reaches_model_and_runtime_entries(tmp_path, monkeypatch, path):
    commands = []
    def run(command, log, env, timeout):
        commands.append(command)
        return {'command': command, 'exit_code': 0}
    monkeypatch.setattr(runner, 'run_process', run)
    args = ['gemm', '--mode', 'model', '--tilesight-source-root', '/tilesight',
            '--output-dir', str(tmp_path / 'out')]
    if path is not None:
        args += ['--analysis-path', path]
    assert runner.main(args) == 0
    command, = commands
    assert ('--analysis-path' in command) == (path is not None)
    if path is not None:
        assert command[command.index('--analysis-path') + 1] == path
    entry = runner.runtime_config('gemm', '/tilesight', 'GPU-example', path)['cases'][0]['entry']
    recorded = runner.read(tmp_path / 'out/run.json')['entry_parameters']['gemm']
    assert recorded == entry
    assert ('analysis_path' in entry) == (path is not None)


def test_python_example_retains_failed_attempt_report(tmp_path, monkeypatch):
    from tilesight_for_tilelang.model import api
    from tilesight_for_tilelang.model.routing import AnalysisPathError
    from tilesight_for_tilelang.contracts.analysis_path import AnalysisPathAttempt, AnalysisPathSelection
    spec = importlib.util.spec_from_file_location('python_api_example', ROOT / 'examples/python_api.py')
    example = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(example)
    selection = AnalysisPathSelection('high-ir', None, (
        AnalysisPathAttempt('high-ir', 'error', 'native', 'ValueError', 'source\nunsupported'),))
    calls = []
    def fail(*args, **kwargs):
        calls.append(kwargs)
        raise AnalysisPathError(selection)
    monkeypatch.setattr(api, 'profile_source_file', fail)
    output = tmp_path / 'report'
    assert example.main(['gemm', '--analysis-path', 'high-ir', '--output-dir', str(output)]) == 2
    assert len(calls) == 1 and calls[0]['analysis_path'] == 'high-ir'
    assert runner.read(output / 'model.json')['analysis_path'] == selection.payload()
    assert (output / 'report.html').is_file()
    assert (output / 'tables/analysis_attempts.csv').is_file()


def test_replay_never_queries_or_uses_gpu(tmp_path, monkeypatch):
    observed = tmp_path / 'observation.json'
    runner.write(observed, {'request': {'device': {'uuid': 'GPU-recorded'}}})
    monkeypatch.setattr(runner, 'check_device', lambda *a: pytest.fail('replay queried GPU'))
    def replay(command, log, env, timeout):
        assert env['CUDA_VISIBLE_DEVICES'] == ''
        assert command[command.index('--observation') + 1] == str(observed.resolve())
        output = Path(command[command.index('--output') + 1])
        output.mkdir()
        runner.write(output / 'results.json', [{'status': 'complete'}])
        config = runner.read(command[command.index('--config') + 1])
        assert config['device_uuid'] == 'GPU-recorded'
        assert config['cases'][0]['entry']['analysis_path'] == 'high-ir'
        return {'exit_code': 0}
    monkeypatch.setattr(runner, 'run_process', replay)
    output = tmp_path / 'report'
    assert runner.main(['gelu', '--mode', 'joint', '--analysis-path', 'high-ir',
        '--observation', str(observed), '--tilesight-source-root', '/tilesight', '--output-dir', str(output)]) == 0
    assert runner.read(output / 'run.json')['observation_replay']['sha256']


def test_landing_page_escapes_diagnostics(tmp_path, monkeypatch):
    def fail(*args):
        raise RuntimeError('<script>bad</script>')
    monkeypatch.setattr(runner, 'run_process', fail)
    output = tmp_path / 'report'
    assert runner.main(['sum', '--tilesight-source-root', '/tilesight', '--output-dir', str(output)]) == 1
    page = (output / 'index.html').read_text(encoding='utf-8')
    assert '<script>' not in page and '&lt;script&gt;bad' in page


def test_joint_examples_require_explicit_path_before_work(tmp_path):
    with pytest.raises(SystemExit):
        runner.main(['gemm', '--mode', 'joint', '--analysis-path', 'auto',
                     '--tilesight-source-root', '/tilesight', '--output-dir', str(tmp_path / 'out')])
    assert not (tmp_path / 'out').exists()


def test_landing_page_labels_all_report_paths(tmp_path):
    runner.write(tmp_path / 'run.json', {'mode': 'all', 'entry_parameters': {'gemm': {'analysis_path': 'middle-ir'}}})
    for name in ('model-report', 'runtime-report', 'joint-report', 'joint-report/joint-model'):
        folder = tmp_path / 'gemm/runtime/case-00' / name
        folder.mkdir(parents=True, exist_ok=True)
        (folder / 'report.html').write_text('report', encoding='utf-8')
    runner.publish_progress(tmp_path, [{'case': 'gemm', 'status': 'complete'}])
    page = (tmp_path / 'index.html').read_text(encoding='utf-8')
    for label in ('Model baseline for joint analysis', 'NCU runtime analysis',
                  'Joint analysis overview', 'Joint model prediction'):
        assert label in page
    assert 'gemm/runtime/case-00/joint-report/joint-model/report.html' in page
