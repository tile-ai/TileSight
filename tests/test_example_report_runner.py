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
