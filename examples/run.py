"""Run the four fixed examples through model, NCU, or joint reporting.

Only example binding and process orchestration live here. The existing source
example, attested driver, and runtime component own analysis and collection.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def cases():
    # Reuse the model example's configuration table, without importing TileLang.
    spec = importlib.util.spec_from_file_location("_model_example", ROOT / "python_api.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.CASES


def entry_for(name, tilesight):
    factory, schedule = cases()[name]
    return {
        "file": str(ROOT / "kernels" / (name + ".py")),
        "function": "build_kernel",
        "factory_args": read(ROOT / "configs" / factory),
        "specialization": read(ROOT / "configs" / schedule) if schedule else {},
        "tilesight_source_root": str(Path(tilesight).resolve()),
        "target": {"kind": "cuda", "arch": "sm_90a"},
    }


def runtime_config(name, tilesight, device):
    defaults = read(ROOT / "runtime_config.json")
    return {
        "device_uuid": device,
        "capture": defaults["capture"],
        "cases": [{"id": name, "entry": entry_for(name, tilesight), **defaults["cases"][name]}],
    }


def check_device(uuid, sm_clock=None, mem_clock=None):
    if not uuid or not uuid.startswith("GPU-"):
        raise ValueError("runtime requires an explicit GPU UUID")
    query = subprocess.run([
        "nvidia-smi", "--id=" + uuid,
        "--query-gpu=uuid,name,clocks.current.sm,clocks.current.memory,driver_version",
        "--format=csv,noheader,nounits",
    ], check=True, capture_output=True, text=True)
    rows = list(csv.reader(io.StringIO(query.stdout)))
    if len(rows) != 1 or len(rows[0]) != 5:
        raise ValueError("device query did not return exactly one GPU")
    actual, name, sm, mem, driver = [x.strip() for x in rows[0]]
    if actual != uuid or "H200" not in name:
        raise ValueError("examples require the selected H200 GPU")
    if sm_clock is not None and int(sm) != sm_clock:
        raise ValueError("SM clock differs from requested condition")
    if mem_clock is not None and int(mem) != mem_clock:
        raise ValueError("memory clock differs from requested condition")
    active = subprocess.run([
        "nvidia-smi", "--id=" + uuid, "--query-compute-apps=gpu_uuid,pid",
        "--format=csv,noheader,nounits",
    ], check=True, capture_output=True, text=True)
    if active.stdout.strip():
        raise RuntimeError("selected GPU is occupied; no capture started")
    return {"uuid": actual, "name": name, "sm_clock_mhz": int(sm),
            "memory_clock_mhz": int(mem), "driver_version": driver}


def run_process(command, log, env, timeout):
    # Keep actual exit status and the complete diagnostic stream.
    with Path(log).open("w", encoding="utf-8") as stream:
        result = subprocess.run(command, cwd=REPO, env=env, stdout=stream,
                                stderr=subprocess.STDOUT, timeout=timeout)
    return {"command": command, "exit_code": result.returncode, "log": str(log)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=(*cases(), "all"))
    parser.add_argument("--mode", choices=("model", "runtime", "joint", "all"), default="model")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tilesight-source-root", default=os.environ.get("TILESIGHT_SOURCE_ROOT"))
    parser.add_argument("--device-uuid")
    parser.add_argument("--ncu", default="ncu")
    parser.add_argument("--expected-sm-clock", type=int)
    parser.add_argument("--expected-mem-clock", type=int)
    parser.add_argument("--timeout", type=int, default=1800)
    args = parser.parse_args(argv)
    if not args.tilesight_source_root:
        parser.error("provide --tilesight-source-root or TILESIGHT_SOURCE_ROOT")
    if args.mode != "model" and not args.device_uuid:
        parser.error("runtime/joint/all require --device-uuid")
    if args.timeout <= 0:
        parser.error("timeout must be positive")
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([
        str(REPO / "src"), str(REPO / "runtime/src"), str(REPO), os.environ.get("PYTHONPATH", "")])}
    selected = list(cases()) if args.case == "all" else [args.case]
    tracked = [ROOT / "run.py", ROOT / "python_api.py", ROOT / "runtime_config.json",
               REPO / "tools/capture/validate_ncu_joint.py", REPO / "tools/run_ncu_source_case.py",
               REPO / "tools/capture/source_driver_contract.py"]
    tracked += list((ROOT / "kernels").glob("*.py")) + list((ROOT / "configs").glob("*.json"))
    revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True)
    write(output / "run.json", {"mode": args.mode, "cases": selected,
          "entry_parameters": {name: entry_for(name, args.tilesight_source_root) for name in selected},
          "repository_revision": revision.stdout.strip() if revision.returncode == 0 else None,
          "file_sha256": {str(p.relative_to(REPO)): hashlib.sha256(p.read_bytes()).hexdigest() for p in tracked},
          "input_initialization": "zero except explicitly declared uniform_tensor values",
          "correctness_validation": "not_run", "cupti": "not_requested"})
    results = []
    for name in selected:
        directory = output / name
        directory.mkdir()
        record = {"case": name, "status": "running", "steps": []}
        results.append(record)
        write(output / "results.json", results)
        try:
            if args.mode in {"model", "all"}:
                command = [sys.executable, str(ROOT / "python_api.py"), name,
                           "--output-dir", str(directory / "model"),
                           "--tilesight-source-root", args.tilesight_source_root]
                step = run_process(command, directory / "model.log", {**env, "CUDA_VISIBLE_DEVICES": ""}, args.timeout)
                record["steps"].append(step)
                record["model_status"] = "failed" if step["exit_code"] else "complete"
                if step["exit_code"]:
                    raise RuntimeError("model did not complete; see model.log and model/model.json")
                model_path = directory / "model/model.json"
                eligibility = (read(model_path).get("compiled_execution") or {}).get("runtime_eligibility", {}) if model_path.exists() else {}
                if args.mode == "all" and eligibility.get("status") == "not_eligible":
                    record.update(status="not_eligible", runtime_status="not_eligible", runtime_eligibility=eligibility)
                    write(output / "results.json", results)
                    continue
            if args.mode != "model":
                device = check_device(args.device_uuid, args.expected_sm_clock, args.expected_mem_clock)
                write(directory / "device-before.json", device)
                config = runtime_config(name, args.tilesight_source_root, args.device_uuid)
                config_path = directory / "runtime-config.json"
                write(config_path, config)
                command = [sys.executable, str(REPO / "tools/capture/validate_ncu_joint.py"),
                           "--config", str(config_path), "--output", str(directory / "runtime"),
                           "--driver", str(REPO / "tools/run_ncu_source_case.py"),
                           "--ncu", args.ncu, "--timeout", str(args.timeout)]
                if args.mode == "runtime":
                    command.append("--no-joint")
                step = run_process(command, directory / "runtime.log", {**env, "CUDA_VISIBLE_DEVICES": args.device_uuid}, args.timeout)
                record["steps"].append(step)
                if step["exit_code"]:
                    raise RuntimeError("runtime/joint failed; inspect retained runtime results")
                record["runtime_results"] = read(directory / "runtime/results.json")
                record["runtime_status"] = "not_eligible" if any(r.get("status") == "not_eligible" for r in record["runtime_results"]) else "finished"
            record["status"] = "not_eligible" if record.get("runtime_status") == "not_eligible" else "finished"
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
            record.update(status="failed", error_type=type(error).__name__, error=str(error))
            write(output / "results.json", results)
            print(json.dumps(record, ensure_ascii=False), flush=True)
            return 1
        write(output / "results.json", results)
        print(json.dumps({"case": name, "status": record["status"], "output": str(directory)}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
