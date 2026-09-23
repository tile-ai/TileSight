"""Run the four fixed examples through model, NCU, or joint reporting.

Only example binding and process orchestration live here. The existing source
example, attested driver, and runtime component own analysis and collection.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
from html import escape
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


def publish_progress(output, results):
    """A small offline landing page; detailed diagnoses stay in report bundles."""
    write(output / 'results.json', results)
    run = read(output / 'run.json')
    cards = []
    for row in results:
        name = row['case']
        entry = run['entry_parameters'][name]
        links = []
        for report in sorted((output / name).rglob('report.html')):
            relative = report.relative_to(output).as_posix()
            label = {
                'model': 'Model prediction',
                'model-report': 'Model baseline for joint analysis',
                'runtime-report': 'NCU runtime analysis',
                'joint-report': 'Joint analysis overview',
                'joint-model': 'Joint model prediction',
            }.get(report.parent.name, report.parent.relative_to(output / name).as_posix())
            links.append(f'<li><a href="{escape(relative, quote=True)}">{escape(label)}</a></li>')
        traces = []
        for trace in sorted((output / name).rglob('*.trace.json')):
            relative = trace.relative_to(output).as_posix()
            traces.append(f'<li><a href="{escape(relative, quote=True)}">{escape(trace.relative_to(output / name).as_posix())}</a></li>')
        error = f'<p class="error">{escape(row["error"])}</p>' if row.get('error') else ''
        cards.append(f'<section><h2>{escape(name.upper())} <small>{escape(row["status"])}</small></h2>'
                     f'<p>IR path: <strong>{escape(entry.get("analysis_path", "middle-ir (default)"))}</strong></p>'
                     f'{error}<ul>{"".join(links)}</ul><details><summary>Perfetto traces</summary>'
                     f'<ul>{"".join(traces)}</ul></details></section>')
    document = ('<!doctype html><html lang="en"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        '<title>TileLang performance reports</title><style>'
        'body{font:16px/1.6 system-ui,sans-serif;background:#f4f6fa;color:#17253b;max-width:1080px;margin:40px auto;padding:0 24px}'
        'section{background:white;border:1px solid #dbe2ee;border-radius:12px;padding:20px 26px;margin:20px 0}'
        'h1,h2{line-height:1.3}small{font-size:14px;font-weight:400;color:#526179}a{color:#195bbd}'
        'details{border-top:1px solid #e5eaf2;padding-top:12px}summary{cursor:pointer}.error{color:#a52020;white-space:pre-wrap}'
        '</style><h1>TileLang performance reports</h1>'
        f'<p>Mode: <strong>{escape(run["mode"])}</strong>. Model predictions and NCU observations are labeled separately.</p>'
        '<p><a href="run.json">Run configuration</a> · <a href="results.json">Results</a> · '
        '<a href="https://ui.perfetto.dev/">Perfetto</a></p>'
        '<p>Traces without a supported periodic schedule contain metrics and diagnoses, not an invented timeline.</p>'
        + ''.join(cards) + '</html>')
    (output / 'index.html').write_text(document, encoding='utf-8')


def cases():
    # Reuse the model example's configuration table, without importing TileLang.
    spec = importlib.util.spec_from_file_location("_model_example", ROOT / "python_api.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.CASES


def entry_for(name, tilesight, analysis_path=None):
    factory, schedule = cases()[name]
    return {
        "file": str(ROOT / "kernels" / (name + ".py")),
        "function": "build_kernel",
        "factory_args": read(ROOT / "configs" / factory),
        "specialization": read(ROOT / "configs" / schedule) if schedule else {},
        "tilesight_source_root": str(Path(tilesight).resolve()),
        "target": {"kind": "cuda", "arch": "sm_90a"},
        **({"analysis_path": analysis_path} if analysis_path is not None else {}),
    }


def runtime_config(name, tilesight, device, analysis_path=None):
    defaults = read(ROOT / "runtime_config.json")
    return {
        "device_uuid": device,
        "capture": defaults["capture"],
        "cases": [{"id": name, "entry": entry_for(name, tilesight, analysis_path), **defaults["cases"][name]}],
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
    parser.add_argument("--analysis-path", choices=("middle-ir", "high-ir", "auto"))
    parser.add_argument("--device-uuid")
    parser.add_argument('--observation', type=Path, help='Reuse a matching NCU observation for one example; no GPU collection')
    parser.add_argument("--ncu", default="ncu")
    parser.add_argument("--expected-sm-clock", type=int)
    parser.add_argument("--expected-mem-clock", type=int)
    parser.add_argument("--timeout", type=int, default=1800)
    args = parser.parse_args(argv)
    if not args.tilesight_source_root:
        parser.error("provide --tilesight-source-root or TILESIGHT_SOURCE_ROOT")
    if args.mode != 'model' and args.analysis_path == 'auto':
        parser.error('runtime/joint examples require an explicit middle-ir or high-ir path; auto is model-only')
    if args.observation and (args.case == 'all' or args.mode == 'model'):
        parser.error('--observation requires one example and runtime/joint/all mode')
    if args.observation and (args.expected_sm_clock is not None or args.expected_mem_clock is not None):
        parser.error('clock checks apply to fresh collection; replay preserves the recorded conditions')
    if args.mode != "model" and not args.device_uuid and not args.observation:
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
          "observation_replay": None if args.observation is None else {
              "path": str(args.observation.resolve()), "sha256": hashlib.sha256(args.observation.read_bytes()).hexdigest()},
          "entry_parameters": {name: entry_for(name, args.tilesight_source_root, args.analysis_path) for name in selected},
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
        publish_progress(output, results)
        try:
            if args.mode in {"model", "all"}:
                command = [sys.executable, str(ROOT / "python_api.py"), name,
                           "--output-dir", str(directory / "model"),
                           "--tilesight-source-root", args.tilesight_source_root]
                if args.analysis_path is not None:
                    command += ["--analysis-path", args.analysis_path]
                step = run_process(command, directory / "model.log", {**env, "CUDA_VISIBLE_DEVICES": ""}, args.timeout)
                record["steps"].append(step)
                record["model_status"] = "failed" if step["exit_code"] else "complete"
                if step["exit_code"]:
                    raise RuntimeError("model did not complete; see model.log and model/model.json")
                model_path = directory / "model/model.json"
                model_payload = read(model_path) if model_path.exists() else {}
                eligibility = (model_payload.get("compiled_execution") or {}).get("runtime_eligibility", {})
                # High-IR source-only mode intentionally has no compiled facts.
                # Its own runtime preparation verifies compilation separately.
                high_runtime = (model_payload.get('analysis_path') or {}).get('selected_path') == 'high-ir'
                if args.mode == "all" and eligibility.get("status") == "not_eligible" and not high_runtime:
                    record.update(status="not_eligible", runtime_status="not_eligible", runtime_eligibility=eligibility)
                    publish_progress(output, results)
                    continue
            if args.mode != "model":
                if args.observation:
                    observed_device = read(args.observation)['request']['device']['uuid']
                    if args.device_uuid and args.device_uuid != observed_device:
                        raise ValueError('requested GPU UUID differs from saved observation')
                    device_uuid = observed_device
                    record['observation_replay'] = str(args.observation.resolve())
                else:
                    device = check_device(args.device_uuid, args.expected_sm_clock, args.expected_mem_clock)
                    write(directory / "device-before.json", device)
                    device_uuid = args.device_uuid
                config = runtime_config(name, args.tilesight_source_root, device_uuid, args.analysis_path)
                config_path = directory / "runtime-config.json"
                write(config_path, config)
                command = [sys.executable, str(REPO / "tools/capture/validate_ncu_joint.py"),
                           "--config", str(config_path), "--output", str(directory / "runtime"),
                           "--driver", str(REPO / "tools/run_ncu_source_case.py"),
                           "--ncu", args.ncu, "--timeout", str(args.timeout)]
                if args.mode == "runtime":
                    command.append("--no-joint")
                if args.observation:
                    command += ['--observation', str(args.observation.resolve())]
                step = run_process(command, directory / "runtime.log", {**env, "CUDA_VISIBLE_DEVICES": '' if args.observation else device_uuid}, args.timeout)
                record["steps"].append(step)
                if step["exit_code"]:
                    raise RuntimeError("runtime/joint failed; inspect retained runtime results")
                record["runtime_results"] = read(directory / "runtime/results.json")
                statuses = {r.get('status') for r in record['runtime_results']}
                record['runtime_status'] = ('not_eligible' if 'not_eligible' in statuses
                                            else 'partial' if 'partial' in statuses else 'finished')
            record['status'] = record.get('runtime_status', 'finished')
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
            record.update(status="failed", error_type=type(error).__name__, error=str(error))
            publish_progress(output, results)
            print(json.dumps(record, ensure_ascii=False), flush=True)
            return 1
        publish_progress(output, results)
        print(json.dumps({"case": name, "status": record["status"], "output": str(directory)}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
