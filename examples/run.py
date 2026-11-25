"""Run the example kernels: model, NCU capture, joint analysis.

    python examples/run.py all --output-dir reports/model
    python examples/run.py gemm --mode all --device-uuid GPU-... --ncu /path/to/ncu --output-dir reports/gemm
    python examples/run.py gemm --mode joint --observation reports/gemm/gemm/capture/ncu/observation.json --output-dir reports/gemm-joint

Cases and their compile options are in ``cases.json``. ``model`` needs TileLang
and TileSight (``--tilesight-source-root`` or ``TILESIGHT_SOURCE_ROOT``), no GPU.
``capture`` needs TileLang, PyTorch, an NVIDIA GPU and Nsight Compute, no TileSight.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "src"))

from tilesight_for_tilelang import KernelRequest, profile_request  # noqa: E402
from tilesight_for_tilelang.report import write_bundle  # noqa: E402

CATALOG = json.loads((ROOT / "cases.json").read_text(encoding="utf-8"))


def request(name: str) -> KernelRequest:
    case = CATALOG["cases"][name]
    return KernelRequest(str(ROOT / case["file"]), case["function"], case["factory_args"], case["specialization"],
                         CATALOG["target_arch"], case["pass_configs"], case["bindings"])


def symbol(name: str) -> str:
    """Device kernel symbol from one lowering (no TileSight, no GPU)."""

    from tilesight_for_tilelang.capture import capture
    from tilesight_for_tilelang.entry import resolve
    resolved = resolve(request(name))
    return capture(resolved.prim_func, target_arch=CATALOG["target_arch"],
                   pass_configs=dict(resolved.pass_configs)).device.symbol


def run_capture(name: str, directory: Path, args: argparse.Namespace) -> Path:
    from tilesight_for_tilelang import ncu
    directory = directory.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    case = CATALOG["cases"][name]
    kernel = request(name)
    entry = {"file": kernel.file, "function": kernel.function, "factory_args": kernel.factory_args,
             "specialization": kernel.specialization, "target_arch": kernel.target_arch,
             "pass_configs": kernel.pass_configs, "bindings": kernel.bindings, "compile_flags": case["compile_flags"]}
    (directory / "entry.json").write_text(json.dumps(entry, indent=1), encoding="utf-8")
    receipt = directory / "receipt.json"
    capture = CATALOG["capture"]
    req = {"schema_version": ncu.REQUEST_SCHEMA,
           "target": {"symbol": symbol(name), "name_base": "function", "launch_skip": 0},
           "device": {"uuid": args.device_uuid}, "capture": capture,
           "command": [sys.executable, "-m", "tilesight_for_tilelang.driver", "--entry", str(directory / "entry.json"),
                       "--receipt", str(receipt), "--warmup", str(capture["warmup"])],
           "environment": {"PYTHONPATH": os.pathsep.join([str(ROOT.parent / "src"), os.environ.get("PYTHONPATH", "")])},
           "driver_receipt_path": str(receipt)}
    req['metric_profile'] = getattr(args, 'ncu_metric_profile', 'joint')
    if getattr(args, 'ncu_chip', None):
        req['device']['metric_chip'] = args.ncu_chip
    observation = ncu.capture(req, directory / "ncu", ncu=args.ncu, timeout=args.timeout)
    if observation["status"] == "failed":
        raise RuntimeError("capture failed: %s" % observation["diagnostics"])
    return directory / "ncu" / "observation.json"


def run_model(name: str, directory: Path, args: argparse.Namespace, observation: Path = None,
              baseline=None) -> dict:
    if getattr(args, 'model_route', 'legacy') in ('staged', 'frontend'):
        from tilesight_for_tilelang.staged import profile_staged_request
        from tilesight_for_tilelang.semantics.program_binding.reporting import write_staged_bundle
        profile_entry, extra = profile_staged_request, {}
        if args.model_route == 'frontend':
            from tilesight_for_tilelang.frontend.entry import profile_frontend_request
            profile_entry = profile_frontend_request
            extra['s4_timeout_seconds'] = args.s4_timeout_seconds
            extra['residency'] = getattr(args, 'residency', None)
        profile = baseline or profile_entry(request(name), tilesight_source_root=args.tilesight_source_root,
                                         inner_loop_mode=args.pipeline_inner_loop_mode or 'cap16',
                                         schedule_backend=args.schedule_backend, **extra)
        if observation is not None:
            from tilesight_for_tilelang.staged_joint import joint_staged
            from tilesight_for_tilelang.ncu import read_json
            if profile.binding and profile.binding.result is not None:
                profile = joint_staged(profile, read_json(observation))
            else:
                from dataclasses import replace
                profile = replace(profile, observation=dict(status='unavailable',
                    reason='staged baseline has no complete backend result'))
        payload = write_staged_bundle(profile, directory)
        if hasattr(args, '_staged_baselines') and observation is None:
            args._staged_baselines[name] = profile
        return {'case': name, 'model_route': args.model_route, 'status': payload['status'],
                'estimate': payload['estimate'], 'failure': payload['failure'],
                'joint_status': (payload.get('observation') or {}).get('status'),
                'requirements': len(payload['requirements']), 'output': str(directory)}
    profile = profile_request(request(name), tilesight_source_root=args.tilesight_source_root,
                              stop_after=getattr(args, 'stop_after', None),
                              pipeline_inner_loop_mode=getattr(args, 'pipeline_inner_loop_mode', None))
    from tilesight_for_tilelang.consumer_inputs import joint_inputs_available
    if observation is not None and joint_inputs_available(profile):
        from tilesight_for_tilelang.joint import joint, load_observation
        profile = joint(profile, load_observation(observation))
    write_bundle(profile, directory)
    payload = profile.payload()
    summary = {"case": name, "status": payload["status"], "output": str(directory),
               "source_coverage": payload.get('source_coverage')}
    if payload.get('analysis_scope') in ('structure', 'selection', 'workload', 'dependency', 'execution-structure', 'pipeline-analysis', 'region-layout', 'region-segments', 'region-composition'):
        summary['analysis_scope'] = payload['analysis_scope']
        summary['structure'] = (payload.get('structure') or {}).get('summary')
        summary['selection'] = (payload.get('selection') or {}).get('summary')
        summary['workload'] = (payload.get('workload') or {}).get('summary')
        summary['dependency'] = (payload.get('dependency') or {}).get('summary')
        summary['execution_structure'] = (payload.get('execution_structure') or {}).get('summary')
        summary['pipeline_analysis'] = (payload.get('pipeline_analysis') or {}).get('summary')
        summary['region_layout'] = (payload.get('region_layout') or {}).get('summary')
        summary['region_segments'] = (payload.get('region_segments') or {}).get('summary')
        summary['region_composition'] = (payload.get('region_composition') or {}).get('summary')
    if profile.estimate is not None:
        summary["estimate_us"] = round(profile.estimate.kernel_body_s * 1e6, 2)
        if profile.observation:
            summary["measured_us"] = round(profile.observation["kernel_time_s"] * 1e6, 2)
            summary["compile_facts_only_us"] = round(profile.baseline_s * 1e6, 2) if profile.baseline_s else None
    else:
        summary["refusal"] = payload["refusal"]
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("case", choices=(*CATALOG["cases"], "all"))
    parser.add_argument("--mode", choices=("model", "capture", "joint", "all"), default="model")
    parser.add_argument('--model-route', choices=('legacy', 'staged', 'frontend'), default='legacy')
    parser.add_argument('--residency', type=int, help='explicit positive CTA/SM count; frontend default estimates declared resources')
    parser.add_argument('--s4-timeout-seconds', type=float, help='S4 deadline; frontend route only')
    parser.add_argument('--schedule-backend', choices=('tilesight', 'event_timeline'), default='tilesight')
    parser.add_argument('--stop-after', choices=('structure', 'selection', 'workload', 'dependency', 'execution-structure', 'pipeline-analysis', 'region-layout', 'region-segments', 'region-composition'))
    parser.add_argument('--pipeline-inner-loop-mode', choices=('full', 'cap16'), default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tilesight-source-root")
    parser.add_argument("--device-uuid", help="GPU-... of the GPU to capture on")
    parser.add_argument("--ncu", default="ncu")
    parser.add_argument('--ncu-metric-profile', choices=('joint', 'full'), default='joint')
    parser.add_argument('--ncu-chip', help='NCU metric-query chip, e.g. gh100; does not select the GPU')
    parser.add_argument("--observation", type=Path, help="existing observation.json for --mode joint (one case)")
    parser.add_argument("--timeout", type=int, default=1800)
    args = parser.parse_args(argv)
    if args.schedule_backend == 'event_timeline' and args.model_route not in ('staged', 'frontend'):
        parser.error('event_timeline requires --model-route staged or frontend')
    args.tilesight_source_root = args.tilesight_source_root or os.environ.get(
        'TILESIGHT_EVENT_SOURCE_ROOT' if args.schedule_backend == 'event_timeline' else 'TILESIGHT_SOURCE_ROOT')
    if args.model_route in ('staged', 'frontend') and args.stop_after:
        parser.error('--model-route staged/frontend does not accept --stop-after')
    if args.residency is not None and (args.model_route != 'frontend' or args.residency <= 0):
        parser.error('--residency requires frontend route and a positive integer')
    if args.s4_timeout_seconds is not None and args.model_route != 'frontend':
        parser.error('--s4-timeout-seconds requires --model-route frontend')
    args._staged_baselines = {}
    if args.pipeline_inner_loop_mode is not None and args.model_route not in ('staged', 'frontend') and args.stop_after not in ('execution-structure', 'pipeline-analysis', 'region-layout', 'region-segments', 'region-composition'):
        parser.error('--pipeline-inner-loop-mode requires --stop-after execution-structure, pipeline-analysis, region-layout, region-segments or region-composition')
    if args.stop_after and args.mode != 'model':
        parser.error('--stop-after requires --mode model')
    names = list(CATALOG["cases"]) if args.case == "all" else [args.case]
    if args.mode in ("capture", "all") and not (args.device_uuid or "").startswith("GPU-"):
        parser.error("--mode %s needs --device-uuid GPU-..." % args.mode)
    if args.mode == "joint" and (args.observation is None or len(names) != 1):
        parser.error("--mode joint needs one case and --observation")
    if args.mode != "capture" and not args.stop_after and not args.tilesight_source_root:
        parser.error("provide --tilesight-source-root or TILESIGHT_SOURCE_ROOT")
    status = 0
    for name in names:
        directory = args.output_dir / name
        observation = args.observation
        if args.mode in ("capture", "all"):
            observation = run_capture(name, directory / "capture", args)
            print(json.dumps({"case": name, "observation": str(observation)}), flush=True)
        if args.mode in ("model", "all"):
            summary = run_model(name, directory / "model", args)
            print(json.dumps(summary), flush=True)
            status = max(status, 0 if summary["status"] == "complete" else 3)
        if args.mode in ("joint", "all"):
            summary = run_model(name, directory / "joint", args, observation,
                                baseline=args._staged_baselines.get(name))
            print(json.dumps(summary), flush=True)
            joint_ok = args.model_route not in ('staged', 'frontend') or summary.get('joint_status') == 'complete'
            status = max(status, 0 if summary["status"] == "complete" and joint_ok else 3)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
