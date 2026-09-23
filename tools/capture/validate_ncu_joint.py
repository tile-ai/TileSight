"""Capture explicit source entries and audit the observations adopted by TileSight.

Run from an environment with both installed packages, TileLang and NCU. The JSON
configuration supplies entries, GPU UUID and capture conditions; no kernel-family
selection. A failed capture stops the batch, retaining the error and raw files.
"""

import argparse
import json
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--ncu", required=True)
    parser.add_argument("--driver", required=True)
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--no-joint", action="store_true", help="Capture and report only; do not run the cost model")
    parser.add_argument('--observation', help='Replay one existing matching observation without GPU collection')
    args = parser.parse_args()
    from tilesight_tilelang_runtime.collect import capture
    from tilesight_tilelang_runtime.contracts import artifact, read_json, write_json
    from tilesight_tilelang_runtime.joint import prepare_manifest, run_joint
    from tilesight_tilelang_runtime.report import build_report, export_report
    from tilesight_for_tilelang.model.api import prepare_source_file
    from tilesight_tilelang_runtime.preparation import prepare_runtime
    from tilesight_tilelang_runtime.source_identity import compiled_driver_options
    from source_driver_contract import input_specs, validate_compile_options

    config = read_json(args.config)
    if args.observation and len(config['cases']) != 1:
        parser.error('--observation requires exactly one configured case')
    root = Path(args.output).resolve()
    root.mkdir(parents=True, exist_ok=False)
    write_json(root / "config.json", config)
    results = []
    for number, case in enumerate(config["cases"]):
        directory = root / f"case-{number:02d}"
        directory.mkdir()
        entry = case["entry"]
        result = {"case": case["id"], "entry": entry, "directory": str(directory)}
        stop = False
        try:
            supplied_options = validate_compile_options(case.get("runtime_compile_options", {}))
            for key, value in supplied_options.items():
                if key in entry and entry[key] != value:
                    raise ValueError("runtime compile option conflicts with model entry: " + key)
                entry[key] = value
            prepared = prepare_source_file(**entry)
            runtime_prepared = prepare_runtime(prepared)
            manifest = prepare_manifest(entry, prepared=prepared, runtime_prepared=runtime_prepared)
            # The exported GPU name need not equal PrimFunc.global_symbol.
            # Require an explicit target; do not guess a compiler suffix.
            symbol = case["target_symbol"]
            if symbol != manifest["device_kernel"]:
                raise ValueError("configured runtime symbol differs from captured device kernel")
            specs = input_specs(runtime_prepared.capture.source_prim_func, prepared.parameters)
            options = compiled_driver_options(manifest)
            options_path = directory / "compile-options.json"
            write_json(options_path, options)
            entry_path = directory / "entry.json"
            receipt = directory / "receipt.json"
            write_json(entry_path, entry)
            write_json(directory / "manifest.json", manifest)
            request = {
                "schema_version": "tilesight-ncu-request/v2",
                "target": {"symbol": symbol, "name_base": "function", "launch_skip": 0},
                "device": {"uuid": config["device_uuid"]},
                "capture": config["capture"], "source_manifest": manifest,
                "driver_receipt_path": str(receipt),
                "driver_runtime": {"inputs": specs, "compile_options": options,
                                   "compile_options_sha256": artifact(options_path)["sha256"]},
                "command": [sys.executable, str(Path(args.driver).resolve()), "--entry", str(entry_path),
                            "--receipt", str(receipt), "--warmup", str(config["capture"]["warmup"]),
                            "--compile-options", str(options_path)],
            }
            if "metric_keys" in config:
                request["metric_keys"] = config["metric_keys"]
            if args.observation:
                from tilesight_for_tilelang.contracts.codec.source_manifest import decode_source_manifest, validate_runtime_record
                from tilesight_for_tilelang.contracts.runtime.source import RuntimeRecord
                observation = read_json(args.observation)
                validate_runtime_record(RuntimeRecord(decode_source_manifest(manifest), observation))
                result['observation_replay'] = artifact(args.observation)
            else:
                observation = capture(request, directory / "capture", ncu=args.ncu, timeout=args.timeout)
            result["capture_status"] = observation["status"]
            export_report(build_report(observation), directory / "runtime-report")
            if observation["status"] == "failed":
                result.update(status="capture_failed", diagnostics=observation["diagnostics"])
                stop = True
            elif args.no_joint:
                result.update(status=observation["status"], joint_status="not_requested")
            else:
                joint = run_joint(observation, entry)
                write_json(directory / "joint.json", joint)
                from tilesight_for_tilelang.report import render_report_bundle
                render_report_bundle(joint['baseline'], directory / 'model-report')
                report = build_report(observation, joint)
                export_report(report, directory / "joint-report")
                if joint["status"] == "not_eligible":
                    result.update(status="not_eligible", joint_status="not_eligible", model_status=joint["model_status"],
                                  reason_code=joint["reason_code"], reason=joint["reason"], applied_execution=False, applied_memory=False)
                    results.append(result)
                    write_json(root / "results.json", results)
                    continue
                result.update(status=joint["status"], applied_execution=joint["applied_execution"],
                              applied_memory=joint["applied_memory"], selection=joint["selection"],
                              demand_evidence=joint["joint"]["memory_cost"].get("observed_demand_evidence", []),
                              comparison=report["comparison"])
        except Exception as error:
            if getattr(error, "code", None) == "RUNTIME_ASSOCIATION_UNPROVED":
                result.update(status="not_eligible", capture_status="not_started", joint_status="not_eligible",
                              model_status="not_run", reason_code=error.code, error=str(error))
            else:
                result.update(status="failed", error_type=type(error).__name__, error=str(error))
                stop = True
        results.append(result)
        write_json(root / "results.json", results)
        print(json.dumps({k: result[k] for k in ("case", "status", "capture_status", "error") if k in result}), flush=True)
        if stop:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
