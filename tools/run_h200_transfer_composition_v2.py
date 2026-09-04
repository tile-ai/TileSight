"""Run the frozen H200 transfer composition-v2 calibration or holdout."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

if __package__:
    from tools.h200_transfer_composition_inventory_v2 import (
        FILENAMES,
        ROLES,
        build_composition_v2_inventories,
        validate_composition_v2_inventories,
    )
    from tools.run_h200_transfer_calibration import (
        _compile,
        _partition,
        _run_case,
        _validate_compilation_resume,
        _validate_resumed_result,
        _wait_for_idle_locked_gpu,
        _write,
    )
    from tools.tileops_cupti_validation import file_sha256, stable_json_digest
else:
    from h200_transfer_composition_inventory_v2 import (
        FILENAMES,
        ROLES,
        build_composition_v2_inventories,
        validate_composition_v2_inventories,
    )
    from run_h200_transfer_calibration import (
        _compile,
        _partition,
        _run_case,
        _validate_compilation_resume,
        _validate_resumed_result,
        _wait_for_idle_locked_gpu,
        _write,
    )
    from tileops_cupti_validation import file_sha256, stable_json_digest


def _load_inventory_suite(directory: Path) -> dict[str, dict[str, Any]]:
    manifests = {
        role: json.loads((directory / FILENAMES[role]).read_text(encoding="utf-8"))
        for role in ROLES
    }
    validate_composition_v2_inventories(manifests)
    if manifests != build_composition_v2_inventories():
        raise ValueError("frozen composition v2 inventories drifted from builder")
    return manifests


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inventory-dir", type=Path, required=True)
    parser.add_argument("--role", choices=ROLES, required=True)
    parser.add_argument("--cuda-source", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument("--expected-sm-clock-mhz", type=int, default=1500)
    parser.add_argument("--expected-memory-clock-mhz", type=int, default=3201)
    parser.add_argument("--partition-count", type=int, default=1)
    parser.add_argument("--partition-index", type=int, default=0)
    parser.add_argument("--replication-label", default="primary")
    parser.add_argument("--model-pack-manifest", type=Path)
    parser.add_argument("--case-timeout-seconds", type=float, default=900.0)
    parser.add_argument("--gpu-monitor-interval-seconds", type=float, default=0.2)
    parser.add_argument("--initial-stable-idle-seconds", type=float, default=60.0)
    parser.add_argument("--inter-case-stable-idle-seconds", type=float, default=0.75)
    parser.add_argument("--idle-wait-timeout-seconds", type=float, default=3600.0)
    parser.add_argument("--nsys", default="nsys")
    parser.add_argument("--nvcc", type=Path, default=Path("/usr/local/cuda/bin/nvcc"))
    parser.add_argument("--resume", action="store_true")
    arguments = parser.parse_args()

    inventories = _load_inventory_suite(arguments.inventory_dir)
    manifest = inventories[arguments.role]
    if arguments.role == "calibration" and arguments.model_pack_manifest is not None:
        parser.error("composition calibration must not bind a model pack")
    if arguments.role == "holdout" and arguments.model_pack_manifest is None:
        parser.error("composition holdout requires --model-pack-manifest")
    model_pack_sha256 = (
        file_sha256(arguments.model_pack_manifest)
        if arguments.model_pack_manifest is not None
        else None
    )
    if arguments.expected_sm_clock_mhz != manifest["target"]["sm_clock_mhz"]:
        raise ValueError("CLI SM clock differs from frozen composition target")
    if arguments.expected_memory_clock_mhz != manifest["target"]["memory_clock_mhz"]:
        raise ValueError("CLI memory clock differs from frozen composition target")
    program = manifest["program_contract"]
    root = Path(__file__).resolve().parents[1]
    for entry in program["files"].values():
        if file_sha256(root / entry["path"]) != entry["sha256"]:
            raise ValueError(f"composition program drifted: {entry['path']}")
    if file_sha256(arguments.cuda_source) != program["files"]["cuda_source"]["sha256"]:
        raise ValueError("selected CUDA source differs from composition contract")

    selected = _partition(
        manifest["cases"],
        count=arguments.partition_count,
        index=arguments.partition_index,
    )
    if arguments.output_dir.exists() and not arguments.resume:
        parser.error("--output-dir must be fresh unless --resume is supplied")
    arguments.output_dir.mkdir(parents=True, exist_ok=True)
    compilation_path = arguments.output_dir / "compilation.json"
    if arguments.resume and compilation_path.is_file():
        binary, compilation = _validate_compilation_resume(
            source=arguments.cuda_source, output_dir=arguments.output_dir
        )
    else:
        binary, compilation = _compile(
            source=arguments.cuda_source,
            output_dir=arguments.output_dir,
            nvcc=arguments.nvcc,
        )

    gpu = _wait_for_idle_locked_gpu(
        arguments, stable_seconds=arguments.initial_stable_idle_seconds
    )
    if gpu.get("name") != manifest["target"]["gpu"]:
        raise ValueError("physical GPU differs from frozen composition target")
    run_identity = {
        "schema_version": "h200-transfer-composition-run/v2",
        "dataset_role": arguments.role,
        "inventory_digest": manifest["inventory_digest"],
        "program_contract_digest": program["program_contract_digest"],
        "compilation_digest": compilation["compilation_digest"],
        "model_pack_sha256": model_pack_sha256,
        "device": arguments.device,
        "gpu_uuid": gpu["uuid"],
        "replication_label": arguments.replication_label,
        "partition_count": arguments.partition_count,
        "partition_index": arguments.partition_index,
        "case_ids": [case["case_id"] for case in selected],
        "target": manifest["target"],
    }
    run_identity["run_identity_digest"] = stable_json_digest(run_identity)
    identity_path = arguments.output_dir / "run-identity.json"
    if identity_path.is_file():
        if json.loads(identity_path.read_text(encoding="utf-8")) != run_identity:
            raise ValueError("resumed composition run identity differs")
    else:
        _write(identity_path, run_identity)

    results: list[dict[str, Any]] = []
    for case in selected:
        case_dir = arguments.output_dir / case["case_id"].replace(".", "-")
        result_path = case_dir / "result.json"
        if arguments.resume and result_path.is_file():
            result = json.loads(result_path.read_text(encoding="utf-8"))
            _validate_resumed_result(
                result,
                case=case,
                case_dir=case_dir,
                run_digest=run_identity["run_identity_digest"],
            )
        else:
            _wait_for_idle_locked_gpu(
                arguments, stable_seconds=arguments.inter_case_stable_idle_seconds
            )
            result = _run_case(
                case=case,
                case_dir=case_dir,
                arguments=arguments,
                binary=binary,
                manifest=manifest,
                run_identity_digest=run_identity["run_identity_digest"],
                gpu_uuid=gpu["uuid"],
            )
        results.append(result)
    observation_ids = [
        item["observation_identity_digest"]
        for result in results
        for item in result["raw_observation_tuples"]
    ]
    if len(observation_ids) != len(set(observation_ids)):
        raise ValueError("composition observation identities are not unique")
    index = {
        "schema_version": "h200-transfer-composition-results-index/v2",
        "dataset_role": arguments.role,
        "fit_allowed": manifest["fit_allowed"],
        "inventory_digest": manifest["inventory_digest"],
        "run_identity_digest": run_identity["run_identity_digest"],
        "model_pack_sha256": model_pack_sha256,
        "result_count": len(results),
        "observation_count": len(observation_ids),
        "results": [
            {"case_id": result["case_id"], "result_digest": result["result_digest"]}
            for result in results
        ],
    }
    index["index_digest"] = stable_json_digest(index)
    _write(arguments.output_dir / "results-index.json", index)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
