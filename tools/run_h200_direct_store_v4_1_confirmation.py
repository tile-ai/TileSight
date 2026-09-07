"""Run a frozen direct-store v4.1 confirmation inventory on one locked H200."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

if __package__:
    from tools.h200_direct_store_v4_1_inventory import (
        ADMISSION_PATH,
        build_v4_1_artifacts,
        portable_text_sha256,
        validate_frozen_admission,
        validate_frozen_model_pack,
        validate_program_contract,
    )
    from tools.run_h200_admission_split import _wait_for_idle_locked_gpu
    from tools.run_h200_transfer_calibration import (
        _compile,
        _partition,
        _run_case,
        _validate_compilation_resume,
        _validate_resumed_result,
        _write,
    )
    from tools.tileops_cupti_validation import file_sha256, stable_json_digest
else:
    from h200_direct_store_v4_1_inventory import (
        ADMISSION_PATH,
        build_v4_1_artifacts,
        portable_text_sha256,
        validate_frozen_admission,
        validate_frozen_model_pack,
        validate_program_contract,
    )
    from run_h200_admission_split import _wait_for_idle_locked_gpu
    from run_h200_transfer_calibration import (
        _compile,
        _partition,
        _run_case,
        _validate_compilation_resume,
        _validate_resumed_result,
        _write,
    )
    from tileops_cupti_validation import file_sha256, stable_json_digest


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"JSON root must be an object: {path}")
    return value


def _bind_compilation_source_identity(
    *, source: Path, output_dir: Path, compilation: dict[str, Any]
) -> dict[str, Any]:
    """Preserve raw nvcc input while binding it to canonical repository text."""

    raw_sha256 = file_sha256(source)
    if compilation.get("cuda_source_sha256") != raw_sha256:
        raise ValueError("compiled CUDA source raw bytes drifted")
    evidence_path = output_dir / "compiled-cuda-source.cu"
    if evidence_path.is_file():
        if file_sha256(evidence_path) != raw_sha256:
            raise ValueError("preserved CUDA source raw bytes drifted")
    else:
        shutil.copyfile(source, evidence_path)
    observed = {
        key: value for key, value in compilation.items() if key != "compilation_digest"
    }
    observed["cuda_source_evidence_filename"] = evidence_path.name
    observed["cuda_source_canonical_sha256"] = portable_text_sha256(evidence_path)
    observed["compilation_digest"] = stable_json_digest(observed)
    _write(output_dir / "compilation.json", observed)
    return observed


def _load_frozen_manifest(path: Path) -> dict[str, Any]:
    observed = _read(path)
    artifacts = build_v4_1_artifacts()
    role = observed.get("role")
    expected = {
        "v4_1_confirmation": artifacts["confirmation"],
        "v4_1_environment_sentinel": artifacts["sentinel"],
    }.get(role)
    if expected is None or observed != expected:
        raise ValueError("selected v4.1 inventory differs from its frozen builder")
    return observed


def _selected_cases(
    manifest: dict[str, Any], *, gpu_label: str, count: int, index: int
) -> list[dict[str, Any]]:
    if manifest["role"] == "v4_1_confirmation":
        eligible = [
            case
            for case in manifest["cases"]
            if case["execution_assignment"]["gpu_label"] == gpu_label
        ]
    else:
        if gpu_label not in manifest["execution_contract"]["gpu_labels"]:
            raise ValueError("sentinel GPU label is outside its frozen contract")
        eligible = list(manifest["cases"])
    return _partition(eligible, count=count, index=index)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--cuda-source", type=Path, required=True)
    parser.add_argument("--model-pack-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument("--gpu-label", choices=("gpu_a", "gpu_b"), required=True)
    parser.add_argument("--expected-sm-clock-mhz", type=int, default=1500)
    parser.add_argument("--expected-memory-clock-mhz", type=int, default=3201)
    parser.add_argument("--partition-count", type=int, default=1)
    parser.add_argument("--partition-index", type=int, default=0)
    parser.add_argument("--case-timeout-seconds", type=float, default=900.0)
    parser.add_argument("--gpu-monitor-interval-seconds", type=float, default=0.2)
    parser.add_argument("--initial-stable-idle-seconds", type=float, default=60.0)
    parser.add_argument("--inter-case-stable-idle-seconds", type=float, default=0.75)
    parser.add_argument("--idle-wait-timeout-seconds", type=float, default=3600.0)
    parser.add_argument("--nsys", default="nsys")
    parser.add_argument("--nvcc", type=Path, default=Path("/usr/local/cuda/bin/nvcc"))
    parser.add_argument("--resume", action="store_true")
    arguments = parser.parse_args()
    manifest = _load_frozen_manifest(arguments.manifest)
    arguments.replication_label = (
        f"environment_sentinel_{arguments.gpu_label}"
        if manifest["role"] == "v4_1_environment_sentinel"
        else f"accuracy_{arguments.gpu_label}"
    )
    target = manifest["target"]
    if arguments.expected_sm_clock_mhz != target["sm_clock_mhz"]:
        raise ValueError("CLI SM clock differs from the frozen v4.1 target")
    if arguments.expected_memory_clock_mhz != target["memory_clock_mhz"]:
        raise ValueError("CLI memory clock differs from the frozen v4.1 target")
    root = Path(__file__).resolve().parents[1]
    validate_program_contract(manifest, root)
    validate_frozen_model_pack(manifest, arguments.model_pack_manifest)
    validate_frozen_admission(manifest, root / ADMISSION_PATH)
    if (
        portable_text_sha256(arguments.cuda_source)
        != manifest["program_contract"]["files"]["cuda_source"]["sha256"]
    ):
        raise ValueError("selected CUDA source differs from the v4.1 contract")

    selected = _selected_cases(
        manifest,
        gpu_label=arguments.gpu_label,
        count=arguments.partition_count,
        index=arguments.partition_index,
    )
    if not selected:
        raise ValueError("selected v4.1 partition has no cases")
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
    compilation = _bind_compilation_source_identity(
        source=arguments.cuda_source,
        output_dir=arguments.output_dir,
        compilation=compilation,
    )

    gpu = _wait_for_idle_locked_gpu(
        arguments, stable_seconds=arguments.initial_stable_idle_seconds
    )
    if gpu.get("name") != target["gpu"]:
        raise ValueError("physical GPU differs from the v4.1 target")
    model_pack_sha = portable_text_sha256(arguments.model_pack_manifest)
    run_identity = {
        "schema_version": "h200-transfer-run/v1",
        "dataset_role": manifest["role"],
        "inventory_digest": manifest["inventory_digest"],
        "program_contract_digest": manifest["program_contract"][
            "program_contract_digest"
        ],
        "compilation_digest": compilation["compilation_digest"],
        "model_pack_sha256": model_pack_sha,
        "device": arguments.device,
        "gpu_label": arguments.gpu_label,
        "gpu_uuid": gpu["uuid"],
        "replication_label": arguments.replication_label,
        "partition_count": arguments.partition_count,
        "partition_index": arguments.partition_index,
        "case_ids": [case["case_id"] for case in selected],
        "target": target,
    }
    run_identity["run_identity_digest"] = stable_json_digest(run_identity)
    identity_path = arguments.output_dir / "run-identity.json"
    if identity_path.is_file():
        if _read(identity_path) != run_identity:
            raise ValueError("resumed v4.1 run identity differs")
    else:
        _write(identity_path, run_identity)

    results = []
    for case in selected:
        case_dir = arguments.output_dir / case["case_id"].replace(".", "-")
        result_path = case_dir / "result.json"
        if arguments.resume and result_path.is_file():
            result = _read(result_path)
            _validate_resumed_result(
                result,
                case=case,
                case_dir=case_dir,
                run_digest=run_identity["run_identity_digest"],
            )
        else:
            _wait_for_idle_locked_gpu(
                arguments,
                stable_seconds=arguments.inter_case_stable_idle_seconds,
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
        raise ValueError("v4.1 observation identities are not unique")
    index = {
        "schema_version": "h200-transfer-results-index/v1",
        "dataset_role": manifest["role"],
        "fit_allowed": False,
        "inventory_digest": manifest["inventory_digest"],
        "run_identity_digest": run_identity["run_identity_digest"],
        "model_pack_sha256": model_pack_sha,
        "gpu_label": arguments.gpu_label,
        "result_count": len(results),
        "observation_count": len(observation_ids),
        "results": [
            {"case_id": item["case_id"], "result_digest": item["result_digest"]}
            for item in results
        ],
    }
    index["index_digest"] = stable_json_digest(index)
    _write(arguments.output_dir / "results-index.json", index)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
