"""Compile and run one frozen H200 transfer inventory through CUPTI activity."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

if __package__:
    from tools.h200_transfer_calibration_contract import (
        STORE_SYMBOLS,
        ZERO_SYMBOL,
        expected_trace_order,
        read_trace_order,
        validate_driver_metadata,
        verify_source_and_sass,
    )
    from tools.h200_transfer_calibration_inventory import (
        ROLES,
        build_transfer_inventories,
        validate_transfer_inventory_suite,
    )
    from tools.run_h200_admission_split import _wait_for_idle_locked_gpu
    from tools.run_tileops_model_cupti_validation import _gpu_monitor_sample
    from tools.tileops_cupti_validation import (
        file_sha256,
        read_cupti_kernel_statistics,
        retain_proven_owned_compute_pids,
        stable_json_digest,
    )
else:
    from h200_transfer_calibration_contract import (
        STORE_SYMBOLS,
        ZERO_SYMBOL,
        expected_trace_order,
        read_trace_order,
        validate_driver_metadata,
        verify_source_and_sass,
    )
    from h200_transfer_calibration_inventory import (
        ROLES,
        build_transfer_inventories,
        validate_transfer_inventory_suite,
    )
    from run_h200_admission_split import _wait_for_idle_locked_gpu
    from run_tileops_model_cupti_validation import _gpu_monitor_sample
    from tileops_cupti_validation import (
        file_sha256,
        read_cupti_kernel_statistics,
        retain_proven_owned_compute_pids,
        stable_json_digest,
    )

INVENTORY_FILENAMES = {
    "calibration": "h200-transfer-calibration.json",
    "holdout": "h200-transfer-holdout.json",
    "p3_replacement": "h200-transfer-p3_replacement.json",
}


def _write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def _load_inventory_suite(directory: Path) -> dict[str, dict[str, Any]]:
    manifests = {
        role: json.loads((directory / filename).read_text(encoding="utf-8"))
        for role, filename in INVENTORY_FILENAMES.items()
    }
    validate_transfer_inventory_suite(manifests)
    expected = build_transfer_inventories()
    if manifests != expected:
        raise ValueError("frozen transfer inventory suite drifted from shared programs")
    return manifests


def _partition(
    cases: list[dict[str, Any]], *, count: int, index: int
) -> list[dict[str, Any]]:
    if count <= 0 or not 0 <= index < count:
        raise ValueError("invalid transfer inventory partition")
    return [case for ordinal, case in enumerate(cases) if ordinal % count == index]


def _compile(
    *, source: Path, output_dir: Path, nvcc: Path
) -> tuple[Path, dict[str, Any]]:
    binary = output_dir / "h200-transfer-calibration-control"
    sass_path = output_dir / "h200-transfer-calibration-control.sass"
    completed = subprocess.run(
        [
            str(nvcc),
            "-O3",
            "-std=c++17",
            "-arch=sm_90a",
            str(source),
            "-o",
            str(binary),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    (output_dir / "nvcc.stdout.log").write_text(completed.stdout, encoding="utf-8")
    (output_dir / "nvcc.stderr.log").write_text(completed.stderr, encoding="utf-8")
    if completed.returncode != 0:
        raise RuntimeError("nvcc failed to compile H200 transfer calibration control")
    dumped = subprocess.run(
        [str(nvcc.parent / "cuobjdump"), "--dump-sass", str(binary)],
        check=False,
        capture_output=True,
        text=True,
    )
    sass_path.write_text(dumped.stdout, encoding="utf-8")
    if dumped.returncode != 0:
        raise RuntimeError("cuobjdump failed for H200 transfer calibration control")
    sass_facts = verify_source_and_sass(
        source.read_text(encoding="utf-8"), dumped.stdout
    )
    nvcc_version = subprocess.run(
        [str(nvcc), "--version"], check=True, capture_output=True, text=True
    ).stdout.strip()
    evidence = {
        "schema_version": "h200-transfer-compilation/v1",
        "cuda_source_sha256": file_sha256(source),
        "binary_sha256": file_sha256(binary),
        "sass_sha256": file_sha256(sass_path),
        "nvcc_version": nvcc_version,
        **sass_facts,
    }
    evidence["compilation_digest"] = stable_json_digest(evidence)
    _write(output_dir / "compilation.json", evidence)
    return binary, evidence


def _validate_compilation_resume(
    *, source: Path, output_dir: Path
) -> tuple[Path, dict[str, Any]]:
    evidence = json.loads((output_dir / "compilation.json").read_text(encoding="utf-8"))
    payload = {
        key: value for key, value in evidence.items() if key != "compilation_digest"
    }
    if evidence.get("compilation_digest") != stable_json_digest(payload):
        raise ValueError("resumed transfer compilation digest drifted")
    binary = output_dir / "h200-transfer-calibration-control"
    sass_path = output_dir / "h200-transfer-calibration-control.sass"
    if evidence.get("cuda_source_sha256") != file_sha256(source):
        raise ValueError("resumed transfer source differs")
    if evidence.get("binary_sha256") != file_sha256(binary):
        raise ValueError("resumed transfer binary differs")
    if evidence.get("sass_sha256") != file_sha256(sass_path):
        raise ValueError("resumed transfer SASS differs")
    verify_source_and_sass(
        source.read_text(encoding="utf-8"), sass_path.read_text(encoding="utf-8")
    )
    return binary, evidence


def _same_physical_launch(left: dict[str, str], right: dict[str, str]) -> bool:
    fields = (
        "GrdX",
        "GrdY",
        "GrdZ",
        "BlkX",
        "BlkY",
        "BlkZ",
        "Reg/Trd",
        "StcSMem (MB)",
        "DymSMem (MB)",
    )
    return all(left.get(field) == right.get(field) for field in fields)


def _run_case(
    *,
    case: dict[str, Any],
    case_dir: Path,
    arguments: argparse.Namespace,
    binary: Path,
    manifest: dict[str, Any],
    run_identity_digest: str,
    gpu_uuid: str,
) -> dict[str, Any]:
    case_dir.mkdir(parents=True, exist_ok=False)
    prefix = case_dir / "capture"
    metadata_path = case_dir / "metadata.json"
    stdout_path = case_dir / "stdout.log"
    stderr_path = case_dir / "stderr.log"
    stimulus = case["stimulus"]
    capture = manifest["capture_contract"]
    memory = manifest["memory_contract"]
    command = [
        arguments.nsys,
        "profile",
        "--trace=cuda,nvtx",
        "--capture-range=cudaProfilerApi",
        "--capture-range-end=stop",
        "--force-overwrite=true",
        "-o",
        str(prefix),
        str(binary),
        "--grid-ctas",
        str(stimulus["grid_ctas"]),
        "--block-threads",
        str(stimulus["block_threads"]),
        "--participating-threads",
        str(stimulus["participating_threads"]),
        "--total-access-count",
        str(stimulus["total_access_count"]),
        "--semantic-access-bytes",
        str(stimulus["semantic_access_bytes"]),
        "--requested-resident-ctas-per-sm",
        str(stimulus["requested_resident_ctas_per_sm"]),
        "--warmup",
        str(capture["warmup_repetitions_per_body"]),
        "--repetitions",
        str(capture["measurement_repetitions"]),
        "--output-budget-bytes",
        str(memory["output_budget_bytes"]),
        "--free-memory-reserve-bytes",
        str(memory["free_memory_reserve_bytes"]),
        "--metadata-output",
        str(metadata_path),
    ]
    environment = dict(os.environ)
    environment["CUDA_VISIBLE_DEVICES"] = str(arguments.device)
    started = time.monotonic()
    samples: list[dict[str, Any]] = []
    owned_compute_pids: set[int] = set()
    with (
        stdout_path.open("w", encoding="utf-8") as stdout,
        stderr_path.open("w", encoding="utf-8") as stderr,
    ):
        process = subprocess.Popen(
            command, env=environment, stdout=stdout, stderr=stderr
        )
        deadline = started + arguments.case_timeout_seconds
        while process.poll() is None:
            if time.monotonic() >= deadline:
                process.kill()
                process.wait()
                raise TimeoutError(f"transfer capture timed out: {case['case_id']}")
            sample = _gpu_monitor_sample(
                device=arguments.device,
                root_pid=process.pid,
                expected_sm_clock_mhz=arguments.expected_sm_clock_mhz,
                expected_memory_clock_mhz=arguments.expected_memory_clock_mhz,
            )
            retain_proven_owned_compute_pids(sample, owned_compute_pids)
            samples.append(sample)
            time.sleep(arguments.gpu_monitor_interval_seconds)
    if process.returncode != 0:
        tail = stderr_path.read_text(encoding="utf-8", errors="replace")[-2000:]
        raise RuntimeError(f"nsys returned {process.returncode}: {tail}")
    monitor = {
        "schema_version": "h200-transfer-gpu-monitor/v1",
        "interval_seconds": arguments.gpu_monitor_interval_seconds,
        "samples": samples,
    }
    monitor["monitor_digest"] = stable_json_digest(monitor)
    monitor_path = case_dir / "gpu-monitor.json"
    _write(monitor_path, monitor)
    if not samples or any(sample["foreign_compute_pids"] for sample in samples):
        raise RuntimeError(f"GPU isolation failed: {case['case_id']}")
    if not all(sample["clock_valid"] for sample in samples):
        raise RuntimeError(f"GPU clock contract failed: {case['case_id']}")

    report = Path(f"{prefix}.nsys-rep")
    summary = case_dir / "kernel-summary.csv"
    trace = case_dir / "kernel-trace.csv"
    for report_name, destination in (
        ("cuda_gpu_kern_sum", summary),
        ("cuda_gpu_trace", trace),
    ):
        completed = subprocess.run(
            [
                arguments.nsys,
                "stats",
                "--force-export=true",
                "--report",
                report_name,
                "--format",
                "csv",
                str(report),
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        destination.write_text(completed.stdout, encoding="utf-8")
        if completed.returncode != 0:
            raise RuntimeError(f"nsys stats failed: {case['case_id']}")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    validate_driver_metadata(
        metadata,
        stimulus=stimulus,
        capture_contract=capture,
        memory_contract=memory,
        target=manifest["target"],
    )
    repetitions = int(capture["measurement_repetitions"])
    store_symbol = STORE_SYMBOLS[int(stimulus["semantic_access_bytes"])]
    zero_stats = read_cupti_kernel_statistics(
        summary,
        trace,
        expected_instances=repetitions,
        expected_kernel_name=ZERO_SYMBOL,
    )
    store_stats = read_cupti_kernel_statistics(
        summary,
        trace,
        expected_instances=repetitions,
        expected_kernel_name=store_symbol,
    )
    names = read_trace_order(trace, {ZERO_SYMBOL, store_symbol})
    if names != expected_trace_order(repetitions, store_symbol):
        raise ValueError("CUPTI trace does not match the frozen AB/BA order")
    if not _same_physical_launch(
        dict(zero_stats.launch_signature), dict(store_stats.launch_signature)
    ):
        raise ValueError("zero/store physical launch signatures differ")
    raw_tuples = []
    for repetition, (zero_s, store_s) in enumerate(
        zip(zero_stats.durations_s, store_stats.durations_s, strict=True)
    ):
        observation = {
            "stimulus_digest": stimulus["stimulus_digest"],
            "dataset_role": case["role"],
            "gpu_uuid": gpu_uuid,
            "replication_label": arguments.replication_label,
            "repetition": repetition,
            "run_identity_digest": run_identity_digest,
        }
        raw_tuples.append(
            {
                "repetition": repetition,
                "observation_identity_digest": stable_json_digest(observation),
                "zero_activity_s": zero_s,
                "store_activity_s": store_s,
            }
        )
    result = {
        "schema_version": "h200-transfer-result/v1",
        "status": "comparable",
        "case_id": case["case_id"],
        "case_spec_digest": case["case_spec_digest"],
        "dataset_role": case["role"],
        "fit_allowed": case["fit_allowed"],
        "stimulus": stimulus,
        "run_identity_digest": run_identity_digest,
        "gpu_uuid": gpu_uuid,
        "replication_label": arguments.replication_label,
        "compiled_symbols": {"zero": ZERO_SYMBOL, "store": store_symbol},
        "dynamic_shared_bytes_per_cta": metadata["dynamic_shared_bytes_per_cta"],
        "zero_measurement": asdict(zero_stats),
        "store_measurement": asdict(store_stats),
        "raw_observation_tuples": raw_tuples,
        "memory_evidence": {
            name: metadata[name]
            for name in (
                "allocation_bytes",
                "free_memory_before_bytes",
                "free_memory_after_release_bytes",
                "free_memory_reserve_bytes",
                "output_budget_bytes",
                "output_released",
                "launch_base_offsets_bytes",
                "launch_pitch_bytes",
                "intervals_disjoint",
            )
        },
        "wall_time_s": time.monotonic() - started,
        "artifact_sha256": {
            "nsys_report": file_sha256(report),
            "metadata": file_sha256(metadata_path),
            "summary": file_sha256(summary),
            "trace": file_sha256(trace),
            "gpu_monitor": file_sha256(monitor_path),
        },
    }
    result["result_digest"] = stable_json_digest(result)
    _write(case_dir / "result.json", result)
    return result


def _validate_resumed_result(
    value: dict[str, Any], *, case: dict[str, Any], case_dir: Path, run_digest: str
) -> None:
    payload = {key: item for key, item in value.items() if key != "result_digest"}
    if value.get("result_digest") != stable_json_digest(payload):
        raise ValueError("resumed transfer result digest drifted")
    if value.get("status") != "comparable" or value.get("case_id") != case["case_id"]:
        raise ValueError("resumed transfer result identity drifted")
    if value.get("case_spec_digest") != case["case_spec_digest"]:
        raise ValueError("resumed transfer case specification drifted")
    if value.get("run_identity_digest") != run_digest:
        raise ValueError("resumed transfer run identity drifted")
    if (
        value.get("dataset_role") != case["role"]
        or value.get("fit_allowed") is not case["fit_allowed"]
    ):
        raise ValueError("resumed transfer role contract drifted")
    if value.get("stimulus") != case["stimulus"]:
        raise ValueError("resumed transfer stimulus drifted")
    tuples = value.get("raw_observation_tuples")
    if not isinstance(tuples, list) or not tuples:
        raise ValueError("resumed transfer observations are missing")
    observation_ids = [item.get("observation_identity_digest") for item in tuples]
    if None in observation_ids or len(observation_ids) != len(set(observation_ids)):
        raise ValueError("resumed transfer observation identities drifted")
    artifacts = {
        "nsys_report": "capture.nsys-rep",
        "metadata": "metadata.json",
        "summary": "kernel-summary.csv",
        "trace": "kernel-trace.csv",
        "gpu_monitor": "gpu-monitor.json",
    }
    recorded = value.get("artifact_sha256")
    if not isinstance(recorded, dict) or set(recorded) != set(artifacts):
        raise ValueError("resumed transfer artifact inventory drifted")
    for role, name in artifacts.items():
        path = case_dir / name
        if not path.is_file() or recorded[role] != file_sha256(path):
            raise ValueError(f"resumed transfer artifact drifted: {role}")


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
    if arguments.role != "calibration" and arguments.model_pack_manifest is None:
        parser.error("holdout and P3 collection require --model-pack-manifest")
    model_pack_sha256 = (
        file_sha256(arguments.model_pack_manifest)
        if arguments.model_pack_manifest is not None
        else None
    )
    if arguments.expected_sm_clock_mhz != manifest["target"]["sm_clock_mhz"]:
        raise ValueError("CLI SM clock differs from frozen transfer target")
    if arguments.expected_memory_clock_mhz != manifest["target"]["memory_clock_mhz"]:
        raise ValueError("CLI memory clock differs from frozen transfer target")
    program = manifest["program_contract"]
    root = Path(__file__).resolve().parents[1]
    for entry in program["files"].values():
        if file_sha256(root / entry["path"]) != entry["sha256"]:
            raise ValueError(f"shared transfer program drifted: {entry['path']}")
    if file_sha256(arguments.cuda_source) != program["files"]["cuda_source"]["sha256"]:
        raise ValueError("selected CUDA source differs from the frozen transfer source")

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
        raise ValueError("physical GPU differs from frozen transfer target")
    run_identity = {
        "schema_version": "h200-transfer-run/v1",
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
            raise ValueError("resumed transfer run identity differs")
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
        raise ValueError("transfer observation identities are not unique")
    index = {
        "schema_version": "h200-transfer-results-index/v1",
        "dataset_role": arguments.role,
        "fit_allowed": manifest["fit_allowed"],
        "inventory_digest": manifest["inventory_digest"],
        "run_identity_digest": run_identity["run_identity_digest"],
        "model_pack_sha256": model_pack_sha256,
        "result_count": len(results),
        "observation_count": len(observation_ids),
        "results": [
            {
                "case_id": result["case_id"],
                "result_digest": result["result_digest"],
            }
            for result in results
        ],
    }
    index["index_digest"] = stable_json_digest(index)
    _write(arguments.output_dir / "results-index.json", index)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
