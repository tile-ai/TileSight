"""Compile and run the frozen H200 zero-work/paired admission split."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

if __package__:
    from tools.h200_admission_split import (
        validate_admission_confirmation,
        validate_admission_split,
    )
    from tools.run_tileops_model_cupti_validation import (
        _assert_idle_locked_gpu,
        _gpu_monitor_sample,
    )
    from tools.tileops_cupti_validation import (
        file_sha256,
        read_cupti_kernel_statistics,
        retain_proven_owned_compute_pids,
        stable_json_digest,
    )
else:
    from h200_admission_split import (  # type: ignore[no-redef]
        validate_admission_confirmation,
        validate_admission_split,
    )
    from run_tileops_model_cupti_validation import (
        _assert_idle_locked_gpu,
        _gpu_monitor_sample,
    )
    from tileops_cupti_validation import (
        file_sha256,
        read_cupti_kernel_statistics,
        retain_proven_owned_compute_pids,
        stable_json_digest,
    )


def _write(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _partition_paired_cases(
    cases: list[dict[str, Any]],
    *,
    partition_count: int,
    partition_index: int,
) -> list[dict[str, Any]]:
    """Partition whole admission pairs so a paired delta never crosses GPUs."""
    if partition_count <= 0:
        raise ValueError("partition count must be positive")
    if not 0 <= partition_index < partition_count:
        raise ValueError("partition index is outside partition count")

    ordered_pair_ids = list(dict.fromkeys(item["pair_id"] for item in cases))
    selected_pair_ids = {
        pair_id
        for index, pair_id in enumerate(ordered_pair_ids)
        if index % partition_count == partition_index
    }
    return [item for item in cases if item["pair_id"] in selected_pair_ids]


def _validate_manifest(value: dict[str, Any]) -> None:
    schema = value.get("schema_version")
    if schema == "h200-admission-calibration-split/v1":
        validate_admission_split(value)
    elif schema == "h200-admission-confirmation-split/v1":
        validate_admission_confirmation(value)
    else:
        raise ValueError("unsupported H200 admission manifest schema")


def _compile_driver(arguments: argparse.Namespace) -> dict[str, Any]:
    binary = arguments.output_dir / "h200-admission-control"
    sass = arguments.output_dir / "h200-admission-control.sass"
    completed = subprocess.run(
        [
            str(arguments.nvcc),
            "-O3",
            "-std=c++17",
            "-arch=sm_90a",
            str(arguments.cuda_source),
            "-o",
            str(binary),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    (arguments.output_dir / "nvcc.stdout.log").write_text(
        completed.stdout, encoding="utf-8"
    )
    (arguments.output_dir / "nvcc.stderr.log").write_text(
        completed.stderr, encoding="utf-8"
    )
    if completed.returncode != 0:
        raise RuntimeError("nvcc failed to compile admission control")
    cuobjdump = arguments.nvcc.parent / "cuobjdump"
    dumped = subprocess.run(
        [str(cuobjdump), "--dump-sass", str(binary)],
        check=False,
        capture_output=True,
        text=True,
    )
    sass.write_text(dumped.stdout, encoding="utf-8")
    if dumped.returncode != 0:
        raise RuntimeError("cuobjdump failed for admission control")
    zero_match = re.search(
        r"Function\s*:\s*h200_zero_semantic_work(?P<body>.*?)(?:Function\s*:|\Z)",
        dumped.stdout,
        re.DOTALL,
    )
    store_match = re.search(
        r"Function\s*:\s*h200_observable_store(?P<body>.*?)(?:Function\s*:|\Z)",
        dumped.stdout,
        re.DOTALL,
    )
    if zero_match is None or store_match is None:
        raise RuntimeError("expected admission control symbols are absent from SASS")
    data_op = re.compile(r"\b(?:LDG|STG|LDS|STS|LDGSTS|ATOM|RED|TMA|CP\.ASYNC)\b")
    if data_op.search(zero_match.group("body")):
        raise RuntimeError("zero-semantic-work SASS contains a data-memory instruction")
    if not re.search(r"\bSTG\b", store_match.group("body")):
        raise RuntimeError("observable-store SASS has no global store")
    version = subprocess.run(
        [str(arguments.nvcc), "--version"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return {
        "binary": binary,
        "sass": sass,
        "cuda_source_sha256": file_sha256(arguments.cuda_source),
        "binary_sha256": file_sha256(binary),
        "sass_sha256": file_sha256(sass),
        "nvcc_version": version.strip(),
        "zero_work_sass_has_data_memory_instruction": False,
        "observable_store_sass_has_global_store": True,
    }


def _wait_for_idle_locked_gpu(
    arguments: argparse.Namespace,
    *,
    stable_seconds: float,
) -> dict[str, Any]:
    stable_since: float | None = None
    latest: dict[str, Any] | None = None
    deadline = time.monotonic() + arguments.idle_wait_timeout_seconds
    while time.monotonic() < deadline:
        try:
            latest = _assert_idle_locked_gpu(
                arguments.device,
                arguments.expected_sm_clock_mhz,
                arguments.expected_memory_clock_mhz,
            )
        except RuntimeError:
            stable_since = None
        else:
            now = time.monotonic()
            if stable_since is None:
                stable_since = now
            if now - stable_since >= stable_seconds:
                assert latest is not None
                return latest
        time.sleep(0.25)
    raise RuntimeError(f"physical GPU {arguments.device} did not become stably idle")


def _run_case(
    *,
    case: dict[str, Any],
    case_dir: Path,
    arguments: argparse.Namespace,
    binary: Path,
    run_identity_digest: str,
) -> dict[str, Any]:
    case_dir.mkdir(parents=True, exist_ok=False)
    prefix = case_dir / "capture"
    metadata = case_dir / "metadata.json"
    stdout_path = case_dir / "stdout.log"
    stderr_path = case_dir / "stderr.log"
    parameters = case["parameters"]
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
        str(parameters["active_ctas"]),
        "--threads",
        str(parameters["threads_per_cta"]),
        "--requested-resident-ctas-per-sm",
        str(parameters["requested_resident_ctas_per_sm"]),
        "--body",
        str(parameters["body"]),
        "--warmup",
        str(arguments.warmup),
        "--iterations",
        str(arguments.captures),
        "--metadata-output",
        str(metadata),
    ]
    environment = dict(os.environ)
    environment["CUDA_VISIBLE_DEVICES"] = str(arguments.device)
    started = time.monotonic()
    samples: list[dict[str, Any]] = []
    owned_compute_pids: set[int] = set()
    with stdout_path.open("w", encoding="utf-8") as stdout, stderr_path.open(
        "w", encoding="utf-8"
    ) as stderr:
        process = subprocess.Popen(command, env=environment, stdout=stdout, stderr=stderr)
        deadline = started + arguments.case_timeout_seconds
        while process.poll() is None:
            if time.monotonic() >= deadline:
                process.kill()
                process.wait()
                raise TimeoutError(f"admission capture timed out: {case['case_id']}")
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
        raise RuntimeError(f"nsys returned {process.returncode}: {case['case_id']}")
    monitor = {
        "schema_version": "h200-calibration-gpu-monitor/v1",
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
    metadata_value = json.loads(metadata.read_text(encoding="utf-8"))
    expected_symbol = (
        "h200_zero_semantic_work"
        if parameters["body"] == "zero_semantic_work"
        else "h200_observable_store"
    )
    if (
        metadata_value.get("schema_version") != "h200-admission-control-cupti/v1"
        or metadata_value.get("body") != parameters["body"]
        or metadata_value.get("grid_ctas") != parameters["active_ctas"]
        or metadata_value.get("threads_per_cta") != parameters["threads_per_cta"]
        or metadata_value.get("requested_resident_ctas_per_sm")
        != parameters["requested_resident_ctas_per_sm"]
        or metadata_value.get("observed_resident_ctas_per_sm")
        != parameters["requested_resident_ctas_per_sm"]
        or metadata_value.get("exact_kernel_symbol") != expected_symbol
    ):
        raise ValueError(f"driver metadata does not match frozen case: {case['case_id']}")
    statistics = read_cupti_kernel_statistics(
        summary,
        trace,
        expected_instances=arguments.captures,
        expected_kernel_name=expected_symbol,
    )
    value = {
        "schema_version": "h200-admission-calibration-result/v1",
        "status": "comparable",
        "case_id": case["case_id"],
        "case_spec_digest": case["case_spec_digest"],
        "pair_id": case["pair_id"],
        "body": parameters["body"],
        "run_identity_digest": run_identity_digest,
        "gpu_uuid": samples[0]["gpu_state"]["uuid"],
        "compiled_symbol": expected_symbol,
        "dynamic_shared_bytes_per_cta": metadata_value[
            "dynamic_shared_bytes_per_cta"
        ],
        "measurement": asdict(statistics),
        "wall_time_s": time.monotonic() - started,
        "artifact_sha256": {
            "nsys_report": file_sha256(report),
            "metadata": file_sha256(metadata),
            "summary": file_sha256(summary),
            "trace": file_sha256(trace),
            "gpu_monitor": file_sha256(monitor_path),
        },
    }
    value["result_digest"] = stable_json_digest(value)
    _write(case_dir / "result.json", value)
    return value


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--cuda-source", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument("--expected-sm-clock-mhz", type=int, default=1500)
    parser.add_argument("--expected-memory-clock-mhz", type=int, default=3201)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--captures", type=int, default=20)
    parser.add_argument("--partition-count", type=int, default=1)
    parser.add_argument("--partition-index", type=int, default=0)
    parser.add_argument("--case-timeout-seconds", type=float, default=300.0)
    parser.add_argument("--gpu-monitor-interval-seconds", type=float, default=0.2)
    parser.add_argument("--initial-stable-idle-seconds", type=float, default=60.0)
    parser.add_argument("--inter-case-stable-idle-seconds", type=float, default=0.75)
    parser.add_argument("--idle-wait-timeout-seconds", type=float, default=3600.0)
    parser.add_argument("--nsys", default="nsys")
    parser.add_argument("--nvcc", type=Path, default=Path("/usr/local/cuda/bin/nvcc"))
    parser.add_argument("--resume", action="store_true")
    arguments = parser.parse_args()
    if arguments.partition_count <= 0:
        parser.error("partition count must be positive")
    if not 0 <= arguments.partition_index < arguments.partition_count:
        parser.error("partition index is outside partition count")
    if arguments.initial_stable_idle_seconds < 0:
        parser.error("initial stable idle duration must be non-negative")
    if arguments.inter_case_stable_idle_seconds < 0:
        parser.error("inter-case stable idle duration must be non-negative")
    if arguments.idle_wait_timeout_seconds <= 0:
        parser.error("idle wait timeout must be positive")
    split = json.loads(arguments.split_manifest.read_text(encoding="utf-8"))
    _validate_manifest(split)
    cases = _partition_paired_cases(
        split["cases"],
        partition_count=arguments.partition_count,
        partition_index=arguments.partition_index,
    )
    if arguments.output_dir.exists() and not arguments.resume:
        parser.error("--output-dir must be fresh unless --resume is supplied")
    arguments.output_dir.mkdir(parents=True, exist_ok=True)
    compilation_path = arguments.output_dir / "compilation.json"
    if arguments.resume and compilation_path.is_file():
        compilation = json.loads(compilation_path.read_text(encoding="utf-8"))
        binary = arguments.output_dir / "h200-admission-control"
        if not binary.is_file() or compilation["binary_sha256"] != file_sha256(binary):
            raise ValueError("resume admission binary does not match compilation evidence")
    else:
        compilation = _compile_driver(arguments)
        binary = compilation.pop("binary")
        compilation.pop("sass")
        compilation["schema_version"] = "h200-admission-compilation/v1"
        compilation["compilation_digest"] = stable_json_digest(compilation)
        _write(compilation_path, compilation)
    gpu = _wait_for_idle_locked_gpu(
        arguments,
        stable_seconds=arguments.initial_stable_idle_seconds,
    )
    run_identity = {
        "schema_version": "h200-admission-calibration-run/v1",
        "split_manifest_sha256": file_sha256(arguments.split_manifest),
        "split_inventory_digest": split["inventory_digest"],
        "cuda_source_sha256": file_sha256(arguments.cuda_source),
        "runner_sha256": file_sha256(Path(__file__)),
        "compilation_digest": compilation["compilation_digest"],
        "device": arguments.device,
        "gpu_uuid": gpu["uuid"],
        "sm_clock_mhz": arguments.expected_sm_clock_mhz,
        "memory_clock_mhz": arguments.expected_memory_clock_mhz,
        "warmup": arguments.warmup,
        "captures": arguments.captures,
        "initial_stable_idle_seconds": arguments.initial_stable_idle_seconds,
        "inter_case_stable_idle_seconds": arguments.inter_case_stable_idle_seconds,
        "idle_wait_timeout_seconds": arguments.idle_wait_timeout_seconds,
        "partition_count": arguments.partition_count,
        "partition_index": arguments.partition_index,
        "case_ids": [item["case_id"] for item in cases],
    }
    run_identity["run_identity_digest"] = stable_json_digest(run_identity)
    identity_path = arguments.output_dir / "run-identity.json"
    if identity_path.exists():
        if json.loads(identity_path.read_text(encoding="utf-8")) != run_identity:
            raise ValueError("resume identity does not match the frozen admission run")
    else:
        _write(identity_path, run_identity)
    results = []
    for case in cases:
        case_dir = arguments.output_dir / case["case_id"].replace(".", "-")
        result_path = case_dir / "result.json"
        if arguments.resume and result_path.is_file():
            results.append(json.loads(result_path.read_text(encoding="utf-8")))
            continue
        try:
            _wait_for_idle_locked_gpu(
                arguments,
                stable_seconds=arguments.inter_case_stable_idle_seconds,
            )
            result = _run_case(
                case=case,
                case_dir=case_dir,
                arguments=arguments,
                binary=binary,
                run_identity_digest=run_identity["run_identity_digest"],
            )
        except Exception as error:  # noqa: BLE001 - failure is durable evidence
            result = {
                "schema_version": "h200-admission-calibration-result/v1",
                "status": "failed",
                "case_id": case["case_id"],
                "case_spec_digest": case["case_spec_digest"],
                "pair_id": case["pair_id"],
                "body": case["parameters"]["body"],
                "run_identity_digest": run_identity["run_identity_digest"],
                "error_type": type(error).__name__,
                "error": str(error),
            }
            result["result_digest"] = stable_json_digest(result)
            _write(case_dir / "result.json", result)
        results.append(result)
        index = {
            "schema_version": "h200-admission-calibration-index/v1",
            "complete": False,
            "expected_case_count": len(cases),
            "completed_case_count": len(results),
            "results": results,
        }
        _write(arguments.output_dir / "index.json", index)
        if result["status"] != "comparable":
            return 1
    index = {
        "schema_version": "h200-admission-calibration-index/v1",
        "complete": True,
        "expected_case_count": len(cases),
        "completed_case_count": len(results),
        "results": results,
    }
    index["index_digest"] = stable_json_digest(index)
    _write(arguments.output_dir / "index.json", index)
    return 0 if all(item["status"] == "comparable" for item in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
