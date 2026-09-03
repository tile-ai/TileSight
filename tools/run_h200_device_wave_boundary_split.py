"""Run the frozen device-wave calibration split with formal CUPTI capture."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

if __package__:
    from tools.h200_calibration_split import validate_calibration_split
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
    from h200_calibration_split import validate_calibration_split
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


def _kernel_symbol(source: Path) -> str:
    names = re.findall(
        r'extern\s+"C"\s+__global__\s+void\s+(?:__launch_bounds__\([^)]*\)\s+)?'
        r'([A-Za-z_]\w*)\s*\(',
        source.read_text(encoding="utf-8"),
    )
    unique = tuple(dict.fromkeys(names))
    if len(unique) != 1:
        raise ValueError(f"expected one generated CUDA symbol, found {unique!r}")
    return unique[0]


def _wait_for_idle_locked_gpu(arguments: argparse.Namespace) -> None:
    """Require several consecutive idle observations between nsys processes."""

    consecutive = 0
    deadline = time.monotonic() + 60.0
    while time.monotonic() < deadline:
        try:
            _assert_idle_locked_gpu(
                arguments.device,
                arguments.expected_sm_clock_mhz,
                arguments.expected_memory_clock_mhz,
            )
        except RuntimeError:
            consecutive = 0
        else:
            consecutive += 1
            if consecutive == 3:
                return
        time.sleep(0.25)
    raise RuntimeError(f"physical GPU {arguments.device} did not become stably idle")


def _run_case(
    *,
    case: dict[str, Any],
    case_dir: Path,
    arguments: argparse.Namespace,
    run_identity_digest: str,
) -> dict[str, Any]:
    case_dir.mkdir(parents=True, exist_ok=False)
    prefix = case_dir / "capture"
    metadata = case_dir / "metadata.json"
    source = case_dir / "kernel.cu"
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
        sys.executable,
        str(arguments.driver),
        "--grid-ctas",
        str(parameters["active_ctas"]),
        "--threads",
        str(parameters["threads_per_cta"]),
        "--requested-resident-ctas-per-sm",
        str(parameters["requested_resident_ctas_per_sm"]),
        "--warmup",
        str(arguments.warmup),
        "--iterations",
        str(arguments.captures),
        "--metadata-output",
        str(metadata),
        "--kernel-source-output",
        str(source),
    ]
    environment = dict(os.environ)
    environment.update(
        {
            "CUDA_VISIBLE_DEVICES": str(arguments.device),
            "PYTHONPATH": os.pathsep.join(
                [str(arguments.adapter_root / "src"), str(arguments.adapter_root / "tools")]
            ),
            "TILELANG_DISABLE_CACHE": "1",
        }
    )
    started = time.monotonic()
    samples: list[dict[str, Any]] = []
    owned_compute_pids: set[int] = set()
    with stdout_path.open("w", encoding="utf-8") as stdout, stderr_path.open(
        "w", encoding="utf-8"
    ) as stderr:
        process = subprocess.Popen(
            command, env=environment, stdout=stdout, stderr=stderr
        )
        deadline = started + arguments.case_timeout_seconds
        while process.poll() is None:
            if time.monotonic() >= deadline:
                process.kill()
                process.wait()
                raise TimeoutError(f"wave-boundary capture timed out: {case['case_id']}")
            sample = _gpu_monitor_sample(
                device=arguments.device,
                root_pid=process.pid,
                expected_sm_clock_mhz=arguments.expected_sm_clock_mhz,
                expected_memory_clock_mhz=arguments.expected_memory_clock_mhz,
            )
            # Nsight can reparent its short-lived target immediately before the
            # target disappears from nvidia-smi.  A PID already proven to be a
            # descendant remains owned for this one capture; an unseen PID is
            # still rejected as foreign.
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
    _write(case_dir / "gpu-monitor.json", monitor)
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
    symbol = _kernel_symbol(source)
    statistics = read_cupti_kernel_statistics(
        summary,
        trace,
        expected_instances=arguments.captures,
        expected_kernel_name=symbol,
    )
    metadata_value = json.loads(metadata.read_text(encoding="utf-8"))
    if (
        metadata_value.get("grid_ctas") != parameters["active_ctas"]
        or metadata_value.get("threads_per_cta") != parameters["threads_per_cta"]
        or metadata_value.get("requested_resident_ctas_per_sm")
        != parameters["requested_resident_ctas_per_sm"]
    ):
        raise ValueError(f"driver metadata does not match frozen case: {case['case_id']}")
    value = {
        "schema_version": "h200-device-wave-boundary-result/v1",
        "status": "comparable",
        "case_id": case["case_id"],
        "case_spec_digest": case["case_spec_digest"],
        "run_identity_digest": run_identity_digest,
        "gpu_uuid": samples[0]["gpu_state"]["uuid"],
        "compiled_symbol": symbol,
        "generated_source_sha256": file_sha256(source),
        "measurement": asdict(statistics),
        "wall_time_s": time.monotonic() - started,
        "artifact_sha256": {
            "nsys_report": file_sha256(report),
            "metadata": file_sha256(metadata),
            "summary": file_sha256(summary),
            "trace": file_sha256(trace),
            "gpu_monitor": file_sha256(case_dir / "gpu-monitor.json"),
        },
    }
    value["result_digest"] = stable_json_digest(value)
    _write(case_dir / "result.json", value)
    return value


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--adapter-root", type=Path, required=True)
    parser.add_argument("--driver", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument("--expected-sm-clock-mhz", type=int, default=1500)
    parser.add_argument("--expected-memory-clock-mhz", type=int, default=3201)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--captures", type=int, default=20)
    parser.add_argument("--partition-count", type=int, default=1)
    parser.add_argument("--partition-index", type=int, default=0)
    parser.add_argument("--case-timeout-seconds", type=float, default=900.0)
    parser.add_argument("--gpu-monitor-interval-seconds", type=float, default=0.2)
    parser.add_argument("--nsys", default="nsys")
    parser.add_argument("--resume", action="store_true")
    arguments = parser.parse_args()
    if not 0 <= arguments.partition_index < arguments.partition_count:
        parser.error("partition index is outside partition count")
    split = json.loads(arguments.split_manifest.read_text(encoding="utf-8"))
    validate_calibration_split(split)
    candidates = [
        item for item in split["cases"] if item["experiment"] == "device_wave_boundary"
    ]
    cases = [
        item
        for index, item in enumerate(candidates)
        if index % arguments.partition_count == arguments.partition_index
    ]
    if arguments.output_dir.exists() and not arguments.resume:
        parser.error("--output-dir must be fresh unless --resume is supplied")
    arguments.output_dir.mkdir(parents=True, exist_ok=True)
    gpu = _assert_idle_locked_gpu(
        arguments.device,
        arguments.expected_sm_clock_mhz,
        arguments.expected_memory_clock_mhz,
    )
    run_identity = {
        "schema_version": "h200-device-wave-boundary-run/v1",
        "split_manifest_sha256": file_sha256(arguments.split_manifest),
        "split_inventory_digest": split["inventory_digest"],
        "driver_sha256": file_sha256(arguments.driver),
        "runner_sha256": file_sha256(Path(__file__)),
        "device": arguments.device,
        "gpu_uuid": gpu["uuid"],
        "sm_clock_mhz": arguments.expected_sm_clock_mhz,
        "memory_clock_mhz": arguments.expected_memory_clock_mhz,
        "warmup": arguments.warmup,
        "captures": arguments.captures,
        "partition_count": arguments.partition_count,
        "partition_index": arguments.partition_index,
        "case_ids": [item["case_id"] for item in cases],
    }
    run_identity["run_identity_digest"] = stable_json_digest(run_identity)
    identity_path = arguments.output_dir / "run-identity.json"
    if identity_path.exists():
        if json.loads(identity_path.read_text(encoding="utf-8")) != run_identity:
            raise ValueError("resume identity does not match the frozen run")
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
            _wait_for_idle_locked_gpu(arguments)
            result = _run_case(
                case=case,
                case_dir=case_dir,
                arguments=arguments,
                run_identity_digest=run_identity["run_identity_digest"],
            )
        except Exception as error:  # noqa: BLE001 - failure is durable evidence
            result = {
                "schema_version": "h200-device-wave-boundary-result/v1",
                "status": "failed",
                "case_id": case["case_id"],
                "case_spec_digest": case["case_spec_digest"],
                "run_identity_digest": run_identity["run_identity_digest"],
                "error_type": type(error).__name__,
                "error": str(error),
            }
            result["result_digest"] = stable_json_digest(result)
            _write(case_dir / "result.json", result)
        results.append(result)
        index = {
            "schema_version": "h200-device-wave-boundary-index/v1",
            "complete": False,
            "expected_case_count": len(cases),
            "completed_case_count": len(results),
            "results": results,
        }
        _write(arguments.output_dir / "index.json", index)
    index = {
        "schema_version": "h200-device-wave-boundary-index/v1",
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
