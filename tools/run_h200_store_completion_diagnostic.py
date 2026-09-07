"""Capture the frozen H200 store-completion diagnostic on one GPU."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import shutil
import subprocess
import time
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path
from typing import Any

if __package__:
    from tools.h200_direct_store_v4_1_inventory import portable_text_sha256
    from tools.h200_store_completion_diagnostic_inventory import (
        COUNTER_METRICS,
        GPU_ASSIGNMENTS,
        build_manifest,
        validate_manifest,
    )
    from tools.h200_transfer_calibration_contract import (
        read_trace_order,
        sass_function,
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
    from h200_direct_store_v4_1_inventory import portable_text_sha256
    from h200_store_completion_diagnostic_inventory import (
        COUNTER_METRICS,
        GPU_ASSIGNMENTS,
        build_manifest,
        validate_manifest,
    )
    from h200_transfer_calibration_contract import read_trace_order, sass_function
    from run_h200_admission_split import _wait_for_idle_locked_gpu
    from run_tileops_model_cupti_validation import _gpu_monitor_sample
    from tileops_cupti_validation import (
        file_sha256,
        read_cupti_kernel_statistics,
        retain_proven_owned_compute_pids,
        stable_json_digest,
    )


STORE_SYMBOL = "h200_store_completion_store"
DRAIN_SYMBOL = "h200_store_completion_drain"
PRECONDITION_SYMBOL = "h200_store_completion_clean_precondition"
ZERO_SYMBOL = "h200_store_completion_zero"


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"JSON root must be an object: {path}")
    return value


def _write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def _load_manifest(path: Path) -> dict[str, Any]:
    observed = _read(path)
    validate_manifest(observed)
    if observed != build_manifest():
        raise ValueError("selected diagnostic manifest differs from frozen builder")
    return observed


def _verify_source_and_sass(source_text: str, sass_text: str) -> dict[str, Any]:
    normalized = re.sub(r"\s+", " ", source_text)
    for fact in (
        "round * participating_threads + threadIdx.x",
        "blockIdx.x) * total_access_count + logical",
        "dependency_source[dependency_index]",
        "logical < vector_count",
        "precondition_input",
    ):
        if fact not in normalized:
            raise ValueError(f"diagnostic source lacks frozen fact: {fact}")
    store = sass_function(sass_text, STORE_SYMBOL)
    drain = sass_function(sass_text, DRAIN_SYMBOL)
    precondition = sass_function(sass_text, PRECONDITION_SYMBOL)
    zero = sass_function(sass_text, ZERO_SYMBOL)
    data_operation = re.compile(
        r"\b(?:LDG|STG|ATOM|RED|REDG|TMA|CP\.ASYNC)(?:\.|\b)"
    )
    if data_operation.search(zero):
        raise ValueError("zero-store SASS contains a data operation")
    if re.search(r"\bSTG(?:\.|\b)", store) is None:
        raise ValueError("store diagnostic SASS lacks a global store")
    if re.search(r"\b(?:LDG|ATOM|RED|TMA|CP\.ASYNC)\b", store):
        raise ValueError("store diagnostic SASS contains an undeclared data operation")
    if re.search(r"\bLDG(?:\.|\b)", drain) is None:
        raise ValueError("drain diagnostic SASS lacks dependency load")
    if re.search(r"\bSTG(?:\.|\b)", drain) is None:
        raise ValueError("drain diagnostic SASS lacks eviction-stream store")
    if re.search(r"\b(?:ATOM|RED|REDG)(?:\.|\b)", drain) is None:
        raise ValueError("drain diagnostic SASS lacks dependency sink update")
    if re.search(r"\bLDG(?:\.|\b)", precondition) is None:
        raise ValueError("precondition SASS lacks its read-only global load")
    if re.search(r"\b(?:STG|ATOM|RED|REDG)(?:\.|\b)", precondition):
        raise ValueError("precondition SASS writes global data")
    return {
        "store_global_write_verified": True,
        "zero_store_data_operation_absent": True,
        "store_undeclared_data_operation": False,
        "drain_dependency_load_verified": True,
        "drain_global_write_verified": True,
        "drain_dependency_sink_verified": True,
        "clean_precondition_global_read_verified": True,
        "clean_precondition_global_write_absent": True,
    }


def _compile(
    *, source: Path, output_dir: Path, nvcc: Path
) -> tuple[Path, dict[str, Any]]:
    binary = output_dir / "h200-store-completion-diagnostic"
    sass = output_dir / "h200-store-completion-diagnostic.sass"
    source_evidence = output_dir / "compiled-cuda-source.cu"
    shutil.copyfile(source, source_evidence)
    completed = subprocess.run(
        [
            str(nvcc),
            "-O3",
            "-std=c++17",
            "-arch=sm_90a",
            str(source_evidence),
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
        raise RuntimeError("nvcc failed to compile store-completion diagnostic")
    dumped = subprocess.run(
        [str(nvcc.parent / "cuobjdump"), "--dump-sass", str(binary)],
        check=False,
        capture_output=True,
        text=True,
    )
    sass.write_text(dumped.stdout, encoding="utf-8")
    if dumped.returncode != 0:
        raise RuntimeError("cuobjdump failed for store-completion diagnostic")
    sass_facts = _verify_source_and_sass(
        source_evidence.read_text(encoding="utf-8"), dumped.stdout
    )
    version = subprocess.run(
        [str(nvcc), "--version"], check=True, capture_output=True, text=True
    ).stdout.strip()
    payload = {
        "schema_version": "h200-store-completion-compilation/v1",
        "cuda_source_raw_sha256": file_sha256(source_evidence),
        "cuda_source_canonical_sha256": portable_text_sha256(source_evidence),
        "cuda_source_evidence_filename": source_evidence.name,
        "binary_sha256": file_sha256(binary),
        "sass_sha256": file_sha256(sass),
        "nvcc_version": version,
        **sass_facts,
    }
    evidence = {**payload, "compilation_digest": stable_json_digest(payload)}
    _write(output_dir / "compilation.json", evidence)
    return binary, evidence


def _validate_external_tools(
    *, manifest: Mapping[str, Any], nsys: str, ncu: Path
) -> dict[str, Any]:
    contract = manifest["program_contract"]["external_tools"]
    nsys_version = subprocess.run(
        [nsys, "--version"], check=True, capture_output=True, text=True
    ).stdout.strip()
    ncu_version = subprocess.run(
        [str(ncu), "--version"], check=True, capture_output=True, text=True
    ).stdout.strip()
    if contract["nsys_version"] not in nsys_version:
        raise ValueError("Nsight Systems version differs from diagnostic contract")
    if contract["ncu_version"] not in ncu_version:
        raise ValueError("Nsight Compute version differs from diagnostic contract")
    metrics = subprocess.run(
        [str(ncu), "--query-metrics", "--chip", contract["ncu_chip"]],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    missing = [
        metric
        for metric in manifest["capture_contract"]["counter_metrics"]
        if metric.removesuffix(".sum") not in metrics
    ]
    if missing:
        raise ValueError(f"Nsight Compute lacks frozen metrics: {missing}")
    return {
        "nsys_version": nsys_version,
        "ncu_version": ncu_version,
        "counter_metrics_available": True,
    }


def _driver_command(
    *,
    binary: Path,
    case: dict[str, Any],
    manifest: dict[str, Any],
    metadata_path: Path,
    warmup: int,
    repetitions: int,
) -> list[str]:
    stimulus = case["stimulus"]
    return [
        str(binary),
        "--control",
        stimulus["control"],
        "--grid-ctas",
        str(stimulus["grid_ctas"]),
        "--block-threads",
        str(stimulus["block_threads"]),
        "--participating-threads",
        str(stimulus["participating_threads"]),
        "--total-access-count",
        str(stimulus["total_access_count"]),
        "--requested-resident-ctas-per-sm",
        str(stimulus["requested_resident_ctas_per_sm"]),
        "--warmup",
        str(warmup),
        "--repetitions",
        str(repetitions),
        "--drain-bytes",
        str(stimulus["drain_stream_bytes"]),
        "--precondition-bytes",
        str(manifest["memory_contract"]["precondition_stream_bytes"]),
        "--host-quiescence-ms",
        str(manifest["capture_contract"]["host_quiescence_ms_per_observation"]),
        "--output-budget-bytes",
        str(manifest["memory_contract"]["output_budget_bytes"]),
        "--free-memory-reserve-bytes",
        str(manifest["memory_contract"]["free_memory_reserve_bytes"]),
        "--metadata-output",
        str(metadata_path),
    ]


def _run_monitored(
    *,
    command: list[str],
    stdout_path: Path,
    stderr_path: Path,
    arguments: argparse.Namespace,
    timeout_seconds: float,
) -> dict[str, Any]:
    environment = dict(os.environ)
    environment["CUDA_VISIBLE_DEVICES"] = str(arguments.device)
    samples: list[dict[str, Any]] = []
    owned_compute_pids: set[int] = set()
    started = time.monotonic()
    with (
        stdout_path.open("w", encoding="utf-8") as stdout,
        stderr_path.open("w", encoding="utf-8") as stderr,
    ):
        process = subprocess.Popen(
            command, env=environment, stdout=stdout, stderr=stderr
        )
        deadline = started + timeout_seconds
        while process.poll() is None:
            if time.monotonic() >= deadline:
                process.kill()
                process.wait()
                raise TimeoutError(f"diagnostic capture timed out: {command[0]}")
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
        tail = stderr_path.read_text(encoding="utf-8", errors="replace")[-4000:]
        raise RuntimeError(f"diagnostic command returned {process.returncode}: {tail}")
    if not samples or any(sample["foreign_compute_pids"] for sample in samples):
        raise RuntimeError("GPU isolation failed during diagnostic capture")
    if not all(sample["clock_valid"] for sample in samples):
        raise RuntimeError("GPU clock contract failed during diagnostic capture")
    payload = {
        "schema_version": "h200-store-completion-gpu-monitor/v1",
        "interval_seconds": arguments.gpu_monitor_interval_seconds,
        "samples": samples,
    }
    return {**payload, "monitor_digest": stable_json_digest(payload)}


def _expected_symbols(control: str) -> tuple[str, ...]:
    if control == "default-store":
        return (STORE_SYMBOL,)
    if control == "zero-store":
        return (ZERO_SYMBOL,)
    if control == "drain-only":
        return (ZERO_SYMBOL, DRAIN_SYMBOL)
    return (STORE_SYMBOL, DRAIN_SYMBOL)


def _parse_ncu_csv(path: Path, symbols: tuple[str, ...]) -> dict[str, dict[str, float]]:
    lines = path.read_text(encoding="utf-8-sig", errors="strict").splitlines()
    try:
        header = next(
            index
            for index, line in enumerate(lines)
            if "Kernel Name" in line and "Metric Name" in line
        )
    except StopIteration as error:
        raise ValueError("Nsight Compute CSV lacks a raw metric header") from error
    rows = list(csv.DictReader(lines[header:]))
    result = {symbol: {} for symbol in symbols}
    for row in rows:
        kernel = row.get("Kernel Name", "")
        symbol = next((item for item in symbols if item in kernel), None)
        metric = row.get("Metric Name", "")
        if symbol is None or metric not in COUNTER_METRICS:
            continue
        raw = row.get("Metric Value", "").replace(",", "").strip()
        try:
            value = float(raw)
        except ValueError as error:
            raise ValueError(f"non-numeric Nsight Compute metric: {raw!r}") from error
        if row.get("Metric Unit", "").strip().lower() != "sector":
            raise ValueError(f"unexpected Nsight Compute metric unit for {metric}")
        if metric in result[symbol]:
            raise ValueError(f"duplicate Nsight Compute metric row: {symbol}/{metric}")
        result[symbol][metric] = value
    expected_metrics = set(COUNTER_METRICS)
    for symbol, values in result.items():
        if set(values) != expected_metrics:
            raise ValueError(f"missing Nsight Compute metrics for {symbol}")
        if any(value < 0 or not math.isfinite(value) for value in values.values()):
            raise ValueError(f"invalid Nsight Compute metric for {symbol}")
    return result


def _trace_rows(path: Path) -> list[dict[str, str]]:
    lines = path.read_text(encoding="utf-8-sig", errors="strict").splitlines()
    try:
        header = next(
            index for index, line in enumerate(lines) if line.startswith("Start (ns)")
        )
    except StopIteration as error:
        raise ValueError("diagnostic CUPTI trace lacks a kernel header") from error
    return list(csv.DictReader(lines[header:]))


def derive_duration_evidence(
    *,
    summary: Path,
    trace: Path,
    symbols: tuple[str, ...],
    repetitions: int,
    stimulus_digest: str,
    gpu_uuid: str,
    run_identity_digest: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Rebuild target durations and elapsed sequences from raw CUPTI CSV."""

    statistics = {
        symbol: read_cupti_kernel_statistics(
            summary,
            trace,
            expected_instances=repetitions,
            expected_kernel_name=symbol,
        )
        for symbol in symbols
    }
    expected_order = [
        symbol
        for _ in range(repetitions)
        for symbol in (PRECONDITION_SYMBOL, *symbols)
    ]
    if read_trace_order(trace, {PRECONDITION_SYMBOL, *symbols}) != expected_order:
        raise ValueError("diagnostic CUPTI trace order drifted")
    rows = _trace_rows(trace)
    if len(rows) != len(expected_order):
        raise ValueError("diagnostic CUPTI trace cardinality drifted")
    width = 1 + len(symbols)
    raw = []
    for repetition in range(repetitions):
        group = rows[repetition * width : (repetition + 1) * width]
        target = group[1:]
        symbol_durations = {
            row["Name"]: float(row["Duration (ns)"]) * 1.0e-9 for row in target
        }
        first_start_ns = float(target[0]["Start (ns)"])
        final_end_ns = float(target[-1]["Start (ns)"]) + float(
            target[-1]["Duration (ns)"]
        )
        identity = {
            "stimulus_digest": stimulus_digest,
            "gpu_uuid": gpu_uuid,
            "kind": "duration",
            "repetition": repetition,
            "run_identity_digest": run_identity_digest,
        }
        raw.append(
            {
                "repetition": repetition,
                "observation_identity_digest": stable_json_digest(identity),
                "symbol_durations_s": symbol_durations,
                "kernel_activity_sum_s": sum(symbol_durations.values()),
                "sequence_elapsed_s": (final_end_ns - first_start_ns) * 1.0e-9,
            }
        )
    return ({symbol: asdict(value) for symbol, value in statistics.items()}, raw)


def _validate_metadata(
    value: dict[str, Any],
    *,
    case: dict[str, Any],
    manifest: dict[str, Any],
    warmup: int,
    repetitions: int,
) -> None:
    stimulus = case["stimulus"]
    launches = warmup + repetitions
    store_allocation = stimulus["logical_store_workset_bytes"] * launches
    drain_allocation = stimulus["drain_stream_bytes"] * launches
    precondition = manifest["memory_contract"]["precondition_stream_bytes"]
    expected = {
        "schema_version": "h200-store-completion-driver/v1",
        "allocation_bytes": store_allocation + drain_allocation + precondition,
        "block_threads": stimulus["block_threads"],
        "control": stimulus["control"],
        "cuda_events_used": False,
        "dependency_verified": True,
        "drain_allocation_bytes": drain_allocation,
        "drain_bytes_per_launch": stimulus["drain_stream_bytes"],
        "drain_grid_ctas": 132 * 16,
        "drain_resident_ctas_per_sm": stimulus["requested_resident_ctas_per_sm"],
        "free_memory_reserve_bytes": manifest["memory_contract"][
            "free_memory_reserve_bytes"
        ],
        "gpu_name": manifest["target"]["gpu"],
        "grid_ctas": stimulus["grid_ctas"],
        "intervals_disjoint": True,
        "measurement_repetitions": repetitions,
        "output_budget_bytes": manifest["memory_contract"]["output_budget_bytes"],
        "output_released": True,
        "participating_threads": stimulus["participating_threads"],
        "precondition_bytes_per_observation": precondition,
        "precondition_host_roundtrip": True,
        "precondition_completion_fence": manifest["capture_contract"][
            "precondition_completion_fence"
        ],
        "host_quiescence_ms_per_observation": manifest["capture_contract"][
            "host_quiescence_ms_per_observation"
        ],
        "precondition_resident_ctas_per_sm": stimulus[
            "requested_resident_ctas_per_sm"
        ],
        "requested_resident_ctas_per_sm": stimulus[
            "requested_resident_ctas_per_sm"
        ],
        "sm_count": manifest["target"]["sm_count"],
        "store_allocation_bytes": store_allocation,
        "store_bytes_per_launch": stimulus["logical_store_workset_bytes"],
        "store_resident_ctas_per_sm": stimulus["requested_resident_ctas_per_sm"],
        "total_access_count": stimulus["total_access_count"],
        "warmup_repetitions": warmup,
        "zero_resident_ctas_per_sm": stimulus["requested_resident_ctas_per_sm"],
    }
    for field, expected_value in expected.items():
        if value.get(field) != expected_value:
            raise ValueError(f"diagnostic driver metadata mismatch: {field}")
    if int(value.get("dynamic_shared_bytes_per_cta", -1)) < 0:
        raise ValueError("diagnostic metadata lacks dynamic shared memory")
    if int(value.get("free_memory_before_bytes", 0)) < int(
        value["allocation_bytes"]
    ) + int(value["free_memory_reserve_bytes"]):
        raise ValueError("diagnostic driver violated free-memory reserve")
    if int(value.get("free_memory_after_release_bytes", 0)) <= 0:
        raise ValueError("diagnostic driver lacks release evidence")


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
    duration_dir = case_dir / "duration"
    counter_dir = case_dir / "counter"
    duration_dir.mkdir()
    counter_dir.mkdir()
    capture = manifest["capture_contract"]
    control = case["stimulus"]["control"]
    symbols = _expected_symbols(control)

    duration_metadata_path = duration_dir / "metadata.json"
    prefix = duration_dir / "capture"
    duration_command = [
        arguments.nsys,
        "profile",
        "--trace=cuda,nvtx",
        "--capture-range=cudaProfilerApi",
        "--capture-range-end=stop",
        "--force-overwrite=true",
        "-o",
        str(prefix),
        *_driver_command(
            binary=binary,
            case=case,
            manifest=manifest,
            metadata_path=duration_metadata_path,
            warmup=capture["duration_warmup_repetitions"],
            repetitions=capture["duration_measurement_repetitions"],
        ),
    ]
    duration_monitor = _run_monitored(
        command=duration_command,
        stdout_path=duration_dir / "stdout.log",
        stderr_path=duration_dir / "stderr.log",
        arguments=arguments,
        timeout_seconds=arguments.case_timeout_seconds,
    )
    _write(duration_dir / "gpu-monitor.json", duration_monitor)
    report = Path(f"{prefix}.nsys-rep")
    summary = duration_dir / "kernel-summary.csv"
    trace = duration_dir / "kernel-trace.csv"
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
    duration_metadata = _read(duration_metadata_path)
    _validate_metadata(
        duration_metadata,
        case=case,
        manifest=manifest,
        warmup=capture["duration_warmup_repetitions"],
        repetitions=capture["duration_measurement_repetitions"],
    )
    repetitions = capture["duration_measurement_repetitions"]
    statistics, raw_duration = derive_duration_evidence(
        summary=summary,
        trace=trace,
        symbols=symbols,
        repetitions=repetitions,
        stimulus_digest=case["stimulus"]["stimulus_digest"],
        gpu_uuid=gpu_uuid,
        run_identity_digest=run_identity_digest,
    )

    _wait_for_idle_locked_gpu(
        arguments, stable_seconds=arguments.inter_capture_stable_idle_seconds
    )
    counter_metadata_path = counter_dir / "metadata.json"
    counter_csv = counter_dir / "ncu-raw.csv"
    counter_command = [
        str(arguments.ncu),
        "--csv",
        "--page",
        "raw",
        "--metrics",
        ",".join(capture["counter_metrics"]),
        "--replay-mode",
        capture["counter_replay_mode"],
        "--cache-control",
        capture["counter_cache_control"],
        "--clock-control",
        capture["counter_clock_control"],
        "--profile-from-start",
        "off",
        "--kernel-name-base",
        "function",
        "--kernel-name",
        "regex:^h200_store_completion_(store|drain|zero)$",
        "--launch-count",
        str(len(symbols)),
        *_driver_command(
            binary=binary,
            case=case,
            manifest=manifest,
            metadata_path=counter_metadata_path,
            warmup=0,
            repetitions=capture["counter_repetitions"],
        ),
    ]
    counter_monitor = _run_monitored(
        command=counter_command,
        stdout_path=counter_csv,
        stderr_path=counter_dir / "stderr.log",
        arguments=arguments,
        timeout_seconds=arguments.counter_timeout_seconds,
    )
    _write(counter_dir / "gpu-monitor.json", counter_monitor)
    counter_metadata = _read(counter_metadata_path)
    _validate_metadata(
        counter_metadata,
        case=case,
        manifest=manifest,
        warmup=0,
        repetitions=capture["counter_repetitions"],
    )
    counters = _parse_ncu_csv(counter_csv, symbols)
    counter_identity = {
        "stimulus_digest": case["stimulus"]["stimulus_digest"],
        "gpu_uuid": gpu_uuid,
        "kind": "counter",
        "repetition": 0,
        "run_identity_digest": run_identity_digest,
    }
    payload = {
        "schema_version": "h200-store-completion-result/v1",
        "status": "comparable",
        "case_id": case["case_id"],
        "case_spec_digest": case["case_spec_digest"],
        "fit_allowed": False,
        "stimulus": case["stimulus"],
        "run_identity_digest": run_identity_digest,
        "gpu_uuid": gpu_uuid,
        "compiled_symbols": list(symbols),
        "duration_statistics": statistics,
        "raw_duration_observations": raw_duration,
        "counter_observation": {
            "observation_identity_digest": stable_json_digest(counter_identity),
            "metrics": counters,
        },
        "artifact_sha256": {
            "nsys_report": file_sha256(report),
            "duration_metadata": file_sha256(duration_metadata_path),
            "duration_summary": file_sha256(summary),
            "duration_trace": file_sha256(trace),
            "duration_monitor": file_sha256(duration_dir / "gpu-monitor.json"),
            "ncu_csv": file_sha256(counter_csv),
            "counter_metadata": file_sha256(counter_metadata_path),
            "counter_monitor": file_sha256(counter_dir / "gpu-monitor.json"),
        },
    }
    result = {**payload, "result_digest": stable_json_digest(payload)}
    _write(case_dir / "result.json", result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--cuda-source", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument("--gpu-label", choices=tuple(GPU_ASSIGNMENTS), required=True)
    parser.add_argument("--expected-sm-clock-mhz", type=int, default=1500)
    parser.add_argument("--expected-memory-clock-mhz", type=int, default=3201)
    parser.add_argument("--case-timeout-seconds", type=float, default=900.0)
    parser.add_argument("--counter-timeout-seconds", type=float, default=1800.0)
    parser.add_argument("--gpu-monitor-interval-seconds", type=float, default=0.2)
    parser.add_argument("--initial-stable-idle-seconds", type=float, default=60.0)
    parser.add_argument("--inter-case-stable-idle-seconds", type=float, default=0.75)
    parser.add_argument("--inter-capture-stable-idle-seconds", type=float, default=0.75)
    parser.add_argument("--idle-wait-timeout-seconds", type=float, default=3600.0)
    parser.add_argument("--nsys", default="nsys")
    parser.add_argument(
        "--ncu", type=Path, default=Path("/opt/nvidia/nsight-compute/2026.1.1/ncu")
    )
    parser.add_argument("--nvcc", type=Path, default=Path("/usr/local/cuda/bin/nvcc"))
    arguments = parser.parse_args()
    manifest = _load_manifest(arguments.manifest)
    tool_evidence = _validate_external_tools(
        manifest=manifest, nsys=arguments.nsys, ncu=arguments.ncu
    )
    expected_source = manifest["program_contract"]["files"]["cuda_source"]
    if portable_text_sha256(arguments.cuda_source) != expected_source[
        "canonical_sha256"
    ]:
        raise ValueError("selected CUDA source differs from diagnostic contract")
    if arguments.output_dir.exists():
        parser.error("--output-dir must be fresh")
    arguments.output_dir.mkdir(parents=True)
    binary, compilation = _compile(
        source=arguments.cuda_source,
        output_dir=arguments.output_dir,
        nvcc=arguments.nvcc,
    )
    if manifest["program_contract"]["external_tools"][
        "nvcc_version_contains"
    ] not in compilation["nvcc_version"]:
        raise ValueError("nvcc version differs from diagnostic contract")
    _write(arguments.output_dir / "external-tools.json", tool_evidence)
    gpu = _wait_for_idle_locked_gpu(
        arguments, stable_seconds=arguments.initial_stable_idle_seconds
    )
    expected_uuid = manifest["device_contract"]["gpu_assignments"][
        arguments.gpu_label
    ]
    if gpu.get("uuid") != expected_uuid or gpu.get("name") != manifest["target"]["gpu"]:
        raise ValueError("physical GPU differs from frozen diagnostic assignment")
    run_payload = {
        "schema_version": "h200-store-completion-run/v1",
        "inventory_digest": manifest["inventory_digest"],
        "program_contract_digest": manifest["program_contract"][
            "program_contract_digest"
        ],
        "compilation_digest": compilation["compilation_digest"],
        "external_tools_digest": stable_json_digest(tool_evidence),
        "gpu_label": arguments.gpu_label,
        "gpu_uuid": gpu["uuid"],
        "device": arguments.device,
        "case_ids": [case["case_id"] for case in manifest["cases"]],
    }
    run_identity = {
        **run_payload,
        "run_identity_digest": stable_json_digest(run_payload),
    }
    _write(arguments.output_dir / "run-identity.json", run_identity)
    results = []
    for case in manifest["cases"]:
        _wait_for_idle_locked_gpu(
            arguments, stable_seconds=arguments.inter_case_stable_idle_seconds
        )
        results.append(
            _run_case(
                case=case,
                case_dir=arguments.output_dir
                / case["case_id"].replace(".", "-"),
                arguments=arguments,
                binary=binary,
                manifest=manifest,
                run_identity_digest=run_identity["run_identity_digest"],
                gpu_uuid=gpu["uuid"],
            )
        )
    duration_ids = [
        item["observation_identity_digest"]
        for result in results
        for item in result["raw_duration_observations"]
    ]
    counter_ids = [
        result["counter_observation"]["observation_identity_digest"]
        for result in results
    ]
    if len(duration_ids) != len(set(duration_ids)) or len(counter_ids) != len(
        set(counter_ids)
    ):
        raise ValueError("diagnostic observation identities are not unique")
    payload = {
        "schema_version": "h200-store-completion-results-index/v1",
        "inventory_digest": manifest["inventory_digest"],
        "run_identity_digest": run_identity["run_identity_digest"],
        "gpu_label": arguments.gpu_label,
        "gpu_uuid": gpu["uuid"],
        "result_count": len(results),
        "duration_observation_count": len(duration_ids),
        "counter_observation_count": len(counter_ids),
        "results": [
            {"case_id": item["case_id"], "result_digest": item["result_digest"]}
            for item in results
        ],
    }
    _write(
        arguments.output_dir / "results-index.json",
        {**payload, "results_index_digest": stable_json_digest(payload)},
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
