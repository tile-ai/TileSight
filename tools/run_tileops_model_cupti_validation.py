"""Run auditable CUPTI captures for full-native TileOps model records."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

if __package__:
    from tools.tileops_cupti_validation import (
        build_measurement_evidence_identity,
        compare_model_to_cupti,
        comparison_payload,
        file_sha256,
        full_native_model_time,
        read_cupti_kernel_statistics,
        retain_proven_owned_compute_pids,
        seal_result_payload,
        stable_json_digest,
        validate_prediction_identity,
        validate_stable_workload_identity,
        validation_case_identity,
        verify_result_payload,
    )
else:
    from tileops_cupti_validation import (
        build_measurement_evidence_identity,
        compare_model_to_cupti,
        comparison_payload,
        file_sha256,
        full_native_model_time,
        read_cupti_kernel_statistics,
        retain_proven_owned_compute_pids,
        seal_result_payload,
        stable_json_digest,
        validate_prediction_identity,
        validate_stable_workload_identity,
        validation_case_identity,
        verify_result_payload,
    )


class _GpuEnvironmentInvalid(RuntimeError):
    pass


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _run_text(command: list[str], *, cwd: Path | None = None) -> str:
    return subprocess.run(
        command,
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _git_revision(root: Path) -> str | None:
    result = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        check=False,
        capture_output=True,
        text=True,
    )
    revision = result.stdout.strip()
    return revision if result.returncode == 0 and len(revision) == 40 else None


def _tree_digest(root: Path) -> str:
    digest = hashlib.sha256()
    files = sorted(
        path
        for path in root.rglob("*")
        if path.is_file()
        and ".git" not in path.parts
        and "__pycache__" not in path.parts
        and path.suffix not in {".pyc", ".pyo"}
    )
    for path in files:
        relative = path.relative_to(root).as_posix().encode()
        body = path.read_bytes()
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        digest.update(len(body).to_bytes(8, "big"))
        digest.update(body)
    if not files:
        raise ValueError(f"source tree is empty: {root}")
    return digest.hexdigest()


def _gpu_state(device: int) -> dict[str, Any]:
    fields = (
        "index,name,uuid,pstate,clocks.current.sm,clocks.current.memory,"
        "power.draw,power.limit,memory.total"
    )
    row = _run_text(
        [
            "nvidia-smi",
            "-i",
            str(device),
            f"--query-gpu={fields}",
            "--format=csv,noheader,nounits",
        ]
    )
    values = [item.strip() for item in row.split(",")]
    if len(values) != 9:
        raise ValueError(f"unexpected nvidia-smi row: {row!r}")
    return dict(zip(fields.split(","), values))


def _compute_pids(device: int) -> set[int]:
    processes = _run_text(
        [
            "nvidia-smi",
            "-i",
            str(device),
            "--query-compute-apps=pid",
            "--format=csv,noheader,nounits",
        ]
    )
    return {
        int(line.strip())
        for line in processes.splitlines()
        if line.strip() and line.strip().isdigit()
    }


def _assert_idle_locked_gpu(
    device: int,
    expected_sm_clock_mhz: int,
    expected_memory_clock_mhz: int,
) -> dict[str, Any]:
    processes = _compute_pids(device)
    if processes:
        raise RuntimeError(f"physical GPU {device} is busy: {sorted(processes)!r}")
    state = _gpu_state(device)
    actual_sm = int(state["clocks.current.sm"])
    actual_memory = int(state["clocks.current.memory"])
    if actual_sm != expected_sm_clock_mhz:
        raise RuntimeError(
            f"physical GPU {device} SM clock is {actual_sm} MHz, expected "
            f"{expected_sm_clock_mhz} MHz"
        )
    if actual_memory != expected_memory_clock_mhz:
        raise RuntimeError(
            f"physical GPU {device} memory clock is {actual_memory} MHz, expected "
            f"{expected_memory_clock_mhz} MHz"
        )
    return state


def _wait_for_idle_locked_gpu(
    device: int,
    expected_sm_clock_mhz: int,
    expected_memory_clock_mhz: int,
    *,
    timeout_s: float = 60.0,
) -> dict[str, Any]:
    """Wait for three consecutive idle samples after short Nsight captures."""

    consecutive = 0
    latest: dict[str, Any] | None = None
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            latest = _assert_idle_locked_gpu(
                device,
                expected_sm_clock_mhz,
                expected_memory_clock_mhz,
            )
        except RuntimeError:
            consecutive = 0
        else:
            consecutive += 1
            if consecutive == 3:
                return latest
        time.sleep(0.25)
    raise RuntimeError(f"physical GPU {device} did not become stably idle")


def _load_model_records(path: Path) -> dict[str, Mapping[str, Any]]:
    root = json.loads(path.read_text(encoding="utf-8"))
    records = root.get("records")
    if not isinstance(records, list):
        raise TypeError("model summary has no records list")
    result: dict[str, Mapping[str, Any]] = {}
    for record in records:
        if not isinstance(record, Mapping) or not isinstance(
            record.get("kernel_class"), str
        ):
            continue
        try:
            full_native_model_time(record)
        except (KeyError, TypeError, ValueError):
            continue
        kernel_class = str(record["kernel_class"])
        if kernel_class in result:
            raise ValueError(f"duplicate model kernel class: {kernel_class}")
        result[kernel_class] = record
    if not result:
        raise ValueError("model summary has no complete full-native records")
    return result


def _slug(kernel_class: str) -> str:
    return stable_json_digest({"kernel_class": kernel_class})[:16]


def _is_descendant_process(pid: int, root_pid: int) -> bool:
    """Whether a Linux PID belongs to the launched Nsight process tree."""

    current = pid
    visited: set[int] = set()
    while current > 1 and current not in visited:
        if current == root_pid:
            return True
        visited.add(current)
        status = Path(f"/proc/{current}/status")
        try:
            parent_line = next(
                line for line in status.read_text(encoding="utf-8").splitlines()
                if line.startswith("PPid:")
            )
        except (FileNotFoundError, StopIteration, PermissionError):
            return False
        current = int(parent_line.split(":", 1)[1].strip())
    return current == root_pid


def _gpu_monitor_sample(
    *,
    device: int,
    root_pid: int,
    expected_sm_clock_mhz: int,
    expected_memory_clock_mhz: int,
) -> dict[str, Any]:
    state = _gpu_state(device)
    compute_pids = sorted(_compute_pids(device))
    foreign_pids = [
        pid for pid in compute_pids if not _is_descendant_process(pid, root_pid)
    ]
    return {
        "monotonic_s": time.monotonic(),
        "gpu_state": state,
        "compute_pids": compute_pids,
        "foreign_compute_pids": foreign_pids,
        "clock_valid": (
            int(state["clocks.current.sm"]) == expected_sm_clock_mhz
            and int(state["clocks.current.memory"]) == expected_memory_clock_mhz
        ),
    }


def _append_json_line(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, sort_keys=True, ensure_ascii=False) + "\n")


def _verify_environment_manifest(
    environment: Mapping[str, Any], expected_run_identity: Mapping[str, Any]
) -> None:
    manifest_digest = environment.get("manifest_digest")
    body = {
        key: value for key, value in environment.items() if key != "manifest_digest"
    }
    if not isinstance(manifest_digest, str) or stable_json_digest(body) != manifest_digest:
        raise ValueError("environment manifest digest mismatch")
    if environment.get("run_identity") != dict(expected_run_identity):
        raise ValueError("resume run identity does not match immutable environment")


def _case_artifact_inventory(case_dir: Path) -> dict[str, dict[str, str]]:
    """Describe every persisted capture artifact without relying on server paths."""

    result: dict[str, dict[str, str]] = {}
    for path in sorted(case_dir.iterdir()):
        if not path.is_file() or path.name == "result.json":
            continue
        result[path.name] = {
            "relative_path": path.name,
            "sha256": file_sha256(path),
        }
    return result


def _run_capture(
    *,
    record: Mapping[str, Any],
    arguments: argparse.Namespace,
    case_dir: Path,
) -> dict[str, Any]:
    kernel_class = str(record["kernel_class"])
    test_id = str(record["test_id"])
    stable_identity = record.get("stable_workload_identity")
    prediction_identity = record.get("prediction_identity")
    if not isinstance(stable_identity, Mapping) or not isinstance(
        prediction_identity, Mapping
    ):
        raise TypeError("formal CUPTI capture requires workload and prediction identities")
    validate_stable_workload_identity(stable_identity)
    validate_prediction_identity(prediction_identity)
    if (
        prediction_identity["stable_workload_identity_digest"]
        != stable_identity["identity_digest"]
    ):
        raise ValueError("prediction identity points to another workload")
    metadata_path = case_dir / "capture-metadata.json"
    prefix = case_dir / "capture"
    stdout_path = case_dir / "pytest.stdout"
    stderr_path = case_dir / "pytest.stderr"
    cache_dir = case_dir / "tilelang-cache"
    cache_dir.mkdir()

    environment = dict(os.environ)
    search_paths = [
        str(arguments.adapter_root / "src"),
        str(arguments.adapter_root / "tools"),
        str(arguments.tileops_root / "src"),
        str(arguments.tilesight_root),
    ]
    existing_pythonpath = environment.get("PYTHONPATH")
    if existing_pythonpath:
        search_paths.append(existing_pythonpath)
    environment.update(
        {
            "PYTHONPATH": os.pathsep.join(search_paths),
            "CUDA_VISIBLE_DEVICES": str(arguments.device),
            "TILELANG_DISABLE_CACHE": "0",
            "TILELANG_CACHE_DIR": str(cache_dir),
            "TILESIGHT_TILEOPS_CUPTI_METADATA": str(metadata_path),
            "TILESIGHT_TILEOPS_CUPTI_EXPECTED_KERNEL": kernel_class,
            "TILESIGHT_TILEOPS_CUPTI_STABLE_WORKLOAD_IDENTITY": json.dumps(
                stable_identity,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ),
            "TILESIGHT_TILEOPS_CUPTI_WARMUP": str(arguments.warmup),
            "TILESIGHT_TILEOPS_CUPTI_CAPTURES": str(arguments.captures),
            "TILESIGHT_TILEOPS_CUPTI_INPUT_BUDGET_BYTES": str(
                arguments.input_budget_bytes
            ),
        }
    )
    command = [
        arguments.nsys,
        "profile",
        "--trace=cuda",
        "--cuda-event-trace=false",
        "--capture-range=cudaProfilerApi",
        "--capture-range-end=stop",
        "--sample=none",
        "--cpuctxsw=none",
        "--force-overwrite=true",
        "-o",
        str(prefix),
        sys.executable,
        "-m",
        "pytest",
        "-p",
        "tileops_cupti_pytest_plugin",
        "-q",
        test_id,
    ]
    started = time.monotonic()
    monitor_samples: list[dict[str, Any]] = []
    owned_compute_pids: set[int] = set()
    with stdout_path.open("w", encoding="utf-8") as stdout, stderr_path.open(
        "w", encoding="utf-8"
    ) as stderr:
        process = subprocess.Popen(
            command,
            cwd=arguments.tileops_root,
            env=environment,
            stdout=stdout,
            stderr=stderr,
        )
        deadline = started + arguments.case_timeout_seconds
        try:
            while process.poll() is None:
                if time.monotonic() >= deadline:
                    raise subprocess.TimeoutExpired(
                        command, arguments.case_timeout_seconds
                    )
                sample = _gpu_monitor_sample(
                    device=arguments.device,
                    root_pid=process.pid,
                    expected_sm_clock_mhz=arguments.expected_sm_clock_mhz,
                    expected_memory_clock_mhz=arguments.expected_memory_clock_mhz,
                )
                retain_proven_owned_compute_pids(sample, owned_compute_pids)
                monitor_samples.append(sample)
                time.sleep(arguments.gpu_monitor_interval_seconds)
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
        returncode = process.returncode
    elapsed = time.monotonic() - started
    monitor_payload = {
        "schema_version": "tileops-cupti-gpu-monitor/v1",
        "interval_seconds": arguments.gpu_monitor_interval_seconds,
        "started_monotonic_s": started,
        "ended_monotonic_s": time.monotonic(),
        "samples": monitor_samples,
    }
    monitor_payload["monitor_digest"] = stable_json_digest(monitor_payload)
    _write_json(case_dir / "gpu-monitor.json", monitor_payload)
    if returncode != 0:
        raise RuntimeError(f"nsys/pytest returned {returncode}")
    if not monitor_samples:
        raise _GpuEnvironmentInvalid("GPU monitor produced no capture-interval samples")
    if any(sample["foreign_compute_pids"] for sample in monitor_samples):
        raise _GpuEnvironmentInvalid(
            "foreign GPU compute process entered during CUPTI capture"
        )
    if not all(sample["clock_valid"] for sample in monitor_samples):
        raise _GpuEnvironmentInvalid("GPU clock contract drifted during CUPTI capture")
    report_path = Path(f"{prefix}.nsys-rep")
    if not report_path.is_file() or not metadata_path.is_file():
        raise RuntimeError("capture did not produce both nsys and metadata artifacts")

    summary_path = case_dir / "kernel-summary.csv"
    trace_path = case_dir / "kernel-trace.csv"
    for report, destination in (
        ("cuda_gpu_kern_sum", summary_path),
        ("cuda_gpu_trace", trace_path),
    ):
        stats = subprocess.run(
            [
                arguments.nsys,
                "stats",
                "--force-export=true",
                "--report",
                report,
                "--format",
                "csv",
                str(report_path),
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        destination.write_text(stats.stdout, encoding="utf-8")
        (case_dir / f"{report}.stderr").write_text(stats.stderr, encoding="utf-8")
        if stats.returncode != 0:
            raise RuntimeError(f"nsys stats {report} returned {stats.returncode}")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("kernel_class") != kernel_class or metadata.get("test_id") != test_id:
        raise RuntimeError("capture metadata identity does not match model record")
    if metadata.get("stable_workload_identity") != stable_identity:
        raise RuntimeError("capture metadata workload identity does not match model record")
    measurement = metadata.get("measurement")
    if not isinstance(measurement, Mapping):
        raise TypeError("capture metadata has no measurement object")
    expected_instances = int(measurement["captured_launches"])
    compiled_identity = metadata.get("compiled_kernel_identity")
    if not isinstance(compiled_identity, Mapping):
        raise TypeError("capture metadata has no compiled kernel identity")
    exact_symbol = compiled_identity.get("exact_lowered_symbol")
    if not isinstance(exact_symbol, str) or not exact_symbol:
        raise TypeError("compiled kernel identity has no exact lowered symbol")
    statistics = read_cupti_kernel_statistics(
        summary_path,
        trace_path,
        expected_instances=expected_instances,
        expected_kernel_name=exact_symbol,
    )
    comparison = compare_model_to_cupti(
        kernel_class=kernel_class,
        test_id=test_id,
        model_s=full_native_model_time(record),
        statistics=statistics,
    )
    payload = comparison_payload(
        comparison,
        statistics,
        logical_input_bytes=int(
            measurement["logical_tensor_argument_bytes_per_launch"]
        ),
    )
    payload.update(
        {
            "status": "comparable",
            "wall_time_s": elapsed,
            "compiled_kernel_identity": {
                **dict(compiled_identity),
                "observed_launch_signature": list(statistics.launch_signature),
            },
            "stable_workload_identity": dict(stable_identity),
            "prediction_identity": dict(prediction_identity),
            "kernel_config": metadata.get("kernel_config"),
            "call_arguments": metadata.get("call_arguments"),
            "semantic_entry_identity": metadata.get(
                "stable_workload_identity", {}
            ).get("semantic_entry_identity"),
            "artifact_sha256": {
                "capture_metadata": file_sha256(metadata_path),
                "nsys_report": file_sha256(report_path),
                "kernel_summary_csv": file_sha256(summary_path),
                "kernel_trace_csv": file_sha256(trace_path),
            },
        }
    )
    return payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter-root", type=Path, required=True)
    parser.add_argument("--tileops-root", type=Path, required=True)
    parser.add_argument("--tilesight-root", type=Path, required=True)
    parser.add_argument("--model-summary", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--kernel-class", action="append", default=[])
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--expected-sm-clock-mhz", type=int, default=1500)
    parser.add_argument("--expected-memory-clock-mhz", type=int, default=3201)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--captures", type=int, default=20)
    parser.add_argument("--input-budget-bytes", type=int, default=16 << 30)
    parser.add_argument("--case-timeout-seconds", type=float, default=1800.0)
    parser.add_argument("--gpu-monitor-interval-seconds", type=float, default=0.25)
    parser.add_argument("--calibration-manifest", type=Path, action="append", default=[])
    parser.add_argument("--nsys", default="nsys")
    parser.add_argument("--resume", action="store_true")
    arguments = parser.parse_args()
    if arguments.warmup <= 0 or arguments.captures < 5:
        parser.error("warmup must be positive and captures must be at least five")
    if arguments.gpu_monitor_interval_seconds <= 0:
        parser.error("--gpu-monitor-interval-seconds must be positive")
    for path in (
        arguments.adapter_root,
        arguments.tileops_root,
        arguments.tilesight_root,
    ):
        if not path.is_dir():
            parser.error(f"source root does not exist: {path}")
    if shutil.which(arguments.nsys) is None:
        parser.error(f"Nsight Systems executable is unavailable: {arguments.nsys}")
    if arguments.output_dir.exists() and not arguments.resume:
        parser.error("--output-dir must be fresh unless --resume is supplied")
    if not arguments.output_dir.exists() and arguments.resume:
        parser.error("--resume requires an existing output directory")
    if not arguments.calibration_manifest:
        parser.error("at least one --calibration-manifest is required")
    for path in arguments.calibration_manifest:
        if not path.is_file():
            parser.error(f"calibration manifest does not exist: {path}")
    arguments.output_dir.mkdir(parents=True, exist_ok=True)

    records = _load_model_records(arguments.model_summary)
    selected = set(arguments.kernel_class)
    unknown = selected - set(records)
    if unknown:
        parser.error(f"unknown or non-full-native kernel classes: {sorted(unknown)!r}")
    kernel_classes = sorted(selected or records)
    try:
        initial_gpu = _wait_for_idle_locked_gpu(
            arguments.device,
            arguments.expected_sm_clock_mhz,
            arguments.expected_memory_clock_mhz,
        )
    except RuntimeError as error:
        _write_json(
            arguments.output_dir / "index.json",
            {
                "schema_version": "tileops-model-cupti-run-index/v1",
                "complete": False,
                "expected_case_count": len(kernel_classes),
                "completed_case_count": 0,
                "stop_reason": "gpu_environment_invalid_before_run",
                "stop_message": str(error),
                "gpu_state": _gpu_state(arguments.device),
                "compute_pids": sorted(_compute_pids(arguments.device)),
                "results": [],
            },
        )
        return 2
    sources = {
            "adapter": {
                "revision": _git_revision(arguments.adapter_root),
                "package_sha256": _tree_digest(
                    arguments.adapter_root / "src" / "tilesight_for_tilelang"
                ),
                "capture_plugin_sha256": file_sha256(
                    arguments.adapter_root / "tools" / "tileops_cupti_pytest_plugin.py"
                ),
                "runner_sha256": file_sha256(Path(__file__)),
                "analyzer_sha256": file_sha256(
                    arguments.adapter_root
                    / "tools"
                    / "analyze_tileops_model_cupti_baseline.py"
                ),
                "summarizer_sha256": file_sha256(
                    arguments.adapter_root
                    / "tools"
                    / "summarize_tileops_model_cupti_validation.py"
                ),
            },
            "tileops": {
                "revision": _git_revision(arguments.tileops_root),
                "package_sha256": _tree_digest(arguments.tileops_root / "src" / "tileops"),
            },
            "tilesight": {
                "revision": _git_revision(arguments.tilesight_root),
                "source_sha256": _tree_digest(arguments.tilesight_root),
            },
        }
    case_identities = [
        validation_case_identity(records[kernel_class])
        for kernel_class in kernel_classes
    ]
    nsys_version = _run_text([arguments.nsys, "--version"])
    measurement_contract = {
            "timing_source": "CUPTI Activity via Nsight Systems",
            "cuda_events_used": False,
            "model_field": "native.full_kernel.latency.kernel_body_s",
            "measured_statistic": "median",
            "compiled_artifact_exact_symbol_required": True,
            "disjoint_input_addresses": True,
            "warmup_launches": arguments.warmup,
            "requested_captured_launches": arguments.captures,
            "input_budget_bytes": arguments.input_budget_bytes,
            "case_timeout_seconds": arguments.case_timeout_seconds,
            "gpu_monitor_interval_seconds": arguments.gpu_monitor_interval_seconds,
            "absolute_relative_error_threshold": 0.25,
        }
    run_identity_payload = {
        "schema_version": "tileops-model-cupti-run-identity/v1",
        "sources": sources,
        "python": sys.version,
        "python_executable": sys.executable,
        "nsys_version": nsys_version,
        "gpu_contract": {
            "physical_gpu_index": arguments.device,
            "uuid": initial_gpu["uuid"],
            "name": initial_gpu["name"],
            "expected_sm_clock_mhz": arguments.expected_sm_clock_mhz,
            "expected_memory_clock_mhz": arguments.expected_memory_clock_mhz,
        },
        "measurement_contract": measurement_contract,
        "model_summary": {
            "path": str(arguments.model_summary.resolve()),
            "sha256": file_sha256(arguments.model_summary),
        },
        "calibration_manifests": sorted(
            (
                {
                    "name": path.name,
                    "sha256": file_sha256(path),
                }
                for path in arguments.calibration_manifest
            ),
            key=lambda row: (row["name"], row["sha256"]),
        ),
        "ordered_case_identities": case_identities,
    }
    run_identity = {
        "payload": run_identity_payload,
        "run_identity_digest": stable_json_digest(run_identity_payload),
    }
    environment_path = arguments.output_dir / "environment.json"
    if arguments.resume:
        environment_manifest = json.loads(environment_path.read_text(encoding="utf-8"))
        try:
            _verify_environment_manifest(environment_manifest, run_identity)
        except ValueError as error:
            parser.error(str(error))
        _append_json_line(
            arguments.output_dir / "resume-events.jsonl",
            {
                "schema_version": "tileops-model-cupti-resume-event/v1",
                "resumed_at_utc": datetime.now(timezone.utc).isoformat(),
                "run_identity_digest": run_identity["run_identity_digest"],
                "gpu_state": initial_gpu,
            },
        )
    else:
        environment_manifest = {
            "schema_version": "tileops-model-cupti-environment/v2",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "run_identity": run_identity,
            "gpu_state_before": initial_gpu,
        }
        environment_manifest["manifest_digest"] = stable_json_digest(
            environment_manifest
        )
        _write_json(environment_path, environment_manifest)

    index_rows: list[dict[str, Any]] = []
    for ordinal, kernel_class in enumerate(kernel_classes, start=1):
        case_dir = arguments.output_dir / f"{ordinal:03d}-{_slug(kernel_class)}"
        result_path = case_dir / "result.json"
        record = records[kernel_class]
        case_identity = validation_case_identity(record)
        if arguments.resume and result_path.is_file():
            result = json.loads(result_path.read_text(encoding="utf-8"))
            verify_result_payload(
                result,
                expected_case_identity=case_identity,
                case_dir=case_dir,
            )
            index_rows.append(result)
            continue
        if case_dir.exists():
            raise RuntimeError(
                f"incomplete case directory cannot be resumed safely: {case_dir}"
            )
        try:
            gpu_before = _wait_for_idle_locked_gpu(
                arguments.device,
                arguments.expected_sm_clock_mhz,
                arguments.expected_memory_clock_mhz,
            )
        except RuntimeError as error:
            _write_json(
                arguments.output_dir / "index.json",
                {
                    "schema_version": "tileops-model-cupti-run-index/v1",
                    "complete": False,
                    "expected_case_count": len(kernel_classes),
                    "completed_case_count": len(index_rows),
                    "stop_reason": "gpu_environment_unavailable",
                    "stop_message": str(error),
                    "results": index_rows,
                },
            )
            return 2
        case_dir.mkdir(parents=True, exist_ok=False)
        _write_json(case_dir / "model-record.json", record)
        started = time.monotonic()
        try:
            result = _run_capture(
                record=record,
                arguments=arguments,
                case_dir=case_dir,
            )
        except subprocess.TimeoutExpired as error:
            result = {
                "status": "capture_timeout",
                "kernel_class": kernel_class,
                "test_id": record.get("test_id"),
                "wall_time_s": time.monotonic() - started,
                "error_type": type(error).__name__,
                "error_message": str(error),
            }
        except _GpuEnvironmentInvalid as error:
            result = {
                "status": "environment_invalid",
                "kernel_class": kernel_class,
                "test_id": record.get("test_id"),
                "wall_time_s": time.monotonic() - started,
                "error_type": type(error).__name__,
                "error_message": str(error),
            }
        except Exception as error:  # noqa: BLE001 - persist third-party failures
            result = {
                "status": "capture_failed",
                "kernel_class": kernel_class,
                "test_id": record.get("test_id"),
                "wall_time_s": time.monotonic() - started,
                "error_type": type(error).__name__,
                "error_message": str(error),
            }
        try:
            gpu_after = _wait_for_idle_locked_gpu(
                arguments.device,
                arguments.expected_sm_clock_mhz,
                arguments.expected_memory_clock_mhz,
            )
        except RuntimeError as error:
            result = {
                "status": "environment_invalid",
                "kernel_class": kernel_class,
                "test_id": record.get("test_id"),
                "wall_time_s": time.monotonic() - started,
                "error_type": type(error).__name__,
                "error_message": f"post-capture GPU contract failed: {error}",
            }
            gpu_after = _gpu_state(arguments.device)
        result["case_identity"] = case_identity
        if result.get("status") == "comparable":
            stable_identity = record.get("stable_workload_identity")
            compiled_identity = result.get("compiled_kernel_identity")
            if not isinstance(stable_identity, Mapping) or not isinstance(
                compiled_identity, Mapping
            ):
                raise TypeError("comparable result lacks formal identities")
            result["measurement_evidence_identity"] = (
                build_measurement_evidence_identity(
                    stable_workload_identity_digest=str(
                        stable_identity["identity_digest"]
                    ),
                    compiled_kernel_identity=compiled_identity,
                    launch_signature=compiled_identity["observed_launch_signature"],
                    gpu_uuid=str(initial_gpu["uuid"]),
                    measurement_contract=measurement_contract,
                    run_digest=run_identity["run_identity_digest"],
                )
            )
        result["gpu_state_before"] = gpu_before
        result["gpu_state_after"] = gpu_after
        result["case_artifact_dir"] = case_dir.name
        result["artifact_inventory"] = _case_artifact_inventory(case_dir)
        result = seal_result_payload(result)
        _write_json(result_path, result)
        index_rows.append(result)
        _write_json(
            arguments.output_dir / "index.json",
            {
                "schema_version": "tileops-model-cupti-run-index/v1",
                "complete": False,
                "expected_case_count": len(kernel_classes),
                "completed_case_count": len(index_rows),
                "results": index_rows,
            },
        )

    try:
        final_gpu = _wait_for_idle_locked_gpu(
            arguments.device,
            arguments.expected_sm_clock_mhz,
            arguments.expected_memory_clock_mhz,
        )
    except RuntimeError as error:
        _write_json(
            arguments.output_dir / "index.json",
            {
                "schema_version": "tileops-model-cupti-run-index/v1",
                "complete": False,
                "expected_case_count": len(kernel_classes),
                "completed_case_count": len(index_rows),
                "stop_reason": "gpu_environment_invalid_after_run",
                "stop_message": str(error),
                "gpu_state": _gpu_state(arguments.device),
                "compute_pids": sorted(_compute_pids(arguments.device)),
                "results": index_rows,
            },
        )
        return 2
    index = {
        "schema_version": "tileops-model-cupti-run-index/v1",
        "complete": len(index_rows) == len(kernel_classes),
        "expected_case_count": len(kernel_classes),
        "completed_case_count": len(index_rows),
        "comparable_case_count": sum(
            row.get("status") == "comparable" for row in index_rows
        ),
        "within_25_percent_count": sum(
            row.get("status") == "comparable"
            and row.get("comparison", {}).get("within_25_percent") is True
            for row in index_rows
        ),
        "gpu_state_after": final_gpu,
        "results": index_rows,
    }
    _write_json(arguments.output_dir / "index.json", index)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
