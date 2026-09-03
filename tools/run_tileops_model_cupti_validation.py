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

from tileops_cupti_validation import (
    compare_model_to_cupti,
    comparison_payload,
    file_sha256,
    full_native_model_time,
    read_cupti_kernel_statistics,
    stable_json_digest,
)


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


def _assert_idle_locked_gpu(device: int, expected_sm_clock_mhz: int) -> dict[str, Any]:
    processes = _run_text(
        [
            "nvidia-smi",
            "-i",
            str(device),
            "--query-compute-apps=pid",
            "--format=csv,noheader,nounits",
        ]
    )
    if processes:
        raise RuntimeError(f"physical GPU {device} is busy: {processes}")
    state = _gpu_state(device)
    actual = int(state["clocks.current.sm"])
    if actual != expected_sm_clock_mhz:
        raise RuntimeError(
            f"physical GPU {device} SM clock is {actual} MHz, expected "
            f"{expected_sm_clock_mhz} MHz"
        )
    return state


def _wait_for_idle_locked_gpu(
    device: int,
    expected_sm_clock_mhz: int,
    *,
    timeout_seconds: float,
) -> dict[str, Any]:
    """Wait for context teardown, but never convert a busy GPU into case failures."""

    deadline = time.monotonic() + timeout_seconds
    while True:
        try:
            return _assert_idle_locked_gpu(device, expected_sm_clock_mhz)
        except RuntimeError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(1.0)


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
    with stdout_path.open("w", encoding="utf-8") as stdout, stderr_path.open(
        "w", encoding="utf-8"
    ) as stderr:
        completed = subprocess.run(
            command,
            cwd=arguments.tileops_root,
            env=environment,
            stdout=stdout,
            stderr=stderr,
            check=False,
            timeout=arguments.case_timeout_seconds,
        )
    elapsed = time.monotonic() - started
    if completed.returncode != 0:
        raise RuntimeError(f"nsys/pytest returned {completed.returncode}")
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
    measurement = metadata.get("measurement")
    if not isinstance(measurement, Mapping):
        raise TypeError("capture metadata has no measurement object")
    expected_instances = int(measurement["captured_launches"])
    statistics = read_cupti_kernel_statistics(
        summary_path,
        trace_path,
        expected_instances=expected_instances,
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
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--captures", type=int, default=20)
    parser.add_argument("--input-budget-bytes", type=int, default=16 << 30)
    parser.add_argument("--case-timeout-seconds", type=float, default=1800.0)
    parser.add_argument("--gpu-idle-timeout-seconds", type=float, default=60.0)
    parser.add_argument("--nsys", default="nsys")
    parser.add_argument("--resume", action="store_true")
    arguments = parser.parse_args()
    if arguments.warmup <= 0 or arguments.captures < 5:
        parser.error("warmup must be positive and captures must be at least five")
    if arguments.gpu_idle_timeout_seconds <= 0:
        parser.error("--gpu-idle-timeout-seconds must be positive")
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
    arguments.output_dir.mkdir(parents=True, exist_ok=True)

    records = _load_model_records(arguments.model_summary)
    selected = set(arguments.kernel_class)
    unknown = selected - set(records)
    if unknown:
        parser.error(f"unknown or non-full-native kernel classes: {sorted(unknown)!r}")
    kernel_classes = sorted(selected or records)
    initial_gpu = _assert_idle_locked_gpu(
        arguments.device, arguments.expected_sm_clock_mhz
    )
    environment_manifest = {
        "schema_version": "tileops-model-cupti-environment/v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "sources": {
            "adapter": {
                "revision": _git_revision(arguments.adapter_root),
                "package_sha256": _tree_digest(
                    arguments.adapter_root / "src" / "tilesight_for_tilelang"
                ),
                "capture_plugin_sha256": file_sha256(
                    arguments.adapter_root / "tools" / "tileops_cupti_pytest_plugin.py"
                ),
                "runner_sha256": file_sha256(Path(__file__)),
            },
            "tileops": {
                "revision": _git_revision(arguments.tileops_root),
                "package_sha256": _tree_digest(arguments.tileops_root / "src" / "tileops"),
            },
            "tilesight": {
                "revision": _git_revision(arguments.tilesight_root),
                "source_sha256": _tree_digest(arguments.tilesight_root),
            },
        },
        "python": sys.version,
        "python_executable": sys.executable,
        "nsys_version": _run_text([arguments.nsys, "--version"]),
        "physical_gpu_index": arguments.device,
        "expected_sm_clock_mhz": arguments.expected_sm_clock_mhz,
        "gpu_state_before": initial_gpu,
        "measurement_contract": {
            "timing_source": "CUPTI Activity via Nsight Systems",
            "cuda_events_used": False,
            "model_field": "native.full_kernel.latency.kernel_body_s",
            "measured_statistic": "median",
            "single_kernel_name_required": True,
            "disjoint_input_addresses": True,
            "warmup_launches": arguments.warmup,
            "requested_captured_launches": arguments.captures,
            "absolute_relative_error_threshold": 0.25,
        },
        "model_summary": {
            "path": str(arguments.model_summary.resolve()),
            "sha256": file_sha256(arguments.model_summary),
        },
        "selected_kernel_classes": kernel_classes,
    }
    environment_manifest["manifest_digest"] = stable_json_digest(environment_manifest)
    _write_json(arguments.output_dir / "environment.json", environment_manifest)

    index_rows: list[dict[str, Any]] = []
    for ordinal, kernel_class in enumerate(kernel_classes, start=1):
        case_dir = arguments.output_dir / f"{ordinal:03d}-{_slug(kernel_class)}"
        result_path = case_dir / "result.json"
        if arguments.resume and result_path.is_file():
            result = json.loads(result_path.read_text(encoding="utf-8"))
            index_rows.append(result)
            continue
        try:
            _wait_for_idle_locked_gpu(
                arguments.device,
                arguments.expected_sm_clock_mhz,
                timeout_seconds=arguments.gpu_idle_timeout_seconds,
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
        record = records[kernel_class]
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
        except Exception as error:  # noqa: BLE001 - persist third-party failures
            result = {
                "status": "capture_failed",
                "kernel_class": kernel_class,
                "test_id": record.get("test_id"),
                "wall_time_s": time.monotonic() - started,
                "error_type": type(error).__name__,
                "error_message": str(error),
            }
        result["case_artifact_dir"] = case_dir.name
        result["artifact_inventory"] = _case_artifact_inventory(case_dir)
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

    final_gpu = _gpu_state(arguments.device)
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
