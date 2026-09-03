"""Run the formal Stage-5 scan as closed, independently persisted shards."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def _kernel_classes(reconciliation: dict[str, object]) -> tuple[str, ...]:
    result = tuple(
        sorted(
            row["kernel_class"]
            for row in reconciliation.get("rows", ())
            if isinstance(row, dict)
            and isinstance(row.get("representative"), dict)
            and isinstance(row.get("kernel_class"), str)
        )
    )
    tests = reconciliation.get("representative_test_ids")
    if not isinstance(tests, list) or len(result) != len(tests):
        raise ValueError("reconciliation representative inventory is not closed")
    return result


def _content_digest(value: object) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _partition(
    kernel_classes: tuple[str, ...],
    *,
    batch_size: int,
    singleton_classes: frozenset[str],
) -> tuple[tuple[str, ...], ...]:
    unknown = singleton_classes - set(kernel_classes)
    if unknown:
        raise ValueError(f"unknown singleton kernel classes: {sorted(unknown)!r}")
    ordinary = [item for item in kernel_classes if item not in singleton_classes]
    batches = [
        tuple(ordinary[offset : offset + batch_size])
        for offset in range(0, len(ordinary), batch_size)
    ]
    batches.extend((item,) for item in sorted(singleton_classes))
    return tuple(batches)


def _representatives(
    reconciliation: dict[str, object],
) -> dict[str, dict[str, object]]:
    result = {
        row["kernel_class"]: row["representative"]
        for row in reconciliation.get("rows", ())
        if isinstance(row, dict)
        and isinstance(row.get("kernel_class"), str)
        and isinstance(row.get("representative"), dict)
    }
    if set(result) != set(_kernel_classes(reconciliation)):
        raise ValueError("reconciliation representative payloads are not closed")
    return result


def _write_hard_timeout_observation(
    output: Path,
    *,
    kernel_class: str,
    representative: dict[str, object],
    environment: dict[str, object],
    deadline_seconds: float,
) -> None:
    """Persist a typed result after the parent kills an isolated worker.

    The record contains only facts frozen by reconciliation.  It never claims
    that the child completed semantic extraction or latency modeling.
    """

    selected = representative.get("selected_kernel")
    selected = selected if isinstance(selected, dict) else {}
    kernel_config = selected.get("kernel_config")
    kernel_config = kernel_config if isinstance(kernel_config, dict) else {}
    call_arguments = representative.get("kernel_call_arguments")
    call_arguments = call_arguments if isinstance(call_arguments, dict) else {}
    numeric_requests, numeric_progress = _load_durable_numeric_progress(
        output,
        kernel_class=kernel_class,
        environment=environment,
    )
    profile_stage_progress = _load_durable_profile_progress(
        output,
        kernel_class=kernel_class,
        environment=environment,
    )
    record = {
        "test_id": representative.get("test_id"),
        "kernel_class": kernel_class,
        "kernel_config": kernel_config,
        "kernel_call_arguments": call_arguments,
        "entry_specialization": kernel_config,
        "specialization_evidence": {
            "concrete_specialization_status": "worker_process_deadline",
            "observed_kernel_config": kernel_config,
            "candidate_count": 0,
            "candidates": [],
            "source": "reconciliation_manifest_only",
        },
        "disposition": "profile_timeout",
        "timeout_boundary": "isolated_worker_process",
        "timeout_seconds": deadline_seconds,
        "exception_type": "IsolatedWorkerTimeout",
        "exception_message": (
            "isolated Stage-5 worker exceeded its finite process deadline"
        ),
        "entry_provider_status": "not_completed",
        "overall_status": "partial" if numeric_requests else "not_profiled",
        "numeric_requests": numeric_requests,
        "numeric_request_progress": numeric_progress,
        "profile_stage_progress": profile_stage_progress,
        "stages": [],
    }
    checkpoint = output.with_name(f"{output.name}.checkpoint.jsonl")
    checkpoint.write_text(
        json.dumps(record, sort_keys=True) + "\n", encoding="utf-8"
    )
    payload = {
        "schema_version": "tileops-pytest-kernel-dispatch-observation/v1",
        "profile_observations": [record],
        "pytest_exitstatus": None,
        "stage5_environment_identity_digest": _content_digest(environment),
        "stage5_expected_profile_count": 1,
        "stage5_selection_kernel_classes": [kernel_class],
        "stage5_selection_scope": "explicit_replay_subset",
        "stage5_capture_complete": True,
        "stage5_contract_errors": [],
        "stage5_worker_hard_timeout": True,
        "stage5_checkpoint": {
            "file": checkpoint.name,
            "record_count": 1,
            "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        },
    }
    output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def _load_durable_numeric_progress(
    output: Path,
    *,
    kernel_class: str,
    environment: dict[str, object],
) -> tuple[list[dict[str, object]], dict[str, object]]:
    """Recover only request results that crossed the durable public boundary."""

    root = Path(f"{output}.requests") / hashlib.sha256(
        kernel_class.encode("utf-8")
    ).hexdigest()
    if not root.exists():
        return [], {
            "schema_version": "tileops-stage5-numeric-progress/v1",
            "status": "not_started",
            "plan_digest": None,
            "requested_request_ids": [],
            "completed_request_ids": [],
            "incomplete_request_ids": [],
        }
    plan_path = root / "plan.json"
    if not plan_path.is_file():
        raise ValueError("durable numeric progress has no request plan")
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    environment_digest = _content_digest(environment)
    if (
        plan.get("schema_version") != "tileops-stage5-numeric-plan/v1"
        or plan.get("environment_identity_digest") != environment_digest
        or plan.get("kernel_class") != kernel_class
        or not isinstance(plan.get("requests"), list)
    ):
        raise ValueError("durable numeric request plan identity is invalid")
    plan_body = {
        "kernel_class": kernel_class,
        "requests": plan["requests"],
    }
    plan_digest = _content_digest(plan_body)
    if plan.get("plan_digest") != plan_digest:
        raise ValueError("durable numeric request plan digest drifted")
    plans = {
        item["request_id"]: item
        for item in plan["requests"]
        if isinstance(item, dict) and isinstance(item.get("request_id"), str)
    }
    if len(plans) != len(plan["requests"]):
        raise ValueError("durable numeric request plan is duplicated or malformed")

    from tilesight_for_tilelang.report_validation import (
        require_valid_numeric_request_result_payload,
    )

    completed: dict[str, dict[str, object]] = {}
    for path in sorted(root.glob("*.json")):
        if path.name == "plan.json":
            continue
        envelope = json.loads(path.read_text(encoding="utf-8"))
        request_id = envelope.get("request_id")
        if (
            envelope.get("schema_version")
            != "tileops-stage5-numeric-result/v1"
            or envelope.get("environment_identity_digest") != environment_digest
            or envelope.get("kernel_class") != kernel_class
            or envelope.get("plan_digest") != plan_digest
            or request_id not in plans
            or envelope.get("request_digest")
            != plans[request_id].get("request_digest")
        ):
            raise ValueError("durable numeric result identity is invalid")
        result = require_valid_numeric_request_result_payload(envelope.get("result"))
        if (
            result.get("request_id") != request_id
            or result.get("overall_status") != "complete"
            or result.get("executable_scope") == "none"
            or envelope.get("result_digest") != _content_digest(result)
        ):
            raise ValueError("durable numeric result is not publishable")
        body = {
            "environment_identity_digest": environment_digest,
            "kernel_class": kernel_class,
            "plan_digest": plan_digest,
            "request_digest": envelope["request_digest"],
            "request_id": request_id,
            "result": result,
            "result_digest": envelope["result_digest"],
        }
        if envelope.get("checkpoint_digest") != _content_digest(body):
            raise ValueError("durable numeric result checkpoint digest drifted")
        if request_id in completed:
            raise ValueError("durable numeric result is duplicated")
        completed[request_id] = result
    requested_ids = sorted(plans)
    completed_ids = sorted(completed)
    return [completed[item] for item in completed_ids], {
        "schema_version": "tileops-stage5-numeric-progress/v1",
        "status": "partial" if completed_ids else "planned",
        "plan_digest": plan_digest,
        "requested_request_ids": requested_ids,
        "completed_request_ids": completed_ids,
        "incomplete_request_ids": sorted(set(requested_ids) - set(completed_ids)),
        "timeout_boundary": "isolated_worker_process",
        "timeout_code": "PROFILE_TIMEOUT",
    }


def _load_durable_profile_progress(
    output: Path,
    *,
    kernel_class: str,
    environment: dict[str, object],
) -> list[dict[str, object]]:
    """Recover validated public-stage observations after a worker deadline."""

    root = Path(f"{output}.profile-stages") / hashlib.sha256(
        kernel_class.encode("utf-8")
    ).hexdigest()
    if not root.exists():
        return []
    environment_digest = _content_digest(environment)
    recovered: list[dict[str, object]] = []
    for path in sorted(root.glob("*.json")):
        envelope = json.loads(path.read_text(encoding="utf-8"))
        invocation = envelope.get("invocation")
        events = envelope.get("events")
        if (
            envelope.get("schema_version")
            != "tileops-stage5-profile-progress/v1"
            or envelope.get("environment_identity_digest") != environment_digest
            or envelope.get("kernel_class") != kernel_class
            or invocation not in {"structural", "numeric"}
            or path.stem != invocation
            or not isinstance(events, list)
        ):
            raise ValueError("durable profile progress identity is invalid")
        body = {
            "environment_identity_digest": environment_digest,
            "kernel_class": kernel_class,
            "invocation": invocation,
            "events": events,
        }
        if envelope.get("progress_digest") != _content_digest(body):
            raise ValueError("durable profile progress digest drifted")
        active_stage: str | None = None
        for sequence, event in enumerate(events):
            if (
                not isinstance(event, dict)
                or event.get("sequence") != sequence
                or not isinstance(event.get("stage"), str)
                or event.get("state") not in {"started", "completed"}
                or not isinstance(event.get("elapsed_s"), (int, float))
                or event["elapsed_s"] < 0
            ):
                raise ValueError("durable profile progress event is malformed")
            if event["state"] == "started":
                if active_stage is not None:
                    raise ValueError("durable profile stages overlap")
                active_stage = event["stage"]
            else:
                result = event.get("result")
                if active_stage != event["stage"] or not isinstance(result, dict):
                    raise ValueError("durable profile completion is unmatched")
                if (
                    result.get("status")
                    not in {"complete", "partial", "failed", "skipped"}
                    or not isinstance(result.get("requested"), bool)
                    or not isinstance(result.get("duration_s"), (int, float))
                    or result["duration_s"] < 0
                    or not isinstance(result.get("diagnostic_codes"), list)
                    or not all(
                        isinstance(item, str)
                        for item in result["diagnostic_codes"]
                    )
                ):
                    raise ValueError("durable profile stage result is malformed")
                active_stage = None
        recovered.append(
            {
                "schema_version": "tileops-stage5-profile-progress/v1",
                "invocation": invocation,
                "status": (
                    "initialized"
                    if not events
                    else "active"
                    if active_stage is not None
                    else "complete"
                ),
                "active_stage": active_stage,
                "events": events,
            }
        )
    invocations = [item["invocation"] for item in recovered]
    if len(invocations) != len(set(invocations)):
        raise ValueError("durable profile progress invocation is duplicated")
    return recovered


def _run_isolated_worker(
    command: list[str],
    *,
    environment: dict[str, str],
    timeout_seconds: float,
    log_path: Path,
) -> tuple[int | None, bool]:
    """Run one worker in its own process group and reap it completely."""

    popen_arguments: dict[str, object] = {
        "env": environment,
        "stderr": subprocess.STDOUT,
    }
    if os.name == "posix":
        popen_arguments["start_new_session"] = True
    with log_path.open("wb") as log:
        process = subprocess.Popen(command, **popen_arguments, stdout=log)
        try:
            return process.wait(timeout=timeout_seconds), False
        except subprocess.TimeoutExpired:
            if os.name == "posix":
                os.killpg(process.pid, signal.SIGKILL)
            else:
                process.kill()
            process.wait()
            return None, True


def _fresh_worker_runtime(index: int) -> tuple[Path, Path, Path]:
    root = Path(tempfile.mkdtemp(prefix=f"tilesight-stage5-worker-{index:03d}-"))
    cache = root / "tilelang-cache"
    temporary = root / "tilelang-tmp"
    cache.mkdir()
    temporary.mkdir()
    if any(cache.iterdir()) or any(temporary.iterdir()):
        raise RuntimeError("new TileLang worker directories are not empty")
    return root, cache, temporary


def _remove_worker_runtime(root: Path) -> bool:
    resolved = root.resolve()
    expected_parent = Path(tempfile.gettempdir()).resolve()
    if (
        resolved.parent != expected_parent
        or not resolved.name.startswith("tilesight-stage5-worker-")
    ):
        raise RuntimeError("refusing to remove an unexpected worker runtime path")
    shutil.rmtree(resolved)
    return not resolved.exists()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reconciliation", type=Path, required=True)
    parser.add_argument("--tileops-root", type=Path, required=True)
    parser.add_argument("--environment", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument(
        "--kernel-class",
        action="append",
        default=[],
        help="run only these exact reconciled kernel classes",
    )
    parser.add_argument("--singleton-kernel-class", action="append", default=[])
    parser.add_argument("--per-test-timeout-seconds", type=float, required=True)
    parser.add_argument("--worker-timeout-grace-seconds", type=float, default=60.0)
    parser.add_argument("--hard-timeout-cooldown-seconds", type=float, default=15.0)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--include-access-audit", action="store_true")
    arguments = parser.parse_args()
    if arguments.batch_size <= 0:
        parser.error("--batch-size must be positive")
    if arguments.worker_timeout_grace_seconds <= 0:
        parser.error("--worker-timeout-grace-seconds must be positive")
    if arguments.hard_timeout_cooldown_seconds < 0:
        parser.error("--hard-timeout-cooldown-seconds cannot be negative")
    if arguments.output_dir.exists():
        parser.error("--output-dir must be fresh")
    if not arguments.tileops_root.is_dir():
        parser.error("--tileops-root must be an existing directory")
    arguments.output_dir.mkdir(parents=True)

    reconciliation = json.loads(
        arguments.reconciliation.read_text(encoding="utf-8")
    )
    environment = json.loads(arguments.environment.read_text(encoding="utf-8"))
    if not isinstance(environment, dict):
        raise TypeError("Stage-5 environment root must be an object")
    expected_cache_policy = {
        "tilelang_disable_cache": "0",
        "cache_dir_scope": "per_worker_initial_empty",
        "tmp_dir_scope": "per_worker_initial_empty",
        "reuse_scope": "within_worker_only",
        "adapter_cache_dir": None,
    }
    if environment.get("compiler_cache_policy") != expected_cache_policy:
        raise ValueError("Stage-5 environment compiler-cache policy drifted")
    representatives = _representatives(reconciliation)
    all_kernel_classes = _kernel_classes(reconciliation)
    requested_kernel_classes = frozenset(arguments.kernel_class)
    unknown_requested = requested_kernel_classes - set(all_kernel_classes)
    if unknown_requested:
        parser.error(f"unknown --kernel-class values: {sorted(unknown_requested)!r}")
    selected_kernel_classes = tuple(
        item
        for item in all_kernel_classes
        if not requested_kernel_classes or item in requested_kernel_classes
    )
    partitions = _partition(
        selected_kernel_classes,
        batch_size=arguments.batch_size,
        singleton_classes=frozenset(arguments.singleton_kernel_class),
    )
    runner = Path(__file__).with_name("run_tileops_profile_observation.py")
    rows = []
    for index, kernel_classes in enumerate(partitions):
        output = arguments.output_dir / f"shard-{index:03d}.json"
        command = [
            sys.executable,
            str(runner),
            "--reconciliation",
            str(arguments.reconciliation),
            "--tileops-root",
            str(arguments.tileops_root.resolve()),
            "--output",
            str(output),
            "--mode",
            "numeric",
            "--device",
            str(arguments.device),
            "--per-test-timeout-seconds",
            str(arguments.per_test_timeout_seconds),
            "--stage5-environment-manifest",
            str(arguments.environment),
            "--stage5-cache-scan",
        ]
        if arguments.include_access_audit:
            command.append("--include-access-audit")
        for kernel_class in kernel_classes:
            command.extend(("--kernel-class", kernel_class))
        hard_timeout = False
        returncode: int | None
        log_path = arguments.output_dir / f"shard-{index:03d}.log"
        worker_deadline = (
            arguments.per_test_timeout_seconds
            + arguments.worker_timeout_grace_seconds
        )
        worker_environment = dict(os.environ)
        worker_environment["TILESIGHT_TILEOPS_ISOLATED_WORKER"] = "1"
        runtime_root, tilelang_cache, tilelang_temporary = _fresh_worker_runtime(index)
        worker_environment["TILELANG_DISABLE_CACHE"] = "0"
        worker_environment["TILELANG_CACHE_DIR"] = str(tilelang_cache)
        worker_environment["TILELANG_TMP_DIR"] = str(tilelang_temporary)
        worker_environment["TILESIGHT_STAGE5_CACHE_INITIAL_EMPTY"] = "1"
        try:
            returncode, hard_timeout = _run_isolated_worker(
                command,
                environment=worker_environment,
                timeout_seconds=worker_deadline,
                log_path=log_path,
            )
        finally:
            runtime_cleanup_complete = _remove_worker_runtime(runtime_root)
        if hard_timeout:
            if len(kernel_classes) != 1:
                raise RuntimeError(
                    "a hard worker timeout is auditable only for singleton shards"
                ) from None
            kernel_class = kernel_classes[0]
            _write_hard_timeout_observation(
                output,
                kernel_class=kernel_class,
                representative=representatives[kernel_class],
                environment=environment,
                deadline_seconds=worker_deadline,
            )
            if arguments.hard_timeout_cooldown_seconds:
                time.sleep(arguments.hard_timeout_cooldown_seconds)
        rows.append(
            {
                "index": index,
                "kernel_classes": list(kernel_classes),
                "output": output.name,
                "checkpoint": f"{output.name}.checkpoint.jsonl",
                "log": log_path.name,
                "returncode": returncode,
                "hard_timeout": hard_timeout,
                "compiler_cache_runtime": {
                    "tilelang_disable_cache": "0",
                    "cache_dir_initial_empty": True,
                    "tmp_dir_initial_empty": True,
                    "reuse_scope": "within_worker_only",
                    "cleanup_complete": runtime_cleanup_complete,
                },
            }
        )
        if returncode not in {0, None}:
            break
    complete = len(rows) == len(partitions) and all(
        item["returncode"] == 0 or item["hard_timeout"] is True for item in rows
    )
    index_path = arguments.output_dir / "index.json"
    index_path.write_text(
        json.dumps(
            {
                "schema_version": "tileops-cache-stage5-shards/v2",
                "complete": complete,
                "batch_size": arguments.batch_size,
                "worker_timeout_grace_seconds": (
                    arguments.worker_timeout_grace_seconds
                ),
                "hard_timeout_cooldown_seconds": (
                    arguments.hard_timeout_cooldown_seconds
                ),
                "singleton_kernel_classes": sorted(
                    arguments.singleton_kernel_class
                ),
                "expected_kernel_class_count": sum(map(len, partitions)),
                "shards": rows,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return 0 if complete else 1


if __name__ == "__main__":
    raise SystemExit(main())
