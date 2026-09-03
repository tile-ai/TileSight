"""Summarize a Stage-5 TileOps cache scan from public profile reports.

This tool is deliberately observational.  It does not import adapter internals,
re-run a kernel, or change a support decision made by the formal profile entry.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

if __package__:
    from tools.tileops_cupti_validation import (
        build_prediction_identity,
        build_stable_workload_identity,
        canonical_semantic_entry_identity,
    )
else:
    from tileops_cupti_validation import (
        build_prediction_identity,
        build_stable_workload_identity,
        canonical_semantic_entry_identity,
    )

USABLE_CACHE_STATUSES = {"cache_complete", "cache_approximate"}
CACHE_STATUSES = USABLE_CACHE_STATUSES | {"cache_fallback", "cache_failed"}


def _load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"{path}: JSON root must be an object")
    return value


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _content_digest(value: object) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _expected_tests(reconciliation: dict[str, Any]) -> dict[str, str]:
    result = {
        row["kernel_class"]: row["representative"]["test_id"]
        for row in reconciliation.get("rows", ())
        if isinstance(row, dict) and isinstance(row.get("representative"), dict)
    }
    tests = reconciliation.get("representative_test_ids")
    if not isinstance(tests, list) or sorted(result.values()) != sorted(tests):
        raise ValueError("reconciliation representative mapping is not closed")
    if len(result) != len(set(result.values())):
        raise ValueError("reconciliation repeats a representative test")
    return result


def _validate_scan(
    observation_path: Path,
    environment_path: Path,
    *,
    reconciliation: dict[str, Any],
    reconciliation_path: Path,
    historical_path: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    observation = _load(observation_path)
    environment = _load(environment_path)
    if environment.get("schema_version") != "tileops-cache-stage5-environment/v2":
        raise ValueError(f"{environment_path}: unsupported environment schema")
    if environment.get("compiler_cache_policy") != {
        "tilelang_disable_cache": "0",
        "cache_dir_scope": "per_worker_initial_empty",
        "tmp_dir_scope": "per_worker_initial_empty",
        "reuse_scope": "within_worker_only",
        "adapter_cache_dir": None,
    }:
        raise ValueError(f"{environment_path}: compiler-cache policy drifted")
    hard_timeout = observation.get("stage5_worker_hard_timeout") is True
    if hard_timeout:
        records = observation.get("profile_observations")
        if (
            observation.get("pytest_exitstatus") is not None
            or not isinstance(records, list)
            or len(records) != 1
            or records[0].get("disposition") != "profile_timeout"
            or records[0].get("timeout_boundary") != "isolated_worker_process"
        ):
            raise ValueError(
                f"{observation_path}: malformed isolated-worker timeout"
            )
        record = records[0]
        numeric_requests = record.get("numeric_requests")
        progress = record.get("numeric_request_progress")
        if not isinstance(numeric_requests, list) or not isinstance(progress, dict):
            raise ValueError(
                f"{observation_path}: timeout lacks numeric request progress"
            )
        completed_ids = sorted(
            item.get("request_id")
            for item in numeric_requests
            if isinstance(item, dict)
        )
        if completed_ids != progress.get("completed_request_ids"):
            raise ValueError(
                f"{observation_path}: timeout progress differs from results"
            )
        if numeric_requests:
            from tilesight_for_tilelang.report_validation import (
                require_valid_numeric_request_result_payload,
            )

            for item in numeric_requests:
                payload = require_valid_numeric_request_result_payload(item)
                if (
                    payload.get("overall_status") != "complete"
                    or payload.get("executable_scope") == "none"
                ):
                    raise ValueError(
                        f"{observation_path}: timeout retained incomplete latency"
                    )
            if (
                record.get("overall_status") != "partial"
                or progress.get("status") != "partial"
                or not progress.get("incomplete_request_ids")
            ):
                raise ValueError(
                    f"{observation_path}: partial timeout status is inconsistent"
                )
        elif record.get("overall_status") != "not_profiled":
            raise ValueError(
                f"{observation_path}: empty timeout cannot claim partial latency"
            )
    elif observation.get("pytest_exitstatus") != 0:
        raise ValueError(f"{observation_path}: TileOps scan did not pass")
    if observation.get("stage5_capture_complete") is not True:
        raise ValueError(f"{observation_path}: Stage-5 capture is incomplete")
    if observation.get("stage5_contract_errors") != []:
        raise ValueError(f"{observation_path}: Stage-5 capture has contract errors")
    if observation.get("stage5_environment_identity_digest") != _content_digest(
        environment
    ):
        raise ValueError(f"{observation_path}: environment identity drifted")
    if environment.get("reconciliation_sha256") != _digest(reconciliation_path):
        raise ValueError(f"{environment_path}: reconciliation digest drifted")
    if environment.get("historical_latency_manifest_sha256") != _digest(
        historical_path
    ):
        raise ValueError(f"{environment_path}: historical manifest digest drifted")
    if environment.get("tileops_revision") != reconciliation.get("tileops_revision"):
        raise ValueError(f"{environment_path}: TileOps revision drifted")
    selected = observation.get("stage5_selection_kernel_classes")
    records = observation.get("profile_observations")
    if not isinstance(selected, list) or not isinstance(records, list):
        raise TypeError(f"{observation_path}: Stage-5 inventory is missing")
    observed_classes = [item.get("kernel_class") for item in records]
    if sorted(observed_classes) != sorted(selected):
        raise ValueError(f"{observation_path}: selected/observed inventory differs")
    expected = _expected_tests(reconciliation)
    if not set(selected) <= set(expected):
        raise ValueError(f"{observation_path}: scan contains an unknown kernel class")
    checkpoint = observation.get("stage5_checkpoint")
    if not isinstance(checkpoint, dict):
        raise TypeError(f"{observation_path}: checkpoint metadata is missing")
    checkpoint_path = observation_path.with_name(str(checkpoint.get("file")))
    if not checkpoint_path.is_file():
        raise ValueError(f"{observation_path}: checkpoint file is missing")
    lines = checkpoint_path.read_text(encoding="utf-8").splitlines()
    checkpoint_records = [json.loads(line) for line in lines]
    if (
        checkpoint.get("record_count") != len(records)
        or checkpoint.get("sha256") != _digest(checkpoint_path)
        or checkpoint_records != records
    ):
        raise ValueError(f"{observation_path}: checkpoint closure failed")
    return observation, environment


def _merge_scans(
    scans: list[tuple[dict[str, Any], dict[str, Any]]],
    *,
    reconciliation: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    expected = _expected_tests(reconciliation)
    primary, primary_environment = scans[0]
    records = {item["kernel_class"]: item for item in primary["profile_observations"]}
    if len(records) != len(primary["profile_observations"]):
        raise ValueError("the primary Stage-5 shard repeats a kernel class")
    replay_audit: list[dict[str, Any]] = []
    invariant_fields = set(primary_environment) - {
        "per_test_timeout_seconds",
        "gpu",
    }
    for observation, environment in scans[1:]:
        if any(
            environment.get(name) != primary_environment.get(name)
            for name in invariant_fields
        ):
            raise ValueError("Stage-5 replay changed a frozen non-timeout environment")
        for item in observation["profile_observations"]:
            kernel_class = item["kernel_class"]
            previous = records.get(kernel_class)
            if previous is None:
                records[kernel_class] = item
                continue
            if previous.get("disposition") != "profile_timeout":
                raise ValueError(
                    "Stage-5 shards overlap outside a typed-timeout replacement"
                )
            if item.get("disposition") == "profile_timeout":
                raise ValueError("Stage-5 replay did not resolve its typed timeout")
            records[kernel_class] = item
            replay_audit.append(
                {
                    "kernel_class": kernel_class,
                    "previous_disposition": "profile_timeout",
                    "replacement_disposition": item.get("disposition"),
                    "timeout_seconds": environment.get(
                        "per_test_timeout_seconds"
                    ),
                }
            )
    if set(records) != set(expected):
        raise ValueError("merged Stage-5 record inventory is incomplete")
    return [records[item] for item in sorted(records)], replay_audit


def _scan_inputs_from_shard_index(
    index_path: Path, environment_path: Path
) -> list[tuple[Path, Path]]:
    index = _load(index_path)
    if index.get("schema_version") != "tileops-cache-stage5-shards/v2":
        raise ValueError(f"{index_path}: unsupported shard index schema")
    if index.get("complete") is not True:
        raise ValueError(f"{index_path}: shard scan is incomplete")
    rows = index.get("shards")
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{index_path}: shard inventory is empty")
    if sum(len(item.get("kernel_classes", ())) for item in rows) != index.get(
        "expected_kernel_class_count"
    ):
        raise ValueError(f"{index_path}: shard inventory count drifted")
    result = []
    for item in rows:
        if not isinstance(item, dict):
            raise TypeError(f"{index_path}: shard row must be an object")
        valid_exit = item.get("returncode") == 0
        valid_timeout = (
            item.get("returncode") is None and item.get("hard_timeout") is True
        )
        if not (valid_exit or valid_timeout):
            raise ValueError(f"{index_path}: shard did not close successfully")
        if item.get("compiler_cache_runtime") != {
            "tilelang_disable_cache": "0",
            "cache_dir_initial_empty": True,
            "tmp_dir_initial_empty": True,
            "reuse_scope": "within_worker_only",
            "cleanup_complete": True,
        }:
            raise ValueError(f"{index_path}: worker cache isolation did not close")
        output = item.get("output")
        if not isinstance(output, str):
            raise TypeError(f"{index_path}: shard output path is missing")
        result.append((index_path.parent / output, environment_path))
    return result


def _historical_latency_contract(
    historical: dict[str, Any], records: list[dict[str, Any]]
) -> tuple[dict[str, Any], list[str]]:
    historical_kinds: dict[str, set[tuple[str, str]]] = {}
    for item in historical.get("kernels", ()):
        if not isinstance(item, dict) or not item.get("latencies"):
            continue
        historical_kinds[item["kernel_class"]] = {
            (latency["request_id"], latency["kind"])
            for latency in item["latencies"]
        }
    current: dict[str, set[tuple[str, str]]] = {}
    for item in records:
        current[item["kernel_class"]] = {
            (
                request.get("request_id"),
                "native" if isinstance(request.get("native"), dict) else "periodic",
            )
            for request in item.get("numeric_requests", ())
            if isinstance(request.get("native"), dict)
            or (isinstance(request.get("periodic"), list) and request["periodic"])
        }
    failures = [
        kernel_class
        for kernel_class, expected in historical_kinds.items()
        if not expected <= current.get(kernel_class, set())
    ]
    return (
        {
            "historical_latency_kernel_classes": len(historical_kinds),
            "preserved_kernel_classes": len(historical_kinds) - len(failures),
            "missing_or_changed_kernel_classes": failures,
        },
        failures,
    )


def _latency_value(request: dict[str, Any]) -> dict[str, Any] | None:
    native = request.get("native")
    if isinstance(native, dict):
        return {
            "kind": "full_native",
            "kernel_body_s": native.get("kernel_body_s"),
            "total_s": native.get("total_s"),
        }
    periodic = request.get("periodic")
    if isinstance(periodic, list) and periodic:
        return {
            "kind": "periodic_dag",
            "selected_ii_s": [item.get("selected_ii_s") for item in periodic],
        }
    return None


def _op_index(reconciliation: dict[str, Any]) -> dict[str, list[str]]:
    result: dict[str, list[str]] = {}
    for row in reconciliation.get("rows", ()):
        if not isinstance(row, dict) or not isinstance(row.get("kernel_class"), str):
            continue
        result[row["kernel_class"]] = sorted(
            item for item in row.get("op_classes", ()) if isinstance(item, str)
        )
    return result


def _request_record(request: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    errors: list[str] = []
    memory = request.get("memory_analysis")
    if not isinstance(memory, dict):
        memory = {}
        errors.append("missing_public_memory_analysis")
    status = memory.get("status")
    if status not in CACHE_STATUSES:
        errors.append("invalid_cache_status")
    used = memory.get("used_for_latency")
    hierarchy = (
        memory.get("hierarchy") if isinstance(memory.get("hierarchy"), list) else []
    )


    bindings = (
        memory.get("phase_bindings")
        if isinstance(memory.get("phase_bindings"), list)
        else []
    )
    shared = (
        memory.get("shared_memory_phases")
        if isinstance(memory.get("shared_memory_phases"), list)
        else []
    )
    blockers = (
        memory.get("blockers") if isinstance(memory.get("blockers"), list) else []
    )
    usable = status in USABLE_CACHE_STATUSES
    if usable != (used is True):
        errors.append("cache_status_latency_ownership_mismatch")
    if usable:
        if not hierarchy:
            errors.append("usable_cache_has_no_hierarchy_evidence")
        if not bindings:
            errors.append("usable_cache_has_no_phase_bindings")
        for item in hierarchy:
            if not isinstance(item, dict) or not item.get("evidence_digest"):
                errors.append("hierarchy_evidence_digest_missing")
            if not isinstance(item, dict) or not item.get("accesses"):
                errors.append("hierarchy_access_demand_missing")
            assumptions = (
                item.get("model_assumptions") if isinstance(item, dict) else None
            )
            if not isinstance(assumptions, dict) or not assumptions.get(
                "field_sources"
            ):
                errors.append("hierarchy_capacity_provenance_missing")
        for item in shared:
            if not isinstance(item, dict) or not item.get("evidence_digest"):
                errors.append("shared_memory_evidence_digest_missing")
            if not isinstance(item, dict) or not item.get("semantic_operation_ids"):
                errors.append("shared_memory_semantic_operations_missing")
            if not isinstance(item, dict) or item.get("tilesight_phase_id") not in {
                target for _source, target in bindings
            }:
                errors.append("shared_memory_phase_binding_missing")
    elif hierarchy or bindings or shared:
        errors.append("unusable_cache_carries_numeric_evidence")

    access_projection_rows = []
    for hierarchy_index, item in enumerate(hierarchy):
        if not isinstance(item, dict):
            continue
        for access in item.get("accesses", ()):
            if not isinstance(access, dict):
                continue
            access_projection_rows.append(
                {
                    "hierarchy_index": hierarchy_index,
                    "evidence_digest": item.get("evidence_digest"),
                    "cache_problem_digest": item.get("cache_problem_digest"),
                    "semantic_access_ids": access.get("semantic_access_ids"),
                    "resolved_phase_id": access.get("resolved_phase_id"),
                    "semantic_placement": access.get("semantic_placement"),
                    "tilesight_placement": access.get("tilesight_placement"),
                    "modeled_occurrence_scope": access.get(
                        "modeled_occurrence_scope"
                    ),
                    "request_count": access.get("request_count"),
                    "hierarchy_assumptions": item.get("assumptions", []),
                    "traversal_provenance": item.get("traversal_provenance"),
                }
            )
        if usable and item.get("traversal_provenance") is None:
            errors.append("hierarchy_traversal_provenance_missing")

    return (
        {
            "request_id": request.get("request_id"),
            "request_scope": request.get("request_scope"),
            "overall_status": request.get("overall_status"),
            "executable_scope": request.get("executable_scope"),
            "error_code": request.get("error_code"),
            "latency": _latency_value(request),
            "cache_status": status,
            "used_for_latency": used,
            "reason_code": memory.get("reason_code"),
            "reason": memory.get("reason"),
            "projection_blockers": blockers,
            "projection_blocker_codes": sorted(
                {
                    item.get("code")
                    for item in blockers
                    if isinstance(item, dict) and item.get("code")
                }
            ),
            "hierarchy_evidence_count": len(hierarchy),
            "hierarchy_statuses": [
                item.get("status") for item in hierarchy if isinstance(item, dict)
            ],
            "hierarchy_evidence_digests": [
                item.get("evidence_digest")
                for item in hierarchy
                if isinstance(item, dict)
            ],
            "hierarchy_assumptions": sorted(
                {
                    assumption
                    for item in hierarchy
                    if isinstance(item, dict)
                    for assumption in item.get("assumptions", ())
                    if isinstance(assumption, str)
                }
            ),
            "cache_model_revisions": sorted(
                {
                    item["model_assumptions"].get("model_revision")
                    for item in hierarchy
                    if isinstance(item, dict)
                    and isinstance(item.get("model_assumptions"), dict)
                    and item["model_assumptions"].get("model_revision")
                }
            ),
            "tilesight_revisions": sorted(
                {
                    item.get("tilesight_revision")
                    for item in hierarchy
                    if isinstance(item, dict) and item.get("tilesight_revision")
                }
            ),
            "hierarchy_access_count": sum(
                len(item.get("accesses", ()))
                for item in hierarchy
                if isinstance(item, dict)
            ),
            "access_projection_rows": access_projection_rows,
            "phase_binding_count": len(bindings),
            "shared_memory_phase_count": len(shared),
            "shared_memory_evidence_digests": [
                item.get("evidence_digest") for item in shared if isinstance(item, dict)
            ],
            "shared_memory_rows": [
                {
                    "tilesight_phase_id": item.get("tilesight_phase_id"),
                    "semantic_operation_ids": item.get("semantic_operation_ids"),
                    "evidence_digest": item.get("evidence_digest"),
                    "read_bytes_per_occurrence": item.get(
                        "read_bytes_per_occurrence"
                    ),
                    "write_bytes_per_occurrence": item.get(
                        "write_bytes_per_occurrence"
                    ),
                }
                for item in shared
                if isinstance(item, dict)
            ],
            "cache_finding_outcomes": dict(
                sorted(
                    Counter(
                        item.get("outcome")
                        for item in memory.get("cache_findings", ())
                        if isinstance(item, dict) and item.get("outcome")
                    ).items()
                )
            ),
            "cache_assumptions": memory.get("assumptions", []),
            "contract_errors": sorted(set(errors)),
        },
        errors,
    )


def _raw_model_request(
    observation: dict[str, Any], request_id: str
) -> dict[str, Any] | None:
    performance = observation.get("model_performance")
    if not isinstance(performance, dict):
        return None
    rows = performance.get("request_reports")
    if not isinstance(rows, list):
        return None
    matches = [row for row in rows if row.get("request_id") == request_id]
    if len(matches) > 1:
        raise ValueError(f"duplicate model request report: {request_id}")
    return matches[0] if matches else None


def _identity_pair(
    observation: dict[str, Any], environment: dict[str, Any]
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    kernel_class = observation.get("kernel_class")
    test_id = observation.get("test_id")
    specialization = observation.get("entry_specialization")
    kernel_config = observation.get("kernel_config")
    call_arguments = observation.get("kernel_call_arguments")
    specialization_evidence = observation.get("specialization_evidence")
    gpu = environment.get("gpu")
    raw_request = _raw_model_request(observation, "native.full_kernel")
    if not (
        isinstance(kernel_class, str)
        and isinstance(test_id, str)
        and isinstance(specialization, dict)
        and isinstance(kernel_config, dict)
        and isinstance(call_arguments, dict)
        and isinstance(specialization_evidence, dict)
        and isinstance(gpu, dict)
        and isinstance(gpu.get("name"), str)
        and isinstance(raw_request, dict)
    ):
        return None, None
    architecture = gpu.get("target_architecture")
    if not isinstance(architecture, str):
        architecture = "sm_90a" if gpu["name"] == "NVIDIA H200" else None
    if architecture is None:
        return None, None
    try:
        semantic_entry_identity = canonical_semantic_entry_identity(
            specialization_evidence
        )
    except (TypeError, ValueError):
        return None, None
    stable = build_stable_workload_identity(
        kernel_class=kernel_class,
        test_id=test_id,
        resolved_specialization=specialization,
        kernel_config=kernel_config,
        call_arguments=call_arguments,
        semantic_entry_identity=semantic_entry_identity,
        gpu_architecture=architecture,
        gpu_device_class=gpu["name"],
    )
    tilesight_identity = environment.get("tilesight_source_revision")
    if not isinstance(tilesight_identity, str) or not tilesight_identity:
        digest = environment.get("tilesight_source_digest")
        if not isinstance(digest, str) or not digest:
            return stable, None
        tilesight_identity = f"source-sha256:{digest}"
    prediction = build_prediction_identity(
        stable_workload_identity_digest=stable["identity_digest"],
        adapter_revision=str(environment["adapter_revision"]),
        tilesight_revision=tilesight_identity,
        calibration_digest=str(environment["calibration_profile_digest"]),
        model_request=raw_request,
    )
    return stable, prediction


def main() -> int:
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--observation", type=Path)
    source.add_argument("--shard-index", type=Path)
    parser.add_argument("--environment", type=Path, required=True)
    parser.add_argument(
        "--override",
        type=Path,
        nargs=2,
        action="append",
        default=[],
        metavar=("OBSERVATION", "ENVIRONMENT"),
        help="replace a typed-timeout record with a longer finite replay",
    )
    parser.add_argument("--reconciliation", type=Path, required=True)
    parser.add_argument("--historical-latency-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()

    reconciliation = _load(arguments.reconciliation)
    historical = _load(arguments.historical_latency_manifest)
    if arguments.shard_index is not None:
        scan_inputs = _scan_inputs_from_shard_index(
            arguments.shard_index, arguments.environment
        )
    else:
        scan_inputs = [(arguments.observation, arguments.environment)]
    scan_inputs.extend((item[0], item[1]) for item in arguments.override)
    scans = [
        _validate_scan(
            observation_path,
            environment_path,
            reconciliation=reconciliation,
            reconciliation_path=arguments.reconciliation,
            historical_path=arguments.historical_latency_manifest,
        )
        for observation_path, environment_path in scan_inputs
    ]
    observations, replay_audit = _merge_scans(
        scans, reconciliation=reconciliation
    )
    identity_environment = scans[0][1]
    op_index = _op_index(reconciliation)

    disposition_counts: Counter[str] = Counter()
    kernel_status_counts: Counter[str] = Counter()
    entry_provider_status_counts: Counter[str] = Counter()
    request_cache_counts: Counter[str] = Counter()
    reason_counts: Counter[str] = Counter()
    blocker_counts: Counter[str] = Counter()
    contract_error_counts: Counter[str] = Counter()
    diagnostic_counts: Counter[str] = Counter()
    hierarchy_assumption_counts: Counter[str] = Counter()
    request_assumption_counts: Counter[str] = Counter()
    profile_interruption_counts: Counter[str] = Counter()
    model_report_status_counts: Counter[str] = Counter()
    renderer_probe_status_counts: Counter[str] = Counter()
    diagnosis_status_counts: Counter[str] = Counter()
    records: list[dict[str, Any]] = []
    latency_classes = 0
    cache_consuming_classes = 0
    latency_requests = 0
    cache_consuming_requests = 0
    classes_with_cache_fallback = 0
    fully_cache_fallback_latency_classes = 0
    successful_numeric_requests = 0
    successful_numeric_requests_with_model_report = 0
    model_report_kernel_classes = 0
    renderer_complete_kernel_classes = 0
    model_gate_failures: list[dict[str, Any]] = []

    observations = sorted(observations, key=lambda item: item.get("kernel_class", ""))
    for item in observations:
        kernel_class = item.get("kernel_class")
        requests = []
        item_errors: list[str] = []
        for request in item.get("numeric_requests", ()):
            request_record, errors = _request_record(request)
            requests.append(request_record)
            item_errors.extend(errors)
            status = request_record["cache_status"] or "missing"
            request_cache_counts[status] += 1
            if request_record["reason_code"]:
                reason_counts[str(request_record["reason_code"])] += 1
            blocker_counts.update(request_record["projection_blocker_codes"])
            hierarchy_assumption_counts.update(request_record["hierarchy_assumptions"])
            request_assumption_counts.update(request_record["cache_assumptions"])
            if request_record["latency"] is not None:
                latency_requests += 1
                if request_record["used_for_latency"] is True:
                    cache_consuming_requests += 1
        successful_request_ids = {
            str(request.get("request_id"))
            for request in item.get("numeric_requests", ())
            if request.get("overall_status") == "complete"
            and request.get("executable_scope") != "none"
        }
        successful_numeric_requests += len(successful_request_ids)
        model_payload = item.get("model_performance")
        model_summary: dict[str, Any] | None = None
        if model_payload is not None:
            try:
                from tilesight_for_tilelang.report_validation import (
                    require_valid_model_performance_report_payload,
                )

                model_payload = require_valid_model_performance_report_payload(
                    model_payload
                )
                model_request_ids = {
                    str(request.get("request_id"))
                    for request in model_payload.get("request_reports", ())
                }
                covered = successful_request_ids & model_request_ids
                successful_numeric_requests_with_model_report += len(covered)
                missing = sorted(successful_request_ids - model_request_ids)
                model_report_kernel_classes += 1
                model_report_status_counts[str(model_payload.get("status"))] += 1
                for diagnosis in model_payload.get("diagnoses", ()):
                    diagnosis_status_counts[
                        f"{diagnosis.get('kind')}:{diagnosis.get('status')}"
                    ] += 1
                model_summary = {
                    "status": model_payload.get("status"),
                    "report_digest": model_payload.get("report_digest"),
                    "request_count": len(model_request_ids),
                    "phase_count": sum(
                        len(request.get("phases", ()))
                        for request in model_payload.get("request_reports", ())
                    ),
                    "diagnosis_count": len(model_payload.get("diagnoses", ())),
                    "evidence_count": len(
                        model_payload.get("evidence_inventory", ())
                    ),
                    "missing_successful_request_ids": missing,
                }
                if missing:
                    model_gate_failures.append(
                        {
                            "kernel_class": kernel_class,
                            "code": "MODEL_REPORT_REQUEST_MISSING",
                            "request_ids": missing,
                        }
                    )
            except Exception as error:  # noqa: BLE001 - become scan evidence
                model_gate_failures.append(
                    {
                        "kernel_class": kernel_class,
                        "code": "MODEL_REPORT_INVALID",
                        "error_type": type(error).__name__,
                        "message": str(error),
                    }
                )
        elif successful_request_ids:
            model_gate_failures.append(
                {
                    "kernel_class": kernel_class,
                    "code": "MODEL_REPORT_MISSING",
                    "request_ids": sorted(successful_request_ids),
                }
            )
        renderer_probe = item.get("renderer_probe")
        renderer_status = (
            str(renderer_probe.get("status"))
            if isinstance(renderer_probe, dict)
            else "missing"
        )
        renderer_probe_status_counts[renderer_status] += 1
        if model_payload is not None:
            if renderer_status == "complete":
                renderer_complete_kernel_classes += 1
            else:
                model_gate_failures.append(
                    {
                        "kernel_class": kernel_class,
                        "code": "MODEL_REPORT_RENDER_FAILED",
                        "renderer_probe": renderer_probe,
                    }
                )
        has_latency = any(request["latency"] is not None for request in requests)
        consumes_cache = any(
            request["latency"] is not None and request["used_for_latency"] is True
            for request in requests
        )
        if has_latency:
            latency_classes += 1
        if consumes_cache:
            cache_consuming_classes += 1
        has_cache_fallback = any(
            request["cache_status"] == "cache_fallback" for request in requests
        )
        if has_cache_fallback:
            classes_with_cache_fallback += 1
        if has_latency and not consumes_cache:
            fully_cache_fallback_latency_classes += 1
        disposition = str(item.get("disposition") or "missing")
        overall_status = str(item.get("overall_status") or "not_profiled")
        disposition_counts[disposition] += 1
        kernel_status_counts[overall_status] += 1
        entry_provider_status_counts[
            str(item.get("entry_provider_status") or "not_reported")
        ] += 1
        contract_error_counts.update(item_errors)
        item_diagnostic_codes = sorted(
            {
                diagnostic.get("code")
                for stage in item.get("stages", ())
                for diagnostic in stage.get("diagnostics", ())
                if isinstance(diagnostic, dict) and diagnostic.get("code")
            }
        )
        diagnostic_counts.update(item_diagnostic_codes)
        if item.get("exception_type"):
            profile_interruption_counts[str(item["exception_type"])] += 1
        stable_identity, prediction_identity = _identity_pair(
            item, identity_environment
        )
        records.append(
            {
                "kernel_class": kernel_class,
                "op_classes": op_index.get(str(kernel_class), []),
                "test_id": item.get("test_id"),
                "specialization": item.get("entry_specialization"),
                "kernel_config": item.get("kernel_config"),
                "kernel_call_arguments": item.get("kernel_call_arguments"),
                "tir_structural_hash": item.get("tir_structural_hash"),
                "specialization_evidence": item.get("specialization_evidence"),
                "stable_workload_identity": stable_identity,
                "prediction_identity": prediction_identity,
                "disposition": disposition,
                "entry_provider_status": item.get("entry_provider_status"),
                "overall_status": overall_status,
                "has_latency": has_latency,
                "consumes_cache_for_latency": consumes_cache,
                "requests": requests,
                "model_report": model_summary,
                "renderer_probe": renderer_probe,
                "contract_errors": sorted(set(item_errors)),
                "profile_exception": (
                    {
                        "type": item.get("exception_type"),
                        "message": item.get("exception_message"),
                    }
                    if item.get("exception_type") is not None
                    else None
                ),
                "diagnostic_codes": item_diagnostic_codes,
            }
        )

    historical_contract, historical_failures = _historical_latency_contract(
        historical, observations
    )
    all_contract_errors = sorted(
        {
            error
            for record in records
            for error in record.get("contract_errors", ())
        }
    )
    if all_contract_errors:
        raise ValueError(f"Stage-5 report contract failed: {all_contract_errors!r}")
    if historical_failures:
        raise ValueError(
            "Stage-5 historical latency preservation failed: "
            f"{historical_failures!r}"
        )
    primary_environment = scans[0][1]
    primary_observation_path, primary_environment_path = scan_inputs[0]
    result = {
        "schema_version": "tileops-cache-stage5-scan-summary/v1",
        "baseline": {
            "adapter_revision": primary_environment["adapter_revision"],
            "adapter_source_digest": primary_environment["adapter_source_digest"],
            "scanner_source_digest": primary_environment["scanner_source_digest"],
            "tileops_revision": reconciliation.get("tileops_revision"),
            "tilesight_source_revision": primary_environment[
                "tilesight_source_revision"
            ],
            "tilesight_source_digest": primary_environment[
                "tilesight_source_digest"
            ],
            "calibration_profile_id": primary_environment[
                "calibration_profile_id"
            ],
            "calibration_profile_digest": primary_environment[
                "calibration_profile_digest"
            ],
            "observation_file": primary_observation_path.name,
            "observation_sha256": _digest(primary_observation_path),
            "environment_file": primary_environment_path.name,
            "environment_sha256": _digest(primary_environment_path),
            "shard_index_file": (
                arguments.shard_index.name
                if arguments.shard_index is not None
                else None
            ),
            "shard_index_sha256": (
                _digest(arguments.shard_index)
                if arguments.shard_index is not None
                else None
            ),
            "reconciliation_file": arguments.reconciliation.name,
            "reconciliation_sha256": _digest(arguments.reconciliation),
            "historical_latency_manifest_file": (
                arguments.historical_latency_manifest.name
            ),
            "historical_latency_manifest_sha256": _digest(
                arguments.historical_latency_manifest
            ),
        },
        "replay_audit": replay_audit,
        "historical_latency_preservation": historical_contract,
        "denominators": {
            "representative_kernel_classes": len(records),
            "latency_producing_kernel_classes": latency_classes,
            "cache_consuming_latency_kernel_classes": cache_consuming_classes,
            "cache_success_rate_among_latency_classes": (
                cache_consuming_classes / latency_classes if latency_classes else None
            ),
            "kernel_classes_with_any_cache_fallback": classes_with_cache_fallback,
            "latency_kernel_classes_without_any_cache_consumption": (
                fully_cache_fallback_latency_classes
            ),
            "numeric_requests_with_latency": latency_requests,
            "cache_consuming_latency_requests": cache_consuming_requests,
            "cache_success_rate_among_latency_requests": (
                cache_consuming_requests / latency_requests
                if latency_requests
                else None
            ),
            "successful_numeric_requests": successful_numeric_requests,
            "successful_numeric_requests_with_model_report": (
                successful_numeric_requests_with_model_report
            ),
            "model_report_kernel_classes": model_report_kernel_classes,
            "renderer_complete_kernel_classes": renderer_complete_kernel_classes,
        },
        "counts": {
            "dispositions": dict(sorted(disposition_counts.items())),
            "kernel_statuses": dict(sorted(kernel_status_counts.items())),
            "entry_provider_statuses": dict(
                sorted(entry_provider_status_counts.items())
            ),
            "request_cache_statuses": dict(sorted(request_cache_counts.items())),
            "cache_reason_codes": dict(sorted(reason_counts.items())),
            "cache_projection_blocker_codes": dict(
                sorted(blocker_counts.items())
            ),
            "contract_errors": dict(sorted(contract_error_counts.items())),
            "diagnostic_kernel_incidence": dict(sorted(diagnostic_counts.items())),
            "hierarchy_assumption_request_incidence": dict(
                sorted(hierarchy_assumption_counts.items())
            ),
            "request_assumption_incidence": dict(
                sorted(request_assumption_counts.items())
            ),
            "profile_interruption_types": dict(
                sorted(profile_interruption_counts.items())
            ),
            "model_report_statuses": dict(
                sorted(model_report_status_counts.items())
            ),
            "renderer_probe_statuses": dict(
                sorted(renderer_probe_status_counts.items())
            ),
            "diagnosis_statuses": dict(sorted(diagnosis_status_counts.items())),
        },
        "model_report_gate_failures": model_gate_failures,
        "records": records,
    }
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {"denominators": result["denominators"], "counts": result["counts"]},
            indent=2,
            sort_keys=True,
        )
    )
    return 1 if model_gate_failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
