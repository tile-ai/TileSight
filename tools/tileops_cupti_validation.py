"""Auditable TileOps model-versus-CUPTI comparison helpers.

This module contains no profiling side effects.  It parses the two CSV reports
emitted by ``nsys stats``, enforces the single-kernel comparison contract, and
joins that evidence to one full-kernel model result.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import fmean, median, pstdev
from typing import Any


@dataclass(frozen=True)
class CuptiKernelStatistics:
    """CUPTI Activity durations for one exact captured kernel name."""

    kernel_name: str
    instances: int
    mean_s: float
    median_s: float
    p10_s: float
    p90_s: float
    minimum_s: float
    maximum_s: float
    standard_deviation_s: float
    durations_s: tuple[float, ...]
    launch_signature: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class ModelCuptiComparison:
    """One like-for-like full-kernel timing comparison."""

    kernel_class: str
    test_id: str
    model_s: float
    measured_s: float
    signed_relative_error: float
    absolute_relative_error: float
    within_25_percent: bool


def _read_csv_rows(path: str | Path, header_prefix: str) -> list[dict[str, str]]:
    source = Path(path)
    lines = source.read_text(encoding="utf-8-sig", errors="strict").splitlines()
    try:
        header_index = next(
            index for index, line in enumerate(lines) if line.startswith(header_prefix)
        )
    except StopIteration as error:
        raise ValueError(f"no {header_prefix!r} CSV header in {source}") from error
    return list(csv.DictReader(lines[header_index:]))


def _linear_percentile(values: Sequence[float], percentile: float) -> float:
    """Return a deterministic linearly interpolated percentile."""

    if not values:
        raise ValueError("a percentile needs at least one value")
    if not 0.0 <= percentile <= 1.0:
        raise ValueError("percentile must be in [0, 1]")
    ordered = sorted(values)
    position = percentile * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def read_cupti_kernel_statistics(
    summary_path: str | Path,
    trace_path: str | Path,
    *,
    expected_instances: int,
    expected_kernel_name: str | None = None,
) -> CuptiKernelStatistics:
    """Parse and validate one artifact-identified CUPTI kernel capture.

    The formal path supplies ``expected_kernel_name`` from the compiled TileLang
    artifact.  Other CUDA activities may coexist in the capture, but exactly one
    summary identity and ``expected_instances`` trace rows must match that exact
    symbol.  Omitting the name retains the legacy single-activity parser for
    reading exploratory evidence only.
    """

    if expected_instances <= 0:
        raise ValueError("expected_instances must be positive")
    summary_rows = _read_csv_rows(summary_path, "Time (%)")
    if expected_kernel_name is None:
        matches = summary_rows
        if len(matches) != 1:
            raise ValueError(
                "CUPTI capture must contain exactly one kernel summary row; "
                f"found {len(matches)}"
            )
    else:
        matches = [row for row in summary_rows if row.get("Name") == expected_kernel_name]
        if len(matches) != 1:
            raise ValueError(
                "CUPTI capture must contain exactly one summary identity for "
                f"compiled symbol {expected_kernel_name!r}; found {len(matches)}"
            )
    summary = matches[0]
    summary_name = summary.get("Name", "")
    summary_instances = int(summary["Instances"])
    if summary_instances != expected_instances:
        raise ValueError(
            f"CUPTI summary has {summary_instances} launches, expected "
            f"{expected_instances}"
        )

    trace_rows = _read_csv_rows(trace_path, "Start (ns)")
    matching_trace_rows = [row for row in trace_rows if row.get("Name", "") == summary_name]
    if expected_kernel_name is None:
        trace_names = {row.get("Name", "") for row in trace_rows}
        if trace_names != {summary_name}:
            raise ValueError(
                "CUPTI summary/trace kernel identity mismatch: "
                f"summary={summary_name!r}, trace={sorted(trace_names)!r}"
            )
    if len(matching_trace_rows) != expected_instances:
        raise ValueError(
            f"CUPTI trace has {len(matching_trace_rows)} matching launches, expected "
            f"{expected_instances}"
        )
    launch_fields = (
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
    launch_signatures = {
        tuple((field, row.get(field, "")) for field in launch_fields)
        for row in matching_trace_rows
    }
    if len(launch_signatures) != 1:
        raise ValueError(
            "compiled symbol has more than one CUPTI launch signature: "
            f"{sorted(launch_signatures)!r}"
        )
    durations_s = tuple(
        float(row["Duration (ns)"]) * 1.0e-9 for row in matching_trace_rows
    )
    if not durations_s or not all(value > 0.0 and math.isfinite(value) for value in durations_s):
        raise ValueError("CUPTI trace contains a non-positive or non-finite duration")

    # The trace is the canonical sample set.  Summary values are checked only
    # for identity/count because nsys rounds its displayed aggregate columns.
    return CuptiKernelStatistics(
        kernel_name=summary_name,
        instances=len(durations_s),
        mean_s=fmean(durations_s),
        median_s=median(durations_s),
        p10_s=_linear_percentile(durations_s, 0.10),
        p90_s=_linear_percentile(durations_s, 0.90),
        minimum_s=min(durations_s),
        maximum_s=max(durations_s),
        standard_deviation_s=pstdev(durations_s),
        durations_s=durations_s,
        launch_signature=next(iter(launch_signatures)),
    )


def compare_model_to_cupti(
    *,
    kernel_class: str,
    test_id: str,
    model_s: float,
    statistics: CuptiKernelStatistics,
) -> ModelCuptiComparison:
    """Compare full-kernel model time with the CUPTI median duration."""

    if not kernel_class or not test_id:
        raise ValueError("kernel_class and test_id must be non-empty")
    if model_s <= 0.0 or not math.isfinite(model_s):
        raise ValueError("model_s must be positive and finite")
    measured_s = statistics.median_s
    signed_error = (model_s - measured_s) / measured_s
    absolute_error = abs(signed_error)
    return ModelCuptiComparison(
        kernel_class=kernel_class,
        test_id=test_id,
        model_s=model_s,
        measured_s=measured_s,
        signed_relative_error=signed_error,
        absolute_relative_error=absolute_error,
        within_25_percent=absolute_error <= 0.25,
    )


def assign_input_size_terciles(
    rows: Iterable[tuple[str, int]],
) -> dict[str, str]:
    """Assign deterministic small/medium/large bins by observed input bytes."""

    ordered = sorted(rows, key=lambda item: (item[1], item[0]))
    if not ordered:
        return {}
    if any(size < 0 for _, size in ordered):
        raise ValueError("input byte counts cannot be negative")
    count = len(ordered)
    result: dict[str, str] = {}
    for index, (case_id, _) in enumerate(ordered):
        # Integer ranks produce bin counts that differ by at most one.
        rank = min(2, (3 * index) // count)
        result[case_id] = ("small", "medium", "large")[rank]
    return result


def duration_band(seconds: float) -> str:
    """Classify the measured kernel duration independently of input size."""

    if seconds <= 0.0 or not math.isfinite(seconds):
        raise ValueError("duration must be positive and finite")
    if seconds < 10.0e-6:
        return "under_10_us"
    if seconds < 100.0e-6:
        return "10_to_100_us"
    return "at_least_100_us"


def file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stable_json_digest(value: Any) -> str:
    body = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(body).hexdigest()


def retain_proven_owned_compute_pids(
    sample: dict[str, Any], owned_compute_pids: set[int]
) -> None:
    """Preserve ownership when an already-proven Nsight child is reparented."""

    current_pids = set(sample["compute_pids"])
    current_foreign = set(sample["foreign_compute_pids"])
    owned_compute_pids.update(current_pids - current_foreign)
    sample["foreign_compute_pids"] = sorted(current_foreign - owned_compute_pids)


def seal_identity_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Seal one canonical identity payload with its SHA-256 digest."""

    if "identity_digest" in payload:
        raise ValueError("identity payload is already sealed")
    result = dict(payload)
    result["identity_digest"] = stable_json_digest(result)
    return result


def canonical_call_arguments(value: Any) -> Any:
    """Normalize scanner/runtime argument evidence to workload identity fields."""

    if isinstance(value, Mapping):
        if value.get("kind") == "tensor":
            required = ("kind", "shape", "dtype", "device")
            if any(name not in value for name in required):
                raise TypeError("tensor argument identity is incomplete")
            return {name: canonical_call_arguments(value[name]) for name in required}
        return {
            str(key): canonical_call_arguments(item)
            for key, item in sorted(value.items(), key=lambda row: str(row[0]))
        }
    if isinstance(value, (tuple, list)):
        return [canonical_call_arguments(item) for item in value]
    return value


def canonical_semantic_entry_identity(value: Mapping[str, Any]) -> dict[str, str]:
    """Project the process-stable identity already owned by the entry provider."""

    if value.get("provider_status") != "single":
        raise ValueError("semantic entry provider must resolve exactly one candidate")
    if value.get("concrete_specialization_status") != "complete":
        raise ValueError("semantic entry specialization identity is incomplete")
    candidates = value.get("candidates")
    if not isinstance(candidates, list) or len(candidates) != 1:
        raise ValueError("semantic entry evidence must contain exactly one candidate")
    candidate = candidates[0]
    if not isinstance(candidate, Mapping):
        raise TypeError("semantic entry candidate must be a mapping")
    entry_id = candidate.get("entry_id")
    specialization_id = candidate.get("concrete_specialization_id")
    if not _is_prefixed_sha256(entry_id, prefix="tke1:"):
        raise ValueError("semantic entry candidate has no stable entry ID")
    if not _is_prefixed_sha256(specialization_id, prefix="tks1:"):
        raise ValueError("semantic entry candidate has no stable specialization ID")
    return {
        "provider_status": "single",
        "concrete_specialization_status": "complete",
        "entry_id": entry_id,
        "concrete_specialization_id": specialization_id,
    }


def _is_prefixed_sha256(value: Any, *, prefix: str) -> bool:
    if not isinstance(value, str) or not value.startswith(prefix):
        return False
    digest = value[len(prefix) :]
    return len(digest) == 64 and all(character in "0123456789abcdef" for character in digest)


def build_stable_workload_identity(
    *,
    kernel_class: str,
    test_id: str,
    resolved_specialization: Mapping[str, Any],
    kernel_config: Mapping[str, Any],
    call_arguments: Mapping[str, Any],
    semantic_entry_identity: Mapping[str, Any],
    gpu_architecture: str,
    gpu_device_class: str,
    model_input_values: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the stable workload key shared by prediction and CUPTI capture."""

    return seal_identity_payload(
        {
            "schema_version": "stable-tileops-workload-identity/v2" if model_input_values is None else "stable-tileops-workload-identity/v3",
            **({"model_input_values": dict(model_input_values)} if model_input_values is not None else {}),
            "kernel_class": kernel_class,
            "test_id": test_id,
            "resolved_specialization": dict(resolved_specialization),
            "kernel_config": dict(kernel_config),
            "call_arguments": canonical_call_arguments(call_arguments),
            "semantic_entry_identity": dict(semantic_entry_identity),
            "gpu_target": {
                "architecture": gpu_architecture,
                "device_class": gpu_device_class,
            },
        }
    )


def build_prediction_identity(
    *,
    stable_workload_identity_digest: str,
    adapter_revision: str,
    tilesight_revision: str,
    calibration_digest: str,
    model_request: Mapping[str, Any],
) -> dict[str, Any]:
    """Build an identity for one versioned model request/result."""

    return seal_identity_payload(
        {
            "schema_version": "tileops-prediction-identity/v1",
            "stable_workload_identity_digest": stable_workload_identity_digest,
            "adapter_revision": adapter_revision,
            "tilesight_revision": tilesight_revision,
            "calibration_digest": calibration_digest,
            "model_request_digest": stable_json_digest(model_request),
        }
    )


def build_measurement_evidence_identity(
    *,
    stable_workload_identity_digest: str,
    compiled_kernel_identity: Mapping[str, Any],
    launch_signature: Sequence[Sequence[str]],
    gpu_uuid: str,
    measurement_contract: Mapping[str, Any],
    run_digest: str,
) -> dict[str, Any]:
    """Build an identity for one exact CUPTI measurement artifact."""

    symbol = compiled_kernel_identity.get("exact_lowered_symbol")
    if not isinstance(symbol, str) or not symbol:
        raise TypeError("compiled kernel identity has no exact symbol")
    return seal_identity_payload(
        {
            "schema_version": "tileops-measurement-evidence-identity/v1",
            "stable_workload_identity_digest": stable_workload_identity_digest,
            "compiled_kernel_identity": dict(compiled_kernel_identity),
            "exact_cuda_symbol": symbol,
            "launch_signature": [list(item) for item in launch_signature],
            "gpu_uuid": gpu_uuid,
            "measurement_contract_digest": stable_json_digest(measurement_contract),
            "run_digest": run_digest,
        }
    )


def _validated_identity_payload(
    identity: Mapping[str, Any],
    *,
    schema_version: str,
    required_fields: frozenset[str],
) -> dict[str, Any]:
    if identity.get("schema_version") != schema_version:
        raise ValueError(f"unsupported identity schema: {identity.get('schema_version')!r}")
    allowed = required_fields | {"schema_version", "identity_digest"}
    missing = sorted(required_fields - set(identity))
    unknown = sorted(set(identity) - allowed)
    if missing or unknown:
        raise ValueError(
            f"identity schema mismatch: missing={missing!r}, unknown={unknown!r}"
        )
    digest = identity.get("identity_digest")
    if not isinstance(digest, str) or len(digest) != 64:
        raise ValueError("identity digest must be a SHA-256 hexadecimal string")
    try:
        int(digest, 16)
    except ValueError as error:
        raise ValueError("identity digest is not hexadecimal") from error
    payload = {key: value for key, value in identity.items() if key != "identity_digest"}
    if stable_json_digest(payload) != digest:
        raise ValueError("identity digest does not match its canonical payload")
    return payload


def validate_stable_workload_identity(
    identity: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate the prediction-independent identity used for formal joins."""

    payload = _validated_identity_payload(
        identity,
        schema_version="stable-tileops-workload-identity/v3" if identity.get('schema_version') == 'stable-tileops-workload-identity/v3' else "stable-tileops-workload-identity/v2",
        required_fields=frozenset(
            {
                "kernel_class",
                "test_id",
                "resolved_specialization",
                "kernel_config",
                "call_arguments",
                "semantic_entry_identity",
                "gpu_target",
                *({"model_input_values"} if identity.get('schema_version') == 'stable-tileops-workload-identity/v3' else set()),
            }
        ),
    )
    for name in ("kernel_class", "test_id"):
        if not isinstance(payload[name], str) or not payload[name]:
            raise TypeError(f"stable workload identity requires non-empty {name}")
    for name in ("resolved_specialization", "kernel_config"):
        if not isinstance(payload[name], Mapping):
            raise TypeError(f"stable workload identity requires mapping {name}")
    if 'model_input_values' in payload and not isinstance(payload['model_input_values'], Mapping):
        raise TypeError('model_input_values must be a mapping')
    arguments = payload["call_arguments"]
    if not isinstance(arguments, Mapping) or set(arguments) != {
        "positional",
        "keyword",
    }:
        raise TypeError("call_arguments must contain positional and keyword")
    if not isinstance(arguments["positional"], list) or not isinstance(
        arguments["keyword"], Mapping
    ):
        raise TypeError("call_arguments has invalid positional/keyword values")
    semantic_entry = payload["semantic_entry_identity"]
    if not isinstance(semantic_entry, Mapping) or set(semantic_entry) != {
        "provider_status",
        "concrete_specialization_status",
        "entry_id",
        "concrete_specialization_id",
    }:
        raise TypeError("semantic_entry_identity has invalid fields")
    if semantic_entry.get("provider_status") != "single" or semantic_entry.get(
        "concrete_specialization_status"
    ) != "complete":
        raise ValueError("semantic_entry_identity is not complete")
    if not _is_prefixed_sha256(
        semantic_entry.get("entry_id"), prefix="tke1:"
    ) or not _is_prefixed_sha256(
        semantic_entry.get("concrete_specialization_id"), prefix="tks1:"
    ):
        raise ValueError("semantic_entry_identity has invalid stable IDs")
    target = payload["gpu_target"]
    if (
        not isinstance(target, Mapping)
        or not isinstance(target.get("architecture"), str)
        or not target["architecture"]
        or not isinstance(target.get("device_class"), str)
        or not target["device_class"]
    ):
        raise TypeError("gpu_target requires architecture and device_class")
    return payload


def validate_prediction_identity(identity: Mapping[str, Any]) -> dict[str, Any]:
    """Validate one model result identity without conflating it with workload."""

    payload = _validated_identity_payload(
        identity,
        schema_version="tileops-prediction-identity/v1",
        required_fields=frozenset(
            {
                "stable_workload_identity_digest",
                "adapter_revision",
                "tilesight_revision",
                "calibration_digest",
                "model_request_digest",
            }
        ),
    )
    for name, value in payload.items():
        if name == "schema_version":
            continue
        if not isinstance(value, str) or not value:
            raise TypeError(f"prediction identity requires non-empty {name}")
    return payload


def validate_measurement_evidence_identity(
    identity: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate the CUPTI run identity kept separately from prediction."""

    payload = _validated_identity_payload(
        identity,
        schema_version="tileops-measurement-evidence-identity/v1",
        required_fields=frozenset(
            {
                "stable_workload_identity_digest",
                "compiled_kernel_identity",
                "exact_cuda_symbol",
                "launch_signature",
                "gpu_uuid",
                "measurement_contract_digest",
                "run_digest",
            }
        ),
    )
    for name in (
        "stable_workload_identity_digest",
        "exact_cuda_symbol",
        "gpu_uuid",
        "measurement_contract_digest",
        "run_digest",
    ):
        if not isinstance(payload[name], str) or not payload[name]:
            raise TypeError(f"measurement identity requires non-empty {name}")
    compiled = payload["compiled_kernel_identity"]
    if (
        not isinstance(compiled, Mapping)
        or compiled.get("exact_lowered_symbol") != payload["exact_cuda_symbol"]
        or not isinstance(compiled.get("compiled_artifact_digest"), str)
    ):
        raise ValueError("compiled kernel identity and exact symbol are inconsistent")
    if not isinstance(payload["launch_signature"], list):
        raise TypeError("measurement launch_signature must be a list")
    return payload


def validation_case_identity(record: Mapping[str, Any]) -> dict[str, Any]:
    """Bind one CUPTI case to the exact frozen model request it validates."""

    stable_identity = record.get("stable_workload_identity")
    prediction_identity = record.get("prediction_identity")
    if isinstance(stable_identity, Mapping) and isinstance(
        prediction_identity, Mapping
    ):
        validate_stable_workload_identity(stable_identity)
        validate_prediction_identity(prediction_identity)
        if (
            prediction_identity["stable_workload_identity_digest"]
            != stable_identity["identity_digest"]
        ):
            raise ValueError("prediction identity points to another workload")
        payload = {
            "schema_version": "tileops-cupti-validation-case/v2",
            "stable_workload_identity_digest": stable_identity["identity_digest"],
            "prediction_identity_digest": prediction_identity["identity_digest"],
        }
        payload["identity_digest"] = stable_json_digest(payload)
        return payload

    requests = record.get("requests")
    if not isinstance(requests, list):
        raise TypeError("model record has no request list")
    matches = [
        request
        for request in requests
        if isinstance(request, Mapping)
        and request.get("request_id") == "native.full_kernel"
        and request.get("overall_status") == "complete"
    ]
    if len(matches) != 1:
        raise ValueError("case identity requires exactly one used native request")
    kernel_class = record.get("kernel_class")
    test_id = record.get("test_id")
    if not isinstance(kernel_class, str) or not isinstance(test_id, str):
        raise TypeError("case identity requires kernel_class and test_id")
    specialization = record.get("specialization", {})
    payload = {
        "schema_version": "tileops-cupti-validation-case/v1",
        "kernel_class": kernel_class,
        "test_id": test_id,
        "specialization_digest": stable_json_digest(specialization),
        "model_request_digest": stable_json_digest(matches[0]),
    }
    payload["identity_digest"] = stable_json_digest(payload)
    return payload


def seal_result_payload(result: Mapping[str, Any]) -> dict[str, Any]:
    """Return a copy with a digest covering every prior result field."""

    if "result_digest" in result:
        raise ValueError("result payload is already sealed")
    sealed = dict(result)
    sealed["result_digest"] = stable_json_digest(sealed)
    return sealed


def verify_result_payload(
    result: Mapping[str, Any],
    *,
    expected_case_identity: Mapping[str, Any],
    case_dir: str | Path,
) -> None:
    """Reject a resumed/override result whose identity or artifacts changed."""

    result_digest = result.get("result_digest")
    body = {key: value for key, value in result.items() if key != "result_digest"}
    if not isinstance(result_digest, str) or stable_json_digest(body) != result_digest:
        raise ValueError("result digest mismatch")
    if result.get("case_identity") != dict(expected_case_identity):
        raise ValueError("result case identity mismatch")
    inventory = result.get("artifact_inventory")
    if not isinstance(inventory, Mapping) or not inventory:
        raise ValueError("result has no artifact inventory")
    root = Path(case_dir).resolve()
    for name, raw in inventory.items():
        if not isinstance(name, str) or not isinstance(raw, Mapping):
            raise TypeError("invalid artifact inventory entry")
        relative = raw.get("relative_path")
        expected_digest = raw.get("sha256")
        if not isinstance(relative, str) or not isinstance(expected_digest, str):
            raise TypeError("artifact inventory entry lacks path or digest")
        path = (root / relative).resolve()
        if root not in path.parents or not path.is_file():
            raise ValueError(f"artifact path is missing or escapes case directory: {relative}")
        if file_sha256(path) != expected_digest:
            raise ValueError(f"artifact digest mismatch: {relative}")


def comparison_payload(
    comparison: ModelCuptiComparison,
    statistics: CuptiKernelStatistics,
    *,
    logical_input_bytes: int,
    input_size_tier: str | None = None,
) -> dict[str, Any]:
    """Create the stable JSON form written by the experiment harness."""

    payload = {
        "schema_version": "tileops-model-cupti-comparison/v1",
        "comparison": asdict(comparison),
        "cupti": asdict(statistics),
        "logical_tensor_argument_bytes_per_launch": logical_input_bytes,
        "input_size_tier": input_size_tier,
        "duration_band": duration_band(statistics.median_s),
    }
    payload["payload_digest"] = stable_json_digest(payload)
    return payload


def full_native_model_time(record: Mapping[str, Any]) -> float:
    """Extract the sole full-native kernel-body time from a summary record."""

    requests = record.get("requests")
    if not isinstance(requests, list):
        raise TypeError("model record has no request list")
    matches = [
        request
        for request in requests
        if isinstance(request, Mapping)
        and request.get("request_id") == "native.full_kernel"
        and request.get("overall_status") == "complete"
    ]
    if len(matches) != 1:
        raise ValueError(
            "expected exactly one complete native.full_kernel model request, "
            f"found {len(matches)}"
        )
    latency = matches[0].get("latency")
    if not isinstance(latency, Mapping) or latency.get("kind") != "full_native":
        raise ValueError("native.full_kernel has no full-native latency")
    value = float(latency["kernel_body_s"])
    if value <= 0.0 or not math.isfinite(value):
        raise ValueError("kernel_body_s must be positive and finite")
    return value
