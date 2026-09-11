"""Canonical existing workload v2/v3, prediction and measurement identities."""
from __future__ import annotations
import hashlib
import json
from collections.abc import Mapping, Sequence
from typing import Any

def stable_json_digest(value: Any) -> str:
    body = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(body).hexdigest()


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
