"""Executable Stage-0 constants for the semantic-to-TileSight lowering path."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ..errors import FALLBACK_ERROR_CODES

LEGAL_SCOPES = ("periodic_dag", "full_native")
READINESS_STATES = ("complete_except_cost", "not_ready", "failed")
PRODUCTION_PHASE_TIMING = "must_be_none"
PROBE_VISIBILITY = "periodic_probe_only_native_model_deferred_to_numeric"
DIAGNOSTIC_CODE_NAMESPACE = "open"
PROBE_BY_SCOPE = {
    "periodic_dag": "lower_periodic_passed_result_discarded",
    "full_native": "official_ir_assembled_model_deferred_to_numeric",
}
NOT_READY_PROBE = "not_run"
ERROR_CODES = (
    "USER_INPUT_INVALID",
    "EXTERNAL_COMPONENT_FAILED",
    "ENVIRONMENT_UNAVAILABLE",
    "UNSUPPORTED_STRUCTURE",
    "ARTIFACT_INVALID",
    "INTERNAL_INVARIANT_VIOLATION",
    "RESOURCE_EXHAUSTED",
    "WORKER_TERMINATED",
)
RESULT_AXES = {
    "semantic": ("complete", "partial", "failed"),
    "work": (
        "complete",
        "partial",
        "symbolic",
        "opaque",
        "unsupported",
        "failed",
    ),
    "topology": ("complete", "partial", "unsupported", "failed"),
    "launch": (
        "complete",
        "projected_periodic_container",
        "partial",
        "unsupported",
        "failed",
    ),
    "cost": ("complete", "partial", "unsupported", "not_requested", "failed"),
    "execution": (
        "complete",
        "partial",
        "unsupported",
        "not_requested",
        "failed",
    ),
}


def canonical_adapter_contract() -> dict[str, Any]:
    """Return the one runtime-owned representation mirrored by the manifest."""

    return {
        "legal_scopes": list(LEGAL_SCOPES),
        "readiness_states": list(READINESS_STATES),
        "production_phase_timing": PRODUCTION_PHASE_TIMING,
        "probe_visibility": PROBE_VISIBILITY,
        "probe_by_scope": dict(PROBE_BY_SCOPE),
        "not_ready_probe": NOT_READY_PROBE,
        "diagnostic_code_namespace": DIAGNOSTIC_CODE_NAMESPACE,
        "error_codes": list(ERROR_CODES),
        "result_axes": {
            name: list(values) for name, values in RESULT_AXES.items()
        },
    }


def validate_adapter_contract_payload(payload: Mapping[str, Any]) -> tuple[str, ...]:
    expected = canonical_adapter_contract()
    errors = []
    if frozenset(ERROR_CODES) != FALLBACK_ERROR_CODES:
        errors.append("dag-lowering error codes drifted from errors.FALLBACK_ERROR_CODES")
    extra = sorted(set(payload) - set(expected))
    missing = sorted(set(expected) - set(payload))
    if extra:
        errors.append(f"unexpected adapter contract fields: {extra}")
    if missing:
        errors.append(f"missing adapter contract fields: {missing}")
    for field, expected_value in expected.items():
        if field in payload and payload[field] != expected_value:
            errors.append(
                f"adapter_contract.{field}: expected {expected_value!r}, "
                f"observed {payload[field]!r}"
            )
    return tuple(errors)


__all__ = [
    "DIAGNOSTIC_CODE_NAMESPACE",
    "ERROR_CODES",
    "LEGAL_SCOPES",
    "NOT_READY_PROBE",
    "PROBE_BY_SCOPE",
    "PROBE_VISIBILITY",
    "PRODUCTION_PHASE_TIMING",
    "READINESS_STATES",
    "RESULT_AXES",
    "canonical_adapter_contract",
    "validate_adapter_contract_payload",
]
