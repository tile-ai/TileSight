"""Capability-aware validation for public report artifacts."""

from __future__ import annotations

from collections.abc import Mapping
import math
from typing import Any

from .errors import ArtifactValidationError
from .models import REPORT_SCHEMA_VERSION
from .serialization import to_jsonable


_STAGE_STATUSES = frozenset({"complete", "partial", "skipped", "failed"})
_OVERALL_STATUSES = frozenset({"complete", "partial", "failed"})
_OUTCOME_STATUSES = frozenset({"complete", "incomplete", "invalid"})
_COST_COUNT_FIELDS = (
    "exact_count",
    "mixed_evidence_count",
    "capacity_bound_count",
    "synthetic_contract_count",
    "user_supplied_untyped_count",
    "unresolved_count",
)


def _fail(message: str) -> None:
    raise ArtifactValidationError(message, boundary="adapter.report.validate")


def _derived_overall_status(payload: Mapping[str, Any]) -> str:
    stages = payload.get("stages")
    if isinstance(stages, list) and stages:
        by_name = {item["stage"]: item for item in stages}
        if any(
            name in by_name and by_name[name]["status"] == "failed"
            for name in ("entry", "semantic")
        ):
            return "failed"
        requested = tuple(item for item in stages if item.get("requested", True))
        return (
            "partial"
            if any(item["status"] in {"partial", "failed"} for item in requested)
            else "complete"
        )
    outcome = payload.get("outcome")
    if not isinstance(outcome, Mapping) or outcome.get("status") == "invalid":
        return "failed"
    if outcome.get("status") == "incomplete":
        return "partial"
    return "complete"


def _nonnegative_integer(value: Any, *, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        _fail(f"{label} must be a non-negative integer")
    return value


def _validate_outcome_and_cost(
    payload: Mapping[str, Any],
    by_stage: Mapping[str, Mapping[str, Any]],
) -> None:
    outcome = payload.get("outcome")
    model = by_stage.get("model")
    if model is not None and model.get("status") == "complete":
        if not isinstance(outcome, Mapping):
            _fail("a complete model stage requires an outcome")
        if outcome.get("status") != "complete":
            _fail("a complete model stage requires a complete outcome")
        estimates = outcome.get("estimates")
        if not isinstance(estimates, list):
            _fail("a complete model outcome requires an estimates array")
        positive_body = False
        for index, estimate in enumerate(estimates):
            if not isinstance(estimate, Mapping):
                _fail(f"outcome estimate {index} must be a JSON object")
            value = estimate.get("value_s")
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                _fail(f"outcome estimate {index} value_s must be numeric")
            if not math.isfinite(float(value)) or float(value) < 0.0:
                _fail(f"outcome estimate {index} value_s must be finite and non-negative")
            if estimate.get("scope") == "kernel_body" and float(value) > 0.0:
                positive_body = True
        if not positive_body:
            _fail("a complete model outcome requires a positive kernel_body estimate")
    if not isinstance(outcome, Mapping):
        return
    if outcome.get("status") not in _OUTCOME_STATUSES:
        _fail(f"invalid outcome status {outcome.get('status')!r}")
    coverage = outcome.get("coverage")
    if not isinstance(coverage, Mapping):
        return
    cost = coverage.get("cost")
    if not isinstance(cost, Mapping):
        return
    counts = {
        name: _nonnegative_integer(cost[name], label=f"cost coverage {name}")
        for name in _COST_COUNT_FIELDS
        if name in cost
    }
    unique_phase_count = cost.get("unique_phase_count")
    if unique_phase_count is not None:
        unique_phase_count = _nonnegative_integer(
            unique_phase_count,
            label="cost coverage unique_phase_count",
        )
        if sum(counts.values()) > unique_phase_count:
            _fail("cost fidelity counts exceed unique_phase_count")
    unresolved = counts.get("unresolved_count", 0)
    if unresolved > 0 and model is not None and model.get("status") == "complete":
        _fail("a complete model stage cannot have unresolved phase costs")
    calibration = payload.get("calibration")
    strict = (
        isinstance(calibration, Mapping)
        and calibration.get("fallback_policy") == "strict"
    )
    if strict and unresolved > 0:
        if model is None or model.get("status") not in {"partial", "failed"}:
            _fail("strict unresolved costs require a partial or failed model stage")


def require_valid_report_payload(value: Any) -> dict[str, Any]:
    """Validate and return a JSON-shaped AdapterProfileReport mapping."""

    if not isinstance(value, Mapping):
        _fail("report must be a JSON object")
    payload = dict(value)
    if payload.get("schema_version") != REPORT_SCHEMA_VERSION:
        _fail(
            "unsupported report schema version: "
            f"{payload.get('schema_version')!r}; expected {REPORT_SCHEMA_VERSION!r}"
        )
    overall = payload.get("overall_status")
    if overall not in _OVERALL_STATUSES:
        _fail(f"invalid overall_status {overall!r}")
    stages = payload.get("stages")
    if not isinstance(stages, list):
        _fail("report stages must be a JSON array")
    names: list[str] = []
    for index, stage in enumerate(stages):
        if not isinstance(stage, Mapping):
            _fail(f"stage {index} must be a JSON object")
        name = stage.get("stage")
        status = stage.get("status")
        if not isinstance(name, str) or not name:
            _fail(f"stage {index} has no valid name")
        if status not in _STAGE_STATUSES:
            _fail(f"stage {name!r} has invalid status {status!r}")
        if not isinstance(stage.get("requested", True), bool):
            _fail(f"stage {name!r} requested flag must be boolean")
        if not stage.get("requested", True) and status not in {"skipped", "complete"}:
            _fail(f"unrequested stage {name!r} cannot have status {status!r}")
        names.append(name)
        diagnostics = stage.get("diagnostics", [])
        if not isinstance(diagnostics, list):
            _fail(f"stage {name!r} diagnostics must be an array")
        for diagnostic in diagnostics:
            if not isinstance(diagnostic, Mapping):
                _fail(f"stage {name!r} has a non-object diagnostic")
            boundary = diagnostic.get("boundary")
            if boundary is not None and (not isinstance(boundary, str) or not boundary):
                _fail(f"stage {name!r} has an invalid diagnostic boundary")
    if len(names) != len(set(names)):
        _fail("report stage names must be unique")
    derived = _derived_overall_status(payload)
    if overall != derived:
        _fail(f"overall_status {overall!r} is inconsistent with stages ({derived!r})")
    _validate_outcome_and_cost(
        payload,
        {stage["stage"]: stage for stage in stages},
    )
    return payload


def require_valid_report(value: Any) -> dict[str, Any]:
    return require_valid_report_payload(to_jsonable(value))


__all__ = ["require_valid_report", "require_valid_report_payload"]
