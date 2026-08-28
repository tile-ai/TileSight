"""Capability-aware validation for public report artifacts."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from enum import Enum
from typing import Any, get_args, get_type_hints

from . import models as adapter_models
from .errors import ArtifactValidationError
from .models import REPORT_SCHEMA_VERSION, AdapterProfileReport, _FrozenJsonMap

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
def _report_dataclass_types() -> frozenset[type[Any]]:
    """Resolve the exact adapter dataclasses reachable from the public report."""

    result: set[type[Any]] = set()
    pending = [AdapterProfileReport]
    while pending:
        candidate = pending.pop()
        if candidate in result:
            continue
        result.add(candidate)
        annotations = get_type_hints(
            candidate,
            globalns=vars(adapter_models),
            localns=vars(adapter_models),
        )
        annotation_stack = list(annotations.values())
        while annotation_stack:
            annotation = annotation_stack.pop()
            if isinstance(annotation, type) and is_dataclass(annotation):
                if annotation not in result:
                    pending.append(annotation)
                continue
            annotation_stack.extend(get_args(annotation))
    return frozenset(result)


_REGISTERED_REPORT_DATACLASSES = _report_dataclass_types()


def _fail(message: str) -> None:
    raise ArtifactValidationError(message, boundary="adapter.report.validate")


def _canonicalize_report_graph(
    value: Any,
    *,
    path: str = "report",
    active_ids: set[int] | None = None,
) -> Any:
    """Create one strict canonical snapshot; never revisit caller containers."""

    active = set() if active_ids is None else active_ids
    if isinstance(value, Enum):
        _fail(f"{path} contains a non-JSON value of type {type(value).__name__}")
    if value is None or type(value) in {str, bool, int}:
        return value
    if type(value) is float:
        if not math.isfinite(value):
            _fail(f"{path} contains a non-finite number")
        return value
    value_type = type(value)
    is_container = (
        isinstance(value, Mapping)
        or value_type in {list, tuple}
        or value_type in _REGISTERED_REPORT_DATACLASSES
    )
    if not is_container:
        _fail(f"{path} contains a non-JSON value of type {type(value).__name__}")
    if isinstance(value, Mapping) and value_type not in {dict, _FrozenJsonMap}:
        _fail(f"{path} uses an untrusted mapping type {type(value).__name__}")
    identity = id(value)
    if identity in active:
        _fail(f"{path} contains a cyclic object graph")
    active.add(identity)
    try:
        if isinstance(value, Mapping):
            snapshot: dict[str, Any] = {}
            for key, child in value.items():
                if type(key) is not str:
                    _fail(f"{path} contains a non-string JSON object key")
                snapshot[key] = _canonicalize_report_graph(
                    child, path=f"{path}.{key}", active_ids=active
                )
            return snapshot
        if type(value) in {list, tuple}:
            return [
                _canonicalize_report_graph(
                    child, path=f"{path}[{index}]", active_ids=active
                )
                for index, child in enumerate(value)
            ]
        return {
            member.name: _canonicalize_report_graph(
                    getattr(value, member.name),
                    path=f"{path}.{member.name}",
                    active_ids=active,
                )
            for member in fields(value)
        }
    finally:
        active.remove(identity)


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
    if type(value) is not int or value < 0:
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
            if type(value) not in {int, float}:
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
    if strict and unresolved > 0 and (
        model is None or model.get("status") not in {"partial", "failed"}
    ):
        _fail("strict unresolved costs require a partial or failed model stage")


def _validate_canonical_report_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Validate a canonical snapshot without walking caller-owned objects."""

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
        if type(name) is not str or not name:
            _fail(f"stage {index} has no valid name")
        if status not in _STAGE_STATUSES:
            _fail(f"stage {name!r} has invalid status {status!r}")
        if type(stage.get("requested", True)) is not bool:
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
            if boundary is not None and (type(boundary) is not str or not boundary):
                _fail(f"stage {name!r} has an invalid diagnostic boundary")
        artifact_hashes = stage.get("artifact_hashes", {})
        if not isinstance(artifact_hashes, Mapping) or any(
            type(key) is not str or type(digest) is not str
            for key, digest in artifact_hashes.items()
        ):
            _fail(f"stage {name!r} artifact_hashes must map strings to strings")
    if len(names) != len(set(names)):
        _fail("report stage names must be unique")
    derived = _derived_overall_status(payload)
    if overall != derived:
        _fail(f"overall_status {overall!r} is inconsistent with stages ({derived!r})")
    _validate_outcome_and_cost(
        payload,
        {stage["stage"]: stage for stage in stages},
    )
    provenance = payload.get("analysis_provenance")
    if provenance is not None and not isinstance(provenance, Mapping):
        _fail("analysis_provenance must be a JSON object or null")
    if isinstance(provenance, Mapping):
        by_stage_hashes = provenance.get("stage_artifact_hashes", {})
        if not isinstance(by_stage_hashes, Mapping) or any(
            type(stage_name) is not str
            or not isinstance(hashes, Mapping)
            or any(
                type(name) is not str or type(digest) is not str
                for name, digest in hashes.items()
            )
            for stage_name, hashes in by_stage_hashes.items()
        ):
            _fail(
                "analysis provenance stage_artifact_hashes must be nested string maps"
            )
    return payload


def require_valid_report_payload(value: Any) -> dict[str, Any]:
    """Snapshot and validate a JSON-shaped report payload."""

    payload = _canonicalize_report_graph(value)
    if not isinstance(payload, dict):
        _fail("report must be a JSON object")
    return _validate_canonical_report_payload(payload)


def require_valid_report(value: Any) -> dict[str, Any]:
    """Snapshot and validate an adapter-owned report object."""

    payload = _canonicalize_report_graph(value)
    if not isinstance(payload, dict):
        _fail("report must be a JSON object")
    return _validate_canonical_report_payload(payload)


__all__ = ["require_valid_report", "require_valid_report_payload"]
