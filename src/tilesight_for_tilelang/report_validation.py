"""Strict validation for the v0.3 public report/CLI artifact."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from enum import Enum
from typing import Any, get_args, get_type_hints

from . import models as adapter_models
from . import public_contracts
from .errors import ArtifactValidationError
from .models import _FrozenJsonMap
from .public_contracts import REPORT_SCHEMA_VERSION, AdapterProfileReport

_STAGE_STATUSES = frozenset({"complete", "partial", "skipped", "failed"})
_OVERALL_STATUSES = frozenset({"complete", "partial", "failed"})


def _report_dataclass_types() -> frozenset[type[Any]]:
    result: set[type[Any]] = set()
    pending = [AdapterProfileReport]
    namespaces = {**vars(adapter_models), **vars(public_contracts)}
    while pending:
        candidate = pending.pop()
        if candidate in result:
            continue
        result.add(candidate)
        annotations = get_type_hints(candidate, globalns=namespaces, localns=namespaces)
        stack = list(annotations.values())
        while stack:
            annotation = stack.pop()
            if isinstance(annotation, type) and is_dataclass(annotation):
                if annotation not in result:
                    pending.append(annotation)
            else:
                stack.extend(get_args(annotation))
    return frozenset(result)


_REGISTERED = _report_dataclass_types()


def _fail(message: str) -> None:
    raise ArtifactValidationError(message, boundary="adapter.report.validate")


def _canonicalize(
    value: Any,
    *,
    path: str = "report",
    active: set[int] | None = None,
) -> Any:
    active = set() if active is None else active
    if isinstance(value, Enum):
        _fail(f"{path} contains an enum")
    if value is None or type(value) in {str, bool, int}:
        return value
    if type(value) is float:
        if not math.isfinite(value):
            _fail(f"{path} contains a non-finite number")
        return value
    value_type = type(value)
    if isinstance(value, Mapping):
        if value_type not in {dict, _FrozenJsonMap}:
            _fail(f"{path} uses an untrusted mapping type {value_type.__name__}")
        kind = "mapping"
    elif value_type in {tuple, list}:
        kind = "sequence"
    elif value_type in _REGISTERED:
        kind = "dataclass"
    else:
        _fail(f"{path} contains unsupported type {value_type.__name__}")
    identity = id(value)
    if identity in active:
        _fail(f"{path} contains a cyclic object graph")
    active.add(identity)
    try:
        if kind == "mapping":
            result: dict[str, Any] = {}
            for key, child in value.items():
                if type(key) is not str:
                    _fail(f"{path} contains a non-string key")
                result[key] = _canonicalize(child, path=f"{path}.{key}", active=active)
            return result
        if kind == "sequence":
            return [
                _canonicalize(child, path=f"{path}[{index}]", active=active)
                for index, child in enumerate(value)
            ]
        return {
            item.name: _canonicalize(
                getattr(value, item.name), path=f"{path}.{item.name}", active=active
            )
            for item in fields(value)
        }
    finally:
        active.remove(identity)


def _derived_status(stages: list[Mapping[str, Any]]) -> str:
    by_name = {item["stage"]: item for item in stages}
    if any(
        by_name.get(name, {}).get("status") == "failed"
        for name in ("request", "entry", "semantic")
    ):
        return "failed"
    requested = tuple(item for item in stages if item.get("requested", True))
    return (
        "partial"
        if any(item.get("status") in {"partial", "failed"} for item in requested)
        else "complete"
    )


def _validate_numeric(result: Mapping[str, Any], index: int) -> None:
    scope = result.get("executable_scope")
    periodic = result.get("periodic")
    native = result.get("native")
    numeric_scope = result.get("numeric_scope")
    if not isinstance(periodic, list):
        _fail(f"numeric result {index} periodic must be an array")
    if scope == "periodic":
        if not periodic or native is not None or not isinstance(numeric_scope, str):
            _fail(f"numeric result {index} has inconsistent periodic payload")
    elif scope == "full_native":
        if periodic or not isinstance(native, Mapping) or not isinstance(numeric_scope, str):
            _fail(f"numeric result {index} has inconsistent native payload")
    elif scope == "none":
        if periodic or native is not None or numeric_scope is not None:
            _fail(f"numeric result {index} has payload without executable scope")
    else:
        _fail(f"numeric result {index} has unknown executable scope")
    for name in ("phase_cost_count", "context_count"):
        if type(result.get(name)) is not int or result[name] < 0:
            _fail(f"numeric result {index} {name} must be non-negative")
    for estimate in periodic:
        if not isinstance(estimate, Mapping):
            _fail(f"numeric result {index} has a non-object periodic estimate")
        for name in (
            "selected_ii_s",
            "best_ii_s",
            "worst_ii_s",
            "resource_ii_s",
            "recurrence_ii_s",
            "credit_ii_s",
        ):
            value = estimate.get(name)
            if type(value) not in {int, float} or not math.isfinite(float(value)) or value < 0:
                _fail(f"numeric result {index} has invalid {name}")
    if isinstance(native, Mapping):
        for name in ("kernel_body_s", "total_s", "per_work_unit_s"):
            value = native.get(name)
            if type(value) not in {int, float} or not math.isfinite(float(value)) or value < 0:
                _fail(f"numeric result {index} has invalid {name}")


def _validate_payload(payload: dict[str, Any]) -> dict[str, Any]:
    if payload.get("schema_version") != REPORT_SCHEMA_VERSION:
        _fail(
            f"unsupported report schema {payload.get('schema_version')!r}; "
            f"expected {REPORT_SCHEMA_VERSION!r}"
        )
    stages = payload.get("stages")
    if not isinstance(stages, list):
        _fail("report stages must be an array")
    names: list[str] = []
    for index, stage in enumerate(stages):
        if not isinstance(stage, Mapping):
            _fail(f"stage {index} must be an object")
        name = stage.get("stage")
        status = stage.get("status")
        if type(name) is not str or not name:
            _fail(f"stage {index} has no valid name")
        if status not in _STAGE_STATUSES:
            _fail(f"stage {name!r} has invalid status")
        if type(stage.get("requested", True)) is not bool:
            _fail(f"stage {name!r} requested must be boolean")
        if not stage.get("requested", True) and status not in {"skipped", "complete"}:
            _fail(f"unrequested stage {name!r} has invalid status")
        names.append(name)
    if len(names) != len(set(names)):
        _fail("report stage names must be unique")
    overall = payload.get("overall_status")
    if overall not in _OVERALL_STATUSES:
        _fail("report overall status is invalid")
    derived = _derived_status(stages)
    if overall != derived:
        _fail(f"overall status {overall!r} differs from stages ({derived!r})")

    semantic_plan = payload.get("semantic_plan")
    semantic_analysis = payload.get("semantic_analysis")
    readiness = payload.get("readiness")
    by_name = {item["stage"]: item for item in stages}
    if by_name.get("semantic", {}).get("status") == "complete":
        if not isinstance(semantic_plan, Mapping):
            _fail("complete semantic stage requires a semantic plan")
        try:
            from .vnext_codec import decode_analysis_plan_bundle

            decode_analysis_plan_bundle(dict(semantic_plan))
        except Exception as error:
            _fail(f"embedded vNext artifact is invalid: {type(error).__name__}: {error}")
    if by_name.get("readiness", {}).get("status") in {"complete", "partial"}:
        if not all(isinstance(item, Mapping) for item in (semantic_analysis, readiness)):
            _fail("completed readiness boundary requires analysis and readiness reports")
        try:
            from .lowering.codec import decode_lowering_contract

            decode_lowering_contract(dict(semantic_analysis))
            decode_lowering_contract(dict(readiness))
        except Exception as error:
            _fail(f"embedded readiness artifact is invalid: {type(error).__name__}: {error}")
    numeric = payload.get("numeric_results")
    if not isinstance(numeric, list):
        _fail("numeric_results must be an array")
    for index, result in enumerate(numeric):
        if not isinstance(result, Mapping):
            _fail(f"numeric result {index} must be an object")
        _validate_numeric(result, index)
    if by_name.get("model", {}).get("status") == "complete" and not numeric:
        _fail("complete model stage requires a numeric result")
    return payload


def require_valid_report_payload(value: Any) -> dict[str, Any]:
    payload = _canonicalize(value)
    if not isinstance(payload, dict):
        _fail("report must be an object")
    return _validate_payload(payload)


def require_valid_report(value: Any) -> dict[str, Any]:
    if type(value) is not AdapterProfileReport:
        _fail("public Python result must be exactly AdapterProfileReport")
    return require_valid_report_payload(value)


__all__ = ["require_valid_report", "require_valid_report_payload"]
