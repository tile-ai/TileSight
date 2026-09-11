"""Canonical common contracts for semantic work and model input."""
from __future__ import annotations

from collections.abc import Iterable, Mapping

from dataclasses import dataclass, replace

from hashlib import sha256

from math import isfinite

from types import MappingProxyType

from typing import Any, Literal

from .policies import ERROR_CODES, PROBE_BY_SCOPE, RESULT_AXES

from ..core import Diagnostic



LoweringScope = Literal["periodic_dag", "full_native"]


NumericScope = Literal[
    "semantic_loop_steady_ii",
    "homogeneous_persistent_steady_middle_ii_only",
    "kernel_duration_no_host_dispatch",
]


ReadinessState = Literal["complete_except_cost", "not_ready", "failed"]


SemanticStatus = Literal["complete", "partial", "failed"]


WorkStatus = Literal[
    "complete", "partial", "symbolic", "opaque", "unsupported", "failed"
]


TopologyStatus = Literal["complete", "partial", "unsupported", "failed"]


LaunchStatus = Literal[
    "complete", "projected_periodic_container", "partial", "unsupported", "failed"
]


CostStatus = Literal["complete", "partial", "unsupported", "not_requested", "failed"]


ExecutionStatus = Literal[
    "complete", "partial", "unsupported", "not_requested", "failed"
]


WorkFamily = Literal["transfer", "contraction", "pointwise", "reduction"]


JsonFields = tuple[tuple[str, Any], ...]


def _require_id(label: str, value: str) -> None:
    if type(value) is not str or not value or value.strip() != value:
        raise ValueError(f"{label} must be a non-empty normalized string")


def _require_official_id(label: str, value: str) -> None:
    _require_id(label, value)
    if "/" in value:
        raise ValueError(f"{label} must not contain '/'")


def _require_choice(label: str, value: str, choices: Iterable[str]) -> None:
    if value not in choices:
        raise ValueError(f"unknown {label}: {value!r}")


def _require_unique(
    label: str, values: tuple[str, ...], *, nonempty: bool = False
) -> None:
    if nonempty and not values:
        raise ValueError(f"{label} cannot be empty")
    if any(type(value) is not str or not value for value in values):
        raise TypeError(f"{label} must contain non-empty strings")
    if len(values) != len(set(values)):
        raise ValueError(f"{label} cannot contain duplicates")


def _freeze_json(value: Any) -> Any:
    if value is None or type(value) in {str, int, bool}:
        return value
    if type(value) is float:
        if not isfinite(value):
            raise TypeError("lowering JSON floats must be finite")
        return value
    if type(value) in {tuple, list}:
        return tuple(_freeze_json(item) for item in value)
    if type(value) is dict:
        if any(type(key) is not str for key in value):
            raise TypeError("lowering JSON object keys must be exact strings")
        return tuple(
            (key, _freeze_json(child))
            for key, child in sorted(value.items(), key=lambda item: item[0])
        )
    if isinstance(value, Mapping):
        raise TypeError("lowering JSON mappings must use plain dict")
    raise TypeError(f"{type(value).__name__} is not lowering JSON data")


def _freeze_fields(label: str, values: Mapping[str, Any] | JsonFields) -> JsonFields:
    if type(values) is dict:
        items = tuple(values.items())
    elif type(values) is tuple:
        items = values
    else:
        raise TypeError(f"{label} must use a plain dict or tuple of pairs")
    if any(
        type(item) is not tuple or len(item) != 2 or type(item[0]) is not str
        for item in items
    ):
        raise TypeError(f"{label} entries must be (str, value) pairs")
    keys = tuple(item[0] for item in items)
    if len(keys) != len(set(keys)):
        raise ValueError(f"{label} cannot contain duplicate keys")
    return tuple(
        (key, _freeze_json(value))
        for key, value in sorted(items, key=lambda item: item[0])
    )


def _field_keys(values: JsonFields) -> set[str]:
    return {key for key, _value in values}


_STATIC_READINESS_FLAGS = (
    "phase_partition_complete",
    "dependencies_complete",
    "carries_complete",
    "pipeline_complete",
    "actors_complete",
    "resource_declarations_complete",
    "resource_orders_complete",
    "multiplicity_complete",
    "component_selection_complete",
    "calibration_key_skeleton_complete",
    "context_requirements_complete",
    "production_timing_absent",
)

