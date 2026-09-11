"""Versioned, JSON-only requests for a future runtime implementation."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from typing import Any, Literal

from ..codec.json import content_digest
from ..codec.serialization import to_jsonable
from ..core import _freeze_json_mapping
from ..identity.workload import validate_stable_workload_identity

RUNTIME_REQUEST_SCHEMA_VERSION = "tilesight-for-tilelang-runtime-request/v1"
RuntimeTimingScope = Literal["kernel_body", "wall_time"]


def _text(name: str, value: Any) -> None:
    if type(value) is not str or not value or value != value.strip():
        raise ValueError(f"{name} must be normalized non-empty text")


def _references(name: str, values: Any) -> tuple[str, ...]:
    if type(values) not in {tuple, list}:
        raise TypeError(f"{name} must be a plain sequence of artifact references")
    for value in values:
        _text(name, value)
    if len(values) != len(set(values)):
        raise ValueError(f"{name} must not repeat a reference")
    return tuple(values)


def _mapping(name: str, value: Any) -> Mapping[str, Any]:
    return _freeze_json_mapping(name, value)


def _identity(value: Any) -> Mapping[str, Any]:
    owned = _mapping("runtime identity", value)
    validate_stable_workload_identity(to_jsonable(owned))
    return owned


def _payload_fields(value: Any, owner: type) -> dict[str, Any]:
    if type(value) is not dict:
        raise TypeError("runtime payload must be a plain JSON object")
    expected = {member.name for member in fields(owner)}
    if set(value) != expected:
        raise ValueError(
            f"runtime payload fields differ: missing={sorted(expected - set(value))}, "
            f"extra={sorted(set(value) - expected)}"
        )
    return dict(value)


@dataclass(frozen=True)
class RuntimeRequest:
    request_id: str
    identity: Mapping[str, Any]
    case_id: str
    capture_id: str
    input_artifacts: tuple[str, ...]
    device: Mapping[str, Any]
    timing_scope: RuntimeTimingScope
    warmup: int = 0
    repeats: int = 1
    capture_config: Mapping[str, Any] = field(default_factory=dict)
    schema_version: str = RUNTIME_REQUEST_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != RUNTIME_REQUEST_SCHEMA_VERSION:
            raise ValueError("unsupported runtime request schema")
        for name in ("request_id", "case_id", "capture_id", "timing_scope", "schema_version"):
            _text(name, getattr(self, name))
        if self.timing_scope not in {"kernel_body", "wall_time"}:
            raise ValueError("unsupported runtime timing scope")
        if type(self.warmup) is not int or self.warmup < 0:
            raise ValueError("runtime warmup must be a non-negative integer")
        if type(self.repeats) is not int or self.repeats < 1:
            raise ValueError("runtime repeats must be a positive integer")
        object.__setattr__(self, "identity", _identity(self.identity))
        object.__setattr__(self, "input_artifacts", _references("input_artifacts", self.input_artifacts))
        object.__setattr__(self, "device", _mapping("requested device", self.device))
        object.__setattr__(self, "capture_config", _mapping("capture_config", self.capture_config))
        target = self.identity["gpu_target"]
        if any(self.device.get(name) != target[name] for name in ("architecture", "device_class")):
            raise ValueError("requested device differs from the stable workload target")

    @property
    def digest(self) -> str:
        return content_digest(self.payload())

    def payload(self) -> dict[str, Any]:
        return to_jsonable(self)

    @classmethod
    def from_payload(cls, value: Any) -> RuntimeRequest:
        return cls(**_payload_fields(value, cls))


__all__ = ["RUNTIME_REQUEST_SCHEMA_VERSION", "RuntimeRequest", "RuntimeTimingScope"]
