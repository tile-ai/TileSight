"""Runtime observations and explicit absence of measurements."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from math import isfinite
from typing import Any, Literal

from ..codec.serialization import to_jsonable
from ..identity.workload import validate_measurement_evidence_identity
from .cupti import CuptiKernelStatistics
from .requests import (
    RuntimeRequest, RuntimeTimingScope, _identity, _mapping, _payload_fields,
    _references, _text,
)

RUNTIME_RESULT_SCHEMA_VERSION = "tilesight-for-tilelang-runtime-result/v1"
RuntimeStatus = Literal["not_run", "complete", "failed", "unsupported"]


def _statistics(value: Any) -> CuptiKernelStatistics:
    if type(value) is not CuptiKernelStatistics:
        raise TypeError("runtime statistics must be exactly CuptiKernelStatistics")
    _text("kernel_name", value.kernel_name)
    if type(value.instances) is not int or value.instances < 1:
        raise ValueError("CUPTI instances must be positive")
    if type(value.durations_s) not in {tuple, list} or len(value.durations_s) != value.instances:
        raise ValueError("CUPTI sample count differs from instances")
    metric_names = (
        "mean_s", "median_s", "p10_s", "p90_s", "minimum_s", "maximum_s",
        "standard_deviation_s",
    )
    for name, number in (
        *((name, getattr(value, name)) for name in metric_names),
        *(("duration_s", number) for number in value.durations_s),
    ):
        if type(number) not in {int, float} or not isfinite(number):
            raise ValueError(f"CUPTI {name} must be finite")
        if number < 0 or (number == 0 and name != "standard_deviation_s"):
            raise ValueError(f"CUPTI {name} must be positive (standard deviation may be zero)")
    if type(value.launch_signature) not in {tuple, list}:
        raise TypeError("CUPTI launch signature must be a plain sequence")
    signature = []
    for item in value.launch_signature:
        if type(item) not in {tuple, list} or len(item) != 2 or any(type(v) is not str for v in item):
            raise TypeError("CUPTI launch signature must contain string pairs")
        _text("launch signature field", item[0])
        signature.append(tuple(item))
    if not signature or len({name for name, _ in signature}) != len(signature):
        raise ValueError("CUPTI launch signature requires unique fields")
    # Preserve the supplied trace statistics; do not recompute or round them.
    members = {member.name: getattr(value, member.name) for member in fields(value)}
    members.update(durations_s=tuple(value.durations_s), launch_signature=tuple(signature))
    return CuptiKernelStatistics(**members)


@dataclass(frozen=True)
class RuntimeResult:
    request_id: str
    request_digest: str
    identity: Mapping[str, Any]
    case_id: str
    capture_id: str
    status: RuntimeStatus
    timing_scope: RuntimeTimingScope
    environment: Mapping[str, Any] = field(default_factory=dict)
    measurement_method: str | None = None
    statistics_method: str | None = None
    statistics: CuptiKernelStatistics | None = None
    session_id: str | None = None
    artifacts: tuple[str, ...] = ()
    correlation_evidence: Mapping[str, Any] = field(default_factory=dict)
    reason: str | None = None
    schema_version: str = RUNTIME_RESULT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != RUNTIME_RESULT_SCHEMA_VERSION:
            raise ValueError("unsupported runtime result schema")
        for name in ("request_id", "case_id", "capture_id", "request_digest", "status", "timing_scope", "schema_version"):
            _text(name, getattr(self, name))
        if len(self.request_digest) != 64 or any(c not in "0123456789abcdef" for c in self.request_digest):
            raise ValueError("runtime request_digest must be a lowercase SHA-256 digest")
        if self.status not in {"not_run", "complete", "failed", "unsupported"}:
            raise ValueError("unsupported runtime result status")
        if self.timing_scope not in {"kernel_body", "wall_time"}:
            raise ValueError("unsupported runtime timing scope")
        object.__setattr__(self, "identity", _identity(self.identity))
        object.__setattr__(self, "environment", _mapping("runtime environment", self.environment))
        object.__setattr__(self, "correlation_evidence", _mapping("correlation_evidence", self.correlation_evidence))
        object.__setattr__(self, "artifacts", _references("runtime artifacts", self.artifacts))
        for name in ("measurement_method", "statistics_method", "session_id", "reason"):
            if getattr(self, name) is not None:
                _text(name, getattr(self, name))
        if self.status != "complete":
            if self.statistics is not None:
                raise ValueError("non-complete runtime results cannot claim measurements")
            _text("runtime reason", self.reason)
            if self.status == "not_run" and any(
                value is not None for value in (self.session_id, self.measurement_method, self.statistics_method)
            ):
                raise ValueError("not_run cannot claim a capture session or measurement method")
            return
        if self.reason is not None:
            raise ValueError("complete runtime results cannot carry a failure reason")
        if self.timing_scope != "kernel_body" or self.measurement_method != "cupti_activity":
            raise ValueError("CUPTI statistics describe cupti_activity kernel_body timing only")
        _text("statistics_method", self.statistics_method)
        _text("session_id", self.session_id)
        if not self.artifacts:
            raise ValueError("complete runtime results require original artifact references")
        object.__setattr__(self, "statistics", _statistics(self.statistics))
        device = self.environment.get("device")
        software = self.environment.get("software")
        if not isinstance(device, Mapping) or not isinstance(software, Mapping) or not software:
            raise ValueError("complete runtime environment requires observed device and software")
        if "clocks" not in self.environment:
            raise ValueError("runtime environment must state clocks or explicit null")
        _text("observed device uuid", device.get("uuid"))
        target = self.identity["gpu_target"]
        if any(device.get(name) != target[name] for name in ("architecture", "device_class")):
            raise ValueError("observed device differs from the stable workload target")
        measurement_identity = self.correlation_evidence.get("measurement_identity")
        if not isinstance(measurement_identity, Mapping):
            raise ValueError("complete runtime results require a measurement evidence identity")
        evidence = validate_measurement_evidence_identity(to_jsonable(measurement_identity))
        if (
            evidence["stable_workload_identity_digest"] != self.identity["identity_digest"]
            or evidence["exact_cuda_symbol"] != self.statistics.kernel_name
            or evidence["launch_signature"] != to_jsonable(self.statistics.launch_signature)
            or evidence["gpu_uuid"] != device["uuid"]
        ):
            raise ValueError("measurement evidence differs from workload, samples, launch or device")

    def require_request(self, request: RuntimeRequest) -> None:
        if type(request) is not RuntimeRequest:
            raise TypeError("runtime result must be paired with RuntimeRequest")
        if (
            self.request_id != request.request_id or self.request_digest != request.digest
            or self.identity != request.identity or self.case_id != request.case_id
            or self.capture_id != request.capture_id or self.timing_scope != request.timing_scope
        ):
            raise ValueError("runtime result belongs to a different request")
        if self.status == "complete" and self.statistics.instances != request.repeats:
            raise ValueError("runtime sample count differs from requested repeats")
        requested_uuid = request.device.get("uuid")
        if self.status == "complete" and requested_uuid is not None and requested_uuid != self.environment["device"]["uuid"]:
            raise ValueError("observed device UUID differs from the requested device")

    def payload(self) -> dict[str, Any]:
        return to_jsonable(self)

    @classmethod
    def from_payload(cls, value: Any) -> RuntimeResult:
        values = _payload_fields(value, cls)
        if values["statistics"] is not None:
            values["statistics"] = CuptiKernelStatistics(
                **_payload_fields(values["statistics"], CuptiKernelStatistics)
            )
        return cls(**values)


__all__ = ["RUNTIME_RESULT_SCHEMA_VERSION", "RuntimeResult", "RuntimeStatus"]
