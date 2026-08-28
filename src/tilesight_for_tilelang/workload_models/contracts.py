"""Backend-independent workload calibration and cost-evidence contracts."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from math import isfinite
from typing import Any, Literal, Protocol, runtime_checkable

from ..contracts import content_digest
from ..facts import AnalysisFactView
from ..models import Diagnostic

JsonValue = Any


def _freeze_json(value: Any) -> JsonValue:
    if type(value) is FrozenJsonMap:
        return value
    if type(value) is dict:
        return FrozenJsonMap(value)
    if type(value) in {tuple, list}:
        return tuple(_freeze_json(item) for item in value)
    if value is None or type(value) in {str, int, bool}:
        return value
    if type(value) is float:
        if not isfinite(value):
            raise TypeError("workload contract JSON floats must be finite")
        return value
    if isinstance(value, Mapping):
        raise TypeError("workload contract mappings must use a plain dict")
    raise TypeError(f"workload contract value {type(value).__name__} is not JSON data")


@dataclass(frozen=True)
class FrozenJsonMap(Mapping[str, JsonValue]):
    """Small immutable mapping with deterministic key order."""

    _items: tuple[tuple[str, JsonValue], ...]

    def __init__(self, value: Mapping[str, Any] | None = None) -> None:
        if value is None:
            raw_items: tuple[tuple[str, Any], ...] = ()
        elif type(value) is dict:
            raw_items = tuple(value.items())
        elif type(value) is FrozenJsonMap:
            raw_items = value._items
        else:
            raise TypeError("workload contract mappings must use a plain dict")
        if any(type(key) is not str for key, _item in raw_items):
            raise TypeError("workload contract mapping keys must be exact strings")
        items = tuple(
            (key, _freeze_json(item))
            for key, item in sorted(raw_items, key=lambda pair: pair[0])
        )
        object.__setattr__(self, "_items", items)

    def __getitem__(self, key: str) -> JsonValue:
        for candidate, value in self._items:
            if candidate == key:
                return value
        raise KeyError(key)

    def __iter__(self) -> Iterator[str]:
        return (key for key, _value in self._items)

    def __len__(self) -> int:
        return len(self._items)


_FORBIDDEN_KEY_FIELDS = frozenset(
    {
        "kernel_id",
        "kernel_name",
        "phase_id",
        "phase_ids",
        "file",
        "file_path",
        "source_path",
    }
)


@dataclass(frozen=True)
class WorkloadExecutionKey:
    schema_version: str
    subject_kind: str
    workload: Mapping[str, Any]
    implementation: Mapping[str, Any] = field(default_factory=dict)
    digest: str = field(init=False)

    def __post_init__(self) -> None:
        workload = FrozenJsonMap(self.workload)
        implementation = FrozenJsonMap(self.implementation)
        forbidden = (_FORBIDDEN_KEY_FIELDS & set(workload)) | (
            _FORBIDDEN_KEY_FIELDS & set(implementation)
        )
        if forbidden:
            raise ValueError(
                "workload identity cannot contain diagnostic/program IDs: "
                f"{sorted(forbidden)}"
            )
        object.__setattr__(self, "workload", workload)
        object.__setattr__(self, "implementation", implementation)
        object.__setattr__(
            self,
            "digest",
            content_digest(
                {
                    "schema_version": self.schema_version,
                    "subject_kind": self.subject_kind,
                    "workload": workload,
                    "implementation": implementation,
                }
            ),
        )


@dataclass(frozen=True)
class CompatibilityConstraints:
    adapter_versions: tuple[str, ...] = ()
    tilelang_versions: tuple[str, ...] = ()
    cuda_versions: tuple[str, ...] = ()
    component_versions: tuple[str, ...] = ()


@dataclass(frozen=True)
class CalibrationApplicability:
    target_kind: str
    target_arch: str
    sm_clock_mhz: int | None = None
    sm_clock_tolerance_mhz: int = 0
    memory_clock_mhz: int | None = None
    clock_lock_state: Literal["locked", "unlocked", "unknown"] = "unknown"
    power_limit_w: int | None = None
    resident_ctas_per_sm: int | None = None
    wave_kind: Literal["full", "tail", "underfilled", "any"] = "any"
    active_ctas: int | None = None
    compatibility: CompatibilityConstraints = field(default_factory=CompatibilityConstraints)
    extensions: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.sm_clock_tolerance_mhz < 0:
            raise ValueError("sm_clock_tolerance_mhz cannot be negative")
        for label, value in (
            ("sm_clock_mhz", self.sm_clock_mhz),
            ("memory_clock_mhz", self.memory_clock_mhz),
            ("power_limit_w", self.power_limit_w),
            ("resident_ctas_per_sm", self.resident_ctas_per_sm),
            ("active_ctas", self.active_ctas),
        ):
            if value is not None and value <= 0:
                raise ValueError(f"{label} must be positive")
        object.__setattr__(self, "extensions", FrozenJsonMap(self.extensions))


@dataclass(frozen=True)
class WaveExecutionContext:
    wave_kind: Literal["full", "tail", "underfilled"]
    wave_index: int
    physical_sm_count: int
    active_physical_sms: int
    resident_ctas_per_sm: int
    active_ctas: int
    work_units: int
    extensions: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.wave_index < 0:
            raise ValueError("wave_index cannot be negative")
        for label, value in (
            ("physical_sm_count", self.physical_sm_count),
            ("active_physical_sms", self.active_physical_sms),
            ("resident_ctas_per_sm", self.resident_ctas_per_sm),
            ("active_ctas", self.active_ctas),
            ("work_units", self.work_units),
        ):
            if value <= 0:
                raise ValueError(f"{label} must be positive")
        if self.active_physical_sms > self.physical_sm_count:
            raise ValueError("active_physical_sms cannot exceed physical_sm_count")
        object.__setattr__(self, "extensions", FrozenJsonMap(self.extensions))


@dataclass(frozen=True)
class TargetCapabilities:
    target_kind: str
    target_arch: str
    fact_schema: str
    extensions: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "extensions", FrozenJsonMap(self.extensions))


@dataclass(frozen=True)
class BindingCandidate:
    candidate_id: str
    component_schema: str
    facts_digest: str
    phase_ids: tuple[str, ...]
    consumed_fact_refs: tuple[str, ...]
    attributes: Mapping[str, Any] = field(default_factory=dict)
    diagnostics: tuple[Diagnostic, ...] = ()

    def __post_init__(self) -> None:
        if not self.phase_ids:
            raise ValueError("a binding candidate must reference at least one phase")
        object.__setattr__(self, "attributes", FrozenJsonMap(self.attributes))


@dataclass(frozen=True)
class CalibrationObservation:
    schema_id: str
    metrics: Mapping[str, Any]
    payload_digest: str
    provenance: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "metrics", FrozenJsonMap(self.metrics))
        object.__setattr__(self, "provenance", FrozenJsonMap(self.provenance))


EvidenceSource = Literal["user_override", "measured", "projected", "capacity", "fallback"]
TimingComponent = Literal["completion_latency", "resource_service", "resource_offset"]


@dataclass(frozen=True)
class CostEvidence:
    evidence_id: str
    component_schema: str
    target_phase_ids: tuple[str, ...]
    timing_component: TimingComponent
    value_s: float
    source_kind: EvidenceSource
    resource: str | None = None
    priority: int = 0
    workload_key_digest: str | None = None
    calibration_entry_digest: str | None = None
    payload_digest: str | None = None
    uncertainty_s: float | None = None
    attributes: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.target_phase_ids:
            raise ValueError("cost evidence must target at least one phase")
        if self.value_s < 0.0:
            raise ValueError("cost evidence cannot be negative")
        if self.uncertainty_s is not None and self.uncertainty_s < 0.0:
            raise ValueError("cost uncertainty cannot be negative")
        if self.timing_component.startswith("resource_") and self.resource is None:
            raise ValueError("resource timing evidence requires a resource name")
        if self.timing_component == "completion_latency" and self.resource is not None:
            raise ValueError("completion latency evidence cannot name a resource")
        object.__setattr__(self, "attributes", FrozenJsonMap(self.attributes))


@dataclass(frozen=True)
class CostProposal:
    component_schema: str
    implementation_id: str
    candidate_id: str
    facts_digest: str
    evidence: tuple[CostEvidence, ...]
    diagnostics: tuple[Diagnostic, ...] = ()


@dataclass(frozen=True)
class ComponentAnalysisRecord:
    component_schema: str
    implementation_id: str
    facts_digest: str
    candidate_ids: tuple[str, ...]
    consumed_fact_refs: tuple[str, ...]
    workload_key_digests: tuple[str, ...]
    calibration_entry_digests: tuple[str, ...]
    evidence_ids: tuple[str, ...]
    diagnostics: tuple[Diagnostic, ...] = ()


@runtime_checkable
class WorkloadModelComponent(Protocol):
    component_id: str
    schema_version: str

    def find_candidates(
        self, facts: AnalysisFactView
    ) -> tuple[BindingCandidate, ...]: ...

    def build_key(self, candidate: BindingCandidate) -> WorkloadExecutionKey: ...

    def decode_calibration(self, entry: Any) -> CalibrationObservation: ...

    def resolve(
        self,
        candidate: BindingCandidate,
        observation: CalibrationObservation,
        wave: WaveExecutionContext,
    ) -> CostProposal: ...


__all__ = [
    "BindingCandidate",
    "CalibrationApplicability",
    "CalibrationObservation",
    "CompatibilityConstraints",
    "ComponentAnalysisRecord",
    "CostEvidence",
    "CostProposal",
    "FrozenJsonMap",
    "TargetCapabilities",
    "WaveExecutionContext",
    "WorkloadExecutionKey",
    "WorkloadModelComponent",
]
