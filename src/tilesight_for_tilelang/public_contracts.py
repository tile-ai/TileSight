"""Stable data-only contracts returned by the public Python API and CLI."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite
from typing import Any, Literal

from .models import (
    AnalysisProvenance,
    CensusReport,
    CompilationArtifact,
    DeviceInfo,
    Diagnostic,
    EntryArtifact,
    StageResult,
    _freeze_json_mapping,
)

REPORT_SCHEMA_VERSION = "tilesight-for-tilelang-profile/1.0"


@dataclass(frozen=True)
class WorkCalibrationSelection:
    requested: str | None
    profile_id: str | None
    profile_digest: str | None
    target_arch: str | None = None
    gpu_name: str | None = None
    sm_clock_mhz: int | None = None
    clock_lock_state: str | None = None
    model_count: int = 0
    source_count: int = 0

    def __post_init__(self) -> None:
        for name in ("model_count", "source_count"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")


@dataclass(frozen=True)
class PeriodicEstimate:
    region_id: str
    selected_ii_s: float
    best_ii_s: float
    worst_ii_s: float
    resource_ii_s: float
    recurrence_ii_s: float
    credit_ii_s: float
    search_complete: bool
    endpoint_scope: Literal["model_exhaustive", "searched"]
    phase_starts: tuple[tuple[str, float], ...]
    resource_orders: tuple[tuple[str, tuple[str, ...]], ...]

    def __post_init__(self) -> None:
        if type(self.region_id) is not str or not self.region_id:
            raise ValueError("periodic region ID must be non-empty")
        for name in (
            "selected_ii_s",
            "best_ii_s",
            "worst_ii_s",
            "resource_ii_s",
            "recurrence_ii_s",
            "credit_ii_s",
        ):
            value = float(getattr(self, name))
            if not isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")
            object.__setattr__(self, name, value)
        if not self.best_ii_s <= self.selected_ii_s <= self.worst_ii_s:
            raise ValueError("selected II must lie inside the reported envelope")


@dataclass(frozen=True)
class NativeEstimate:
    kernel_body_s: float
    total_s: float
    per_work_unit_s: float
    resident_ctas_per_sm: int
    effective_resident_ctas_per_sm: int
    waves: int

    def __post_init__(self) -> None:
        for name in ("kernel_body_s", "total_s", "per_work_unit_s"):
            value = float(getattr(self, name))
            if not isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")
            object.__setattr__(self, name, value)
        if self.total_s < self.kernel_body_s:
            raise ValueError("total time cannot be smaller than kernel-body time")
        for name in (
            "resident_ctas_per_sm",
            "effective_resident_ctas_per_sm",
            "waves",
        ):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive integer")


@dataclass(frozen=True)
class NumericRequestResult:
    request_id: str
    request_scope: Literal["periodic_dag", "full_native"]
    numeric_scope: str | None
    overall_status: str
    executable_scope: Literal["none", "periodic", "full_native"]
    error_code: str | None
    periodic: tuple[PeriodicEstimate, ...] = ()
    native: NativeEstimate | None = None
    phase_cost_count: int = 0
    context_count: int = 0
    profile_ids: tuple[str, ...] = ()
    diagnostics: tuple[Diagnostic, ...] = ()

    def __post_init__(self) -> None:
        if not self.request_id:
            raise ValueError("numeric request ID must be non-empty")
        for name in ("phase_cost_count", "context_count"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        object.__setattr__(self, "periodic", tuple(self.periodic))
        object.__setattr__(self, "profile_ids", tuple(self.profile_ids))
        object.__setattr__(self, "diagnostics", tuple(self.diagnostics))
        if self.executable_scope == "periodic":
            if not self.periodic or self.native is not None or self.numeric_scope is None:
                raise ValueError("periodic result has inconsistent numeric payload")
        elif self.executable_scope == "full_native":
            if self.periodic or self.native is None or self.numeric_scope is None:
                raise ValueError("full-native result has inconsistent numeric payload")
        elif self.periodic or self.native is not None or self.numeric_scope is not None:
            raise ValueError("non-executable result cannot carry numeric payload")


@dataclass(frozen=True)
class AdapterProfileReport:
    census: CensusReport | None
    semantic_plan: dict[str, Any] | None
    semantic_analysis: dict[str, Any] | None
    readiness: dict[str, Any] | None
    numeric_results: tuple[NumericRequestResult, ...] = ()
    schema_version: str = REPORT_SCHEMA_VERSION
    stages: tuple[StageResult, ...] = ()
    entry: EntryArtifact | None = None
    compilation: CompilationArtifact | None = None
    device: DeviceInfo | None = None
    calibration: WorkCalibrationSelection | None = None
    analysis_provenance: AnalysisProvenance | None = None
    overall_status: Literal["complete", "partial", "failed"] = field(init=False)

    def __post_init__(self) -> None:
        if self.schema_version != REPORT_SCHEMA_VERSION:
            raise ValueError("unsupported public report schema")
        object.__setattr__(self, "stages", tuple(self.stages))
        object.__setattr__(self, "numeric_results", tuple(self.numeric_results))
        for name in ("semantic_plan", "semantic_analysis", "readiness"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(
                    self, name, _freeze_json_mapping(f"report {name}", value)
                )
        by_stage = {item.stage: item for item in self.stages}
        if len(by_stage) != len(self.stages):
            raise ValueError("stage names must be unique")
        if any(
            by_stage.get(name) is not None and by_stage[name].status == "failed"
            for name in ("entry", "semantic")
        ):
            status = "failed"
        else:
            requested = tuple(item for item in self.stages if item.requested)
            status = (
                "partial"
                if any(item.status in {"partial", "failed"} for item in requested)
                else "complete"
            )
        object.__setattr__(self, "overall_status", status)


__all__ = [
    "REPORT_SCHEMA_VERSION",
    "AdapterProfileReport",
    "NativeEstimate",
    "NumericRequestResult",
    "PeriodicEstimate",
    "WorkCalibrationSelection",
]
