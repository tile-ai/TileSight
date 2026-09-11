"""Canonical profile result contracts."""
from __future__ import annotations

from collections.abc import Mapping

from dataclasses import dataclass, field, fields, is_dataclass

from math import isfinite

from typing import Any, Literal

from .. import content_digest

from ..core import (
    AnalysisProvenance,
    CensusReport,
    CompilationArtifact,
    DeviceInfo,
    Diagnostic,
    EntryArtifact,
    StageResult,
    _freeze_json_mapping,
)

from .common import REPORT_SCHEMA_VERSION, MODEL_REPORT_SCHEMA_VERSION, _identifier, _digest, _unique, _rate, _nonnegative
from .memory import MemoryTrafficReport, CacheAccessReport, CacheModelAssumptions, CacheTraversalProvenance, CacheHierarchyReport, CacheUtilizationFinding, CacheProjectionBlockerReport, SharedMemoryPhaseReport, RequestMemoryAnalysis
from .performance import WorkCalibrationSelection, EvidenceReference, EvidenceRecord, PhaseResourceServiceReport, ModelCostContextReport, PhaseTimingReport, PhasePerformanceReport, PhaseDependencyReport, PhaseWorkBindingReport, RegionMembershipReport, CarryReport, PipelineBufferReport, ResourceOrderReport, OfficialRequestGraphSummary, PeriodicRegionReport, WholeKernelModelReport, PolicyThreshold, DiagnosisPolicySnapshot, NamedMetric, PerformanceDiagnosis, TileOperationAccessReport, TileOperationBufferReport, TileOperationReport, ModelRequestReport, ModelPerformanceReport, _contract_payload, _model_evidence_request_payload, _compute_model_evidence_digest, _compute_model_report_digest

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
    orderings_explored: int | None = None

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
        if self.orderings_explored is not None and (
            type(self.orderings_explored) is not int or self.orderings_explored < 0
        ):
            raise ValueError("orderings_explored must be non-negative or unknown")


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
    memory_analysis: RequestMemoryAnalysis | None = None

    def __post_init__(self) -> None:
        if not self.request_id:
            raise ValueError("numeric request ID must be non-empty")
        for name in ("phase_cost_count", "context_count"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        object.__setattr__(self, "periodic", tuple(self.periodic))
        object.__setattr__(self, "profile_ids", tuple(self.profile_ids))
        object.__setattr__(self, "diagnostics", tuple(self.diagnostics))
        if self.memory_analysis is None:
            raise ValueError("numeric request result requires memory-analysis status")
        if self.memory_analysis.request_id != self.request_id:
            raise ValueError("numeric and memory request IDs differ")
        if self.executable_scope == "periodic":
            if (
                not self.periodic
                or self.native is not None
                or self.numeric_scope is None
            ):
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
    model_performance: ModelPerformanceReport | None = None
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
        if (
            self.model_performance is not None
            and type(self.model_performance) is not ModelPerformanceReport
        ):
            raise TypeError("model_performance must be ModelPerformanceReport or None")
        for name in ("semantic_plan", "semantic_analysis", "readiness"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(
                    self, name, _freeze_json_mapping(f"report {name}", value)
                )
        by_stage = {item.stage: item for item in self.stages}
        if len(by_stage) != len(self.stages):
            raise ValueError("stage names must be unique")
        report_stage = by_stage.get("model_report")
        if report_stage is not None:
            if (
                not report_stage.requested
                or report_stage.status in {"skipped", "failed"}
            ) and self.model_performance is not None:
                raise ValueError("inactive model_report stage cannot carry a report")
            if (
                report_stage.requested
                and report_stage.status == "complete"
                and self.model_performance is None
            ):
                raise ValueError("complete model_report stage requires a report")
        if self.model_performance is not None:
            if self.model_performance.schema_version != MODEL_REPORT_SCHEMA_VERSION:
                raise ValueError("unsupported nested model performance report schema")
            numeric_ids = tuple(item.request_id for item in self.numeric_results)
            model_ids = tuple(
                item.request_id for item in self.model_performance.request_reports
            )
            if set(numeric_ids) != set(model_ids) or len(numeric_ids) != len(model_ids):
                raise ValueError("numeric and model report requests differ")
            numeric_by_id = {item.request_id: item for item in self.numeric_results}
            if self.semantic_plan is not None:
                embedded_digest = self.semantic_plan.get("facts_digest")
                if embedded_digest != self.model_performance.semantic_facts_digest:
                    raise ValueError(
                        "model report semantic facts digest differs from semantic plan"
                    )
            for request in self.model_performance.request_reports:
                numeric = numeric_by_id[request.request_id]
                if (
                    request.request_scope != numeric.request_scope
                    or request.executable_scope != numeric.executable_scope
                    or request.numeric_scope != numeric.numeric_scope
                    or request.status != numeric.overall_status
                    or request.error_code != numeric.error_code
                    or request.memory != numeric.memory_analysis
                ):
                    raise ValueError("model request differs from numeric request")
                periodic_by_region = {
                    item.region_id: item for item in numeric.periodic
                }
                if set(periodic_by_region) != {
                    item.region_id for item in request.periodic_regions
                }:
                    raise ValueError("model and numeric periodic regions differ")
                for item in request.periodic_regions:
                    numeric_periodic = periodic_by_region[item.region_id]
                    if (
                        item.selected_ii_s != numeric_periodic.selected_ii_s
                        or item.best_ii_s != numeric_periodic.best_ii_s
                        or item.worst_ii_s != numeric_periodic.worst_ii_s
                        or item.resource_ii_s != numeric_periodic.resource_ii_s
                        or item.recurrence_ii_s != numeric_periodic.recurrence_ii_s
                        or item.credit_ii_s != numeric_periodic.credit_ii_s
                        or item.search_complete != numeric_periodic.search_complete
                        or item.endpoint_scope != numeric_periodic.endpoint_scope
                        or item.phase_starts != numeric_periodic.phase_starts
                        or item.resource_orders != numeric_periodic.resource_orders
                        or item.orderings_explored
                        != numeric_periodic.orderings_explored
                    ):
                        raise ValueError("model periodic result differs from numeric")
                if (request.whole_kernel is None) != (numeric.native is None):
                    raise ValueError("model and numeric native result presence differs")
                if request.whole_kernel is not None and numeric.native is not None:
                    whole = request.whole_kernel
                    native = numeric.native
                    if (
                        whole.kernel_body_s != native.kernel_body_s
                        or whole.total_s != native.total_s
                        or whole.per_work_unit_s != native.per_work_unit_s
                        or whole.resident_ctas_per_sm
                        != native.resident_ctas_per_sm
                        or whole.effective_resident_ctas_per_sm
                        != native.effective_resident_ctas_per_sm
                        or whole.waves != native.waves
                    ):
                        raise ValueError("model native result differs from numeric")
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

