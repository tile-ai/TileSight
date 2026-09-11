"""Compatibility facade over the single canonical result definitions."""
from __future__ import annotations

from collections.abc import Mapping

from dataclasses import dataclass, field, fields, is_dataclass

from math import isfinite

from typing import Any, Literal

from tilesight_for_tilelang.contracts import content_digest

from tilesight_for_tilelang.contracts.core import (
    AnalysisProvenance,
    CensusReport,
    CompilationArtifact,
    DeviceInfo,
    Diagnostic,
    EntryArtifact,
    StageResult,
    _freeze_json_mapping,
)

from tilesight_for_tilelang.contracts.results.common import REPORT_SCHEMA_VERSION, MODEL_REPORT_SCHEMA_VERSION, _identifier, _digest, _unique, _rate, _nonnegative
from tilesight_for_tilelang.contracts.results.memory import MemoryTrafficReport, CacheAccessReport, CacheModelAssumptions, CacheTraversalProvenance, CacheHierarchyReport, CacheUtilizationFinding, CacheProjectionBlockerReport, SharedMemoryPhaseReport, RequestMemoryAnalysis
from tilesight_for_tilelang.contracts.results.performance import WorkCalibrationSelection, EvidenceReference, EvidenceRecord, PhaseResourceServiceReport, ModelCostContextReport, PhaseTimingReport, PhasePerformanceReport, PhaseDependencyReport, PhaseWorkBindingReport, RegionMembershipReport, CarryReport, PipelineBufferReport, ResourceOrderReport, OfficialRequestGraphSummary, PeriodicRegionReport, WholeKernelModelReport, PolicyThreshold, DiagnosisPolicySnapshot, NamedMetric, PerformanceDiagnosis, TileOperationAccessReport, TileOperationBufferReport, TileOperationReport, ModelRequestReport, ModelPerformanceReport, _contract_payload, _model_evidence_request_payload, _compute_model_evidence_digest, _compute_model_report_digest
from tilesight_for_tilelang.contracts.results.profile import PeriodicEstimate, NativeEstimate, NumericRequestResult, AdapterProfileReport
__all__ = [
    "MODEL_REPORT_SCHEMA_VERSION",
    "REPORT_SCHEMA_VERSION",
    "AdapterProfileReport",
    "CacheAccessReport",
    "CacheHierarchyReport",
    "CacheModelAssumptions",
    "CacheProjectionBlockerReport",
    "CacheTraversalProvenance",
    "CacheUtilizationFinding",
    "CarryReport",
    "DiagnosisPolicySnapshot",
    "EvidenceRecord",
    "EvidenceReference",
    "MemoryTrafficReport",
    "ModelCostContextReport",
    "ModelPerformanceReport",
    "ModelRequestReport",
    "NamedMetric",
    "NativeEstimate",
    "NumericRequestResult",
    "OfficialRequestGraphSummary",
    "PerformanceDiagnosis",
    "PeriodicEstimate",
    "PeriodicRegionReport",
    "PhaseDependencyReport",
    "PhasePerformanceReport",
    "PhaseResourceServiceReport",
    "PhaseTimingReport",
    "PhaseWorkBindingReport",
    "PipelineBufferReport",
    "PolicyThreshold",
    "RegionMembershipReport",
    "RequestMemoryAnalysis",
    "ResourceOrderReport",
    "SharedMemoryPhaseReport",
    "TileOperationAccessReport",
    "TileOperationBufferReport",
    "TileOperationReport",
    "WholeKernelModelReport",
    "WorkCalibrationSelection",
]
