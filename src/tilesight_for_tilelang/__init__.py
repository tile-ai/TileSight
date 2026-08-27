"""Stable public facade for TileSight for TileLang.

Ordinary callers should import from this package root. Adapter extension and
development APIs live in explicit submodules so that adding a decoder, cost
component, calibration source, or model backend does not grow the stable
surface accidentally.
"""

from __future__ import annotations

from importlib import import_module
import warnings

from .api import profile, profile_primfunc, profile_tilelang_kernel
from .models import AdapterProfileReport, Diagnostic, KernelEntry, ProfileOutcome

__all__ = [
    "AdapterProfileReport",
    "Diagnostic",
    "KernelEntry",
    "ProfileOutcome",
    "profile",
    "profile_primfunc",
    "profile_tilelang_kernel",
]

__version__ = "0.2.0"


# Compatibility only: these names were exported from the package root before
# the 0.2.x public-surface audit. Their implementations remain supported from
# the named submodules; only the ambiguous root-level aliases are deprecated.
_LEGACY_EXPORTS: dict[str, tuple[str, str]] = {
    "ActorDomainPlan": ("models", "ActorDomainPlan"),
    "AnalysisFactView": ("facts", "AnalysisFactView"),
    "AnalysisPlanBundle": ("models", "AnalysisPlanBundle"),
    "AnalysisProvenance": ("models", "AnalysisProvenance"),
    "CalibrationManifest": ("calibration_registry", "CalibrationManifest"),
    "CalibrationManifestEntry": ("calibration_registry", "CalibrationManifestEntry"),
    "CalibrationMatch": ("calibration_registry", "CalibrationMatch"),
    "CalibrationProvenance": ("calibration", "CalibrationProvenance"),
    "CalibrationRegistry": ("calibration_registry", "CalibrationRegistry"),
    "CalibrationSelection": ("models", "CalibrationSelection"),
    "CapacityPlanCostOracle": ("costs", "CapacityPlanCostOracle"),
    "CensusReport": ("models", "CensusReport"),
    "CompilationArtifact": ("models", "CompilationArtifact"),
    "CompilationCacheKey": ("models", "CompilationCacheKey"),
    "CompositePlanCostOracle": ("costs", "CompositePlanCostOracle"),
    "DEFAULT_GPU_REGISTRY": ("gpu_registry", "DEFAULT_GPU_REGISTRY"),
    "DeviceInfo": ("models", "DeviceInfo"),
    "ElementwiseOp": ("models", "ElementwiseOp"),
    "EntryArtifact": ("models", "EntryArtifact"),
    "ExactPrimitiveCalibration": ("costs", "ExactPrimitiveCalibration"),
    "ExactPrimitiveCostOracle": ("costs", "ExactPrimitiveCostOracle"),
    "GPUProfile": ("gpu_registry", "GPUProfile"),
    "GPURegistry": ("gpu_registry", "GPURegistry"),
    "KernelPlan": ("models", "KernelPlan"),
    "ModelFeasibleBoundPlanCostOracle": ("costs", "ModelFeasibleBoundPlanCostOracle"),
    "PhaseCost": ("costs", "PhaseCost"),
    "PhasePhysicalBinding": ("models", "PhasePhysicalBinding"),
    "PrimitiveCalibrationKey": ("costs", "PrimitiveCalibrationKey"),
    "PrimitiveExecutionSignature": ("costs", "PrimitiveExecutionSignature"),
    "PrimitiveGraphOptions": ("primitive_graph", "PrimitiveGraphOptions"),
    "PrimitiveWorkSignature": ("costs", "PrimitiveWorkSignature"),
    "ReductionOp": ("models", "ReductionOp"),
    "ResourceCapacity": ("calibration", "ResourceCapacity"),
    "ResourceCapacityProfile": ("calibration", "ResourceCapacityProfile"),
    "ResourceCost": ("costs", "ResourceCost"),
    "SchedulePlan": ("models", "SchedulePlan"),
    "SourceReferencePlan": ("models", "SourceReferencePlan"),
    "StageResult": ("models", "StageResult"),
    "TmaStreamCalibration": ("calibration", "TmaStreamCalibration"),
    "TmaStreamWorkloadKey": ("calibration", "TmaStreamWorkloadKey"),
    "WgmmaWorkloadCalibration": ("calibration", "WgmmaWorkloadCalibration"),
    "WgmmaWorkloadKey": ("calibration", "WgmmaWorkloadKey"),
    "WorkloadCalibration": ("calibration", "WorkloadCalibration"),
    "analyze_gemm_primfunc": ("api", "analyze_gemm_primfunc"),
    "analyze_primfunc": ("api", "analyze_primfunc"),
    "analyze_tilelang_kernel": ("api", "analyze_tilelang_kernel"),
    "bind_profile_to_tilesight_arch": ("calibration", "bind_profile_to_tilesight_arch"),
    "build_primitive_analysis_bundle": ("primitive_graph", "build_primitive_analysis_bundle"),
    "build_primitive_schedule_plan": ("primitive_graph", "build_primitive_schedule_plan"),
    "default_calibration_registry": ("calibration_registry", "default_calibration_registry"),
    "gemm_tensor_calibration": ("calibration", "gemm_tensor_calibration"),
    "infer_primitive_graph_options": ("primitive_graph", "infer_primitive_graph_options"),
    "load_calibration_manifest": ("calibration_registry", "load_calibration_manifest"),
    "model_gemm_analysis_bundle": ("api", "model_gemm_analysis_bundle"),
    "model_primitive_analysis_bundle": ("api", "model_primitive_analysis_bundle"),
    "profile_analysis_bundle": ("outcome", "profile_analysis_bundle"),
    "profile_from_tilesight_arch": ("calibration", "profile_from_tilesight_arch"),
    "registered_primitive_graph_types": ("primitive_graph", "registered_primitive_graph_types"),
    "tma_stream_calibration_from_mapping": ("calibration", "tma_stream_calibration_from_mapping"),
    "wgmma_workload_calibration_from_mapping": ("calibration", "wgmma_workload_calibration_from_mapping"),
}


def __getattr__(name: str):
    target = _LEGACY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attribute_name = target
    warnings.warn(
        f"Importing {name} from tilesight_for_tilelang is deprecated; import it "
        f"from tilesight_for_tilelang.{module_name} instead. The package-root "
        "alias will be removed in v0.3.0.",
        DeprecationWarning,
        stacklevel=2,
    )
    value = getattr(import_module(f".{module_name}", __name__), attribute_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__) | set(_LEGACY_EXPORTS))
