"""Public contracts for the semantic-to-TileSight lowering boundary."""

# ruff: noqa: PLE0604

from .actors import DefaultModelingActorAssigner, validate_actor_assignments
from .assembler import (
    build_stage4_reports,
    build_stage5_cost_reports,
    build_stage6_lowering_results,
)
from .cache import (
    AccessCacheEvidence,
    AccessCostOwnership,
    CacheAccessBinding,
    CacheArchitectureSnapshot,
    CacheModelAssumptionSnapshot,
    CacheModelConfigSnapshot,
    CacheProjectionPolicy,
    CacheProjectionReport,
    CacheProjectionRequest,
    CacheProjectionResult,
    MemoryHierarchyEvidence,
    MemoryResourceCostOwnership,
    MemoryServiceCapacitySnapshot,
    MemoryTrafficEvidence,
)
from .cache_cost import (
    CacheIntegrationOutcome,
    CachePhaseCostProvider,
    PhaseMemoryServiceDemand,
    SharedMemoryPhaseEvidence,
    build_cache_phase_cost_provider,
)
from .cache_projection import evaluate_cache_projection, project_cache_problem
from .codec import decode_lowering_contract, encode_lowering_contract
from .components import (
    ComponentSelection,
    WorkComponentDescriptor,
    WorkComponentRegistry,
    builtin_work_component_registry,
)
from .contracts import *
from .contracts import __all__ as _contract_exports
from .costs import (
    CalibrationSource,
    CostContextContract,
    PhaseCostEvidence,
    PhaseCostResolution,
    ResourceCostEvidence,
    TileLangWorkloadCostOracle,
    WorkCalibrationModel,
    WorkCostContext,
    WorkCostCoverageReport,
    WorkCostCoverageSuite,
    WorkCostEnvironment,
    WorkCostProfile,
    default_work_cost_profile_path,
    load_work_cost_profile,
)
from .protocols import (
    ModelingActorAssigner,
    ResourceOrderBinder,
    SemanticInterpreter,
    StructuralDeriver,
    TopologyView,
    WorkComponentSelector,
)
from .resource_order import (
    DefaultResourceOrderBinder,
    resolve_pipeline_releases,
    validate_pipeline_release_bindings,
    validate_resource_orders,
)
from .results import (
    FullNativeArtifact,
    PeriodicArtifact,
    PeriodicScheduleSummary,
    TileSightLoweringResult,
    TileSightLoweringSuite,
)
from .work import TileLangSemanticInterpreter, build_work_multiplicity

__all__ = [
    *_contract_exports,
    "ComponentSelection",
    "DefaultModelingActorAssigner",
    "DefaultResourceOrderBinder",
    "WorkComponentDescriptor",
    "WorkComponentRegistry",
    "builtin_work_component_registry",
    "ModelingActorAssigner",
    "ResourceOrderBinder",
    "SemanticInterpreter",
    "StructuralDeriver",
    "TopologyView",
    "TileLangSemanticInterpreter",
    "WorkComponentSelector",
    "decode_lowering_contract",
    "encode_lowering_contract",
    "AccessCacheEvidence",
    "AccessCostOwnership",
    "CacheAccessBinding",
    "CacheArchitectureSnapshot",
    "CacheModelAssumptionSnapshot",
    "CacheModelConfigSnapshot",
    "CacheProjectionPolicy",
    "CacheProjectionReport",
    "CacheProjectionRequest",
    "CacheProjectionResult",
    "MemoryHierarchyEvidence",
    "MemoryResourceCostOwnership",
    "MemoryServiceCapacitySnapshot",
    "MemoryTrafficEvidence",
    "evaluate_cache_projection",
    "project_cache_problem",
    "CachePhaseCostProvider",
    "CacheIntegrationOutcome",
    "PhaseMemoryServiceDemand",
    "SharedMemoryPhaseEvidence",
    "build_cache_phase_cost_provider",
    "resolve_pipeline_releases",
    "validate_pipeline_release_bindings",
    "validate_actor_assignments",
    "build_work_multiplicity",
    "build_stage4_reports",
    "build_stage5_cost_reports",
    "build_stage6_lowering_results",
    "CalibrationSource",
    "CostContextContract",
    "PhaseCostEvidence",
    "PhaseCostResolution",
    "ResourceCostEvidence",
    "TileLangWorkloadCostOracle",
    "WorkCalibrationModel",
    "WorkCostContext",
    "WorkCostCoverageReport",
    "WorkCostCoverageSuite",
    "WorkCostEnvironment",
    "WorkCostProfile",
    "default_work_cost_profile_path",
    "load_work_cost_profile",
    "FullNativeArtifact",
    "PeriodicArtifact",
    "PeriodicScheduleSummary",
    "TileSightLoweringResult",
    "TileSightLoweringSuite",
    "validate_resource_orders",
]
