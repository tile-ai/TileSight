"""Compatibility facade for the canonical vNext contracts and validators."""
from __future__ import annotations

from importlib import import_module as _import_module
from collections import Counter
from collections.abc import Mapping
from collections.abc import Sequence
from dataclasses import dataclass
from dataclasses import field
from dataclasses import fields
from dataclasses import is_dataclass
from dataclasses import replace
from enum import Enum
from functools import cache
from itertools import pairwise
from math import isfinite
from tilesight_for_tilelang.contracts import content_digest
from tilesight_for_tilelang.contracts.core import Diagnostic
from tilesight_for_tilelang.contracts.core import FactSource
from tilesight_for_tilelang.contracts.core import _FrozenJsonMap
from tilesight_for_tilelang.contracts.core import _mapping_items
from tilesight_for_tilelang.contracts.relations import semantic_region_ancestors
from tilesight_for_tilelang.contracts.relations import semantic_region_precedes
from tilesight_for_tilelang.contracts.relations import semantic_region_preorder
from types import UnionType
from typing import Any
from typing import Literal
from typing import Union
from typing import get_args
from typing import get_origin
from typing import get_type_hints
import re
from tilesight_for_tilelang.contracts.schema.common import VNEXT_SCHEMA_VERSION
from tilesight_for_tilelang.contracts.schema.common import _resolved_type_hints
from tilesight_for_tilelang.contracts.schema.common import CoverageState
from tilesight_for_tilelang.contracts.schema.semantic import OccurrenceState
from tilesight_for_tilelang.contracts.schema.physical import BindingKind
from tilesight_for_tilelang.contracts.schema.physical import BindingScope
from tilesight_for_tilelang.contracts.schema.semantic import ExpressionClass
from tilesight_for_tilelang.contracts.schema.semantic import CallEffect
from tilesight_for_tilelang.contracts.schema.semantic import SemanticOperationKind
from tilesight_for_tilelang.contracts.schema.semantic import SemanticControlKind
from tilesight_for_tilelang.contracts.schema.semantic import SemanticRegionKind
from tilesight_for_tilelang.contracts.schema.semantic import SemanticAxisKind
from tilesight_for_tilelang.contracts.schema.semantic import SemanticBufferScope
from tilesight_for_tilelang.contracts.schema.semantic import SemanticDependencyKind
from tilesight_for_tilelang.contracts.schema.graph import CompletionSemantics
from tilesight_for_tilelang.contracts.schema.physical import PhysicalInstructionKind
from tilesight_for_tilelang.contracts.schema.physical import PhysicalControlKind
from tilesight_for_tilelang.contracts.schema.physical import PhysicalThreadKind
from tilesight_for_tilelang.contracts.schema.common import PhysicalTransportKind
from tilesight_for_tilelang.contracts.schema.physical import PhysicalTransportDirection
from tilesight_for_tilelang.contracts.schema.physical import PhysicalReductionTopology
from tilesight_for_tilelang.contracts.schema.physical import PhysicalMemoryScope
from tilesight_for_tilelang.contracts.schema.physical import PhysicalRegisterPolicy
from tilesight_for_tilelang.contracts.schema.physical import PhysicalLimitingResource
from tilesight_for_tilelang.contracts.schema.graph import ResolvedActorRole
from tilesight_for_tilelang.contracts.schema.graph import ResolvedRegionKind
from tilesight_for_tilelang.contracts.schema.graph import GraphHintKind
from tilesight_for_tilelang.contracts.schema.graph import GraphHintPolicy
from tilesight_for_tilelang.contracts.schema.graph import ResolvedResourceKind
from tilesight_for_tilelang.contracts.schema.graph import ResolvedResourceOrderPolicy
from tilesight_for_tilelang.contracts.schema.semantic import LayoutKind
from tilesight_for_tilelang.contracts.schema.graph import DerivedEvidenceStatus
from tilesight_for_tilelang.contracts.schema.graph import PhaseGroupingRationale
from tilesight_for_tilelang.contracts.schema.common import _require_choice
from tilesight_for_tilelang.contracts.schema.common import _deep_immutable
from tilesight_for_tilelang.contracts.schema.common import _require_instance_tuple
from tilesight_for_tilelang.contracts.schema.common import _require_json_mapping
from tilesight_for_tilelang.contracts.schema.common import _collect_type_errors
from tilesight_for_tilelang.contracts.schema.semantic import _require_json_literal
from tilesight_for_tilelang.contracts.schema.semantic import _FLOAT_LITERAL_WIDTHS
from tilesight_for_tilelang.contracts.schema.semantic import FloatLiteralFact
from tilesight_for_tilelang.contracts.schema.semantic import OccurrenceDisposition
from tilesight_for_tilelang.contracts.schema.semantic import SemanticAxisFact
from tilesight_for_tilelang.contracts.schema.semantic import SemanticBufferFact
from tilesight_for_tilelang.contracts.schema.semantic import SemanticLaunchFact
from tilesight_for_tilelang.contracts.schema.semantic import ValueExpressionFact
from tilesight_for_tilelang.contracts.schema.semantic import VariableDefinitionFact
from tilesight_for_tilelang.contracts.schema.semantic import BufferAccessFact
from tilesight_for_tilelang.contracts.schema.semantic import LogicalDomainFact
from tilesight_for_tilelang.contracts.schema.semantic import LayoutMappingFact
from tilesight_for_tilelang.contracts.schema.semantic import PrimitiveArgument
from tilesight_for_tilelang.contracts.schema.semantic import PrimitiveCallPayload
from tilesight_for_tilelang.contracts.schema.semantic import _CALL_EFFECT_RANK
from tilesight_for_tilelang.contracts.schema.semantic import PrimitiveCallOccurrence
from tilesight_for_tilelang.contracts.schema.semantic import SemanticAnnotationFact
from tilesight_for_tilelang.contracts.schema.semantic import SemanticOperationFact
from tilesight_for_tilelang.contracts.schema.semantic import ControlFact
from tilesight_for_tilelang.contracts.schema.semantic import SemanticRegionFact
from tilesight_for_tilelang.contracts.schema.semantic import SemanticLoopFact
from tilesight_for_tilelang.contracts.schema.semantic import SemanticStateCarryFact
from tilesight_for_tilelang.contracts.schema.semantic import ExplicitDependencyFact
from tilesight_for_tilelang.contracts.schema.semantic import SemanticFact
from tilesight_for_tilelang.contracts.schema.semantic import SemanticProgramTree
from tilesight_for_tilelang.contracts.schema.semantic import KernelPlan
from tilesight_for_tilelang.contracts.schema.graph import _require_derived_status
from tilesight_for_tilelang.contracts.schema.graph import _known_extent
from tilesight_for_tilelang.contracts.schema.graph import LogicalMultiplicityEvidence
from tilesight_for_tilelang.contracts.schema.graph import AccessCanonicalizationEvidence
from tilesight_for_tilelang.contracts.schema.graph import ContractionDomainEvidence
from tilesight_for_tilelang.contracts.schema.graph import ActorIntentEvidence
from tilesight_for_tilelang.contracts.schema.graph import MmaLoweringPolicyEvidence
from tilesight_for_tilelang.contracts.schema.graph import DependencyDerivationEvidence
from tilesight_for_tilelang.contracts.schema.graph import CompletionDerivationEvidence
from tilesight_for_tilelang.contracts.schema.graph import StateDerivationEvidence
from tilesight_for_tilelang.contracts.schema.graph import UnknownDerivedEvidence
from tilesight_for_tilelang.contracts.schema.graph import DerivedEvidencePayload
from tilesight_for_tilelang.contracts.schema.graph import DerivedEvidenceRecord
from tilesight_for_tilelang.contracts.schema.graph import CandidateScheduleAction
from tilesight_for_tilelang.contracts.schema.graph import PhaseGroupingEvidence
from tilesight_for_tilelang.contracts.schema.graph import GraphConstructionHint
from tilesight_for_tilelang.contracts.schema.graph import AcceptedGraphConstructionHints
from tilesight_for_tilelang.contracts.schema.physical import PhysicalCheckpoint
from tilesight_for_tilelang.contracts.schema.physical import PhysicalOccurrenceCoverage
from tilesight_for_tilelang.contracts.schema.physical import PhysicalCompiledKernelEvidence
from tilesight_for_tilelang.contracts.schema.physical import PhysicalLaunchEvidence
from tilesight_for_tilelang.contracts.schema.physical import PhysicalInstructionGroup
from tilesight_for_tilelang.contracts.schema.physical import PhysicalControlGroup
from tilesight_for_tilelang.contracts.schema.physical import PhysicalThreadGroup
from tilesight_for_tilelang.contracts.schema.physical import PhysicalUnknownGroup
from tilesight_for_tilelang.contracts.schema.physical import PhysicalLaneMappingEvidence
from tilesight_for_tilelang.contracts.schema.physical import PhysicalTransportEvidence
from tilesight_for_tilelang.contracts.schema.physical import PhysicalReductionEvidence
from tilesight_for_tilelang.contracts.schema.physical import PhysicalMemoryAllocationEvidence
from tilesight_for_tilelang.contracts.schema.physical import PhysicalRegisterPolicyEvidence
from tilesight_for_tilelang.contracts.schema.physical import PhysicalOccupancyEvidence
from tilesight_for_tilelang.contracts.schema.physical import SemanticPhysicalBinding
from tilesight_for_tilelang.contracts.schema.physical import PhysicalExecutionOverlay
from tilesight_for_tilelang.contracts.schema.physical import CompiledScheduleConstraints
from tilesight_for_tilelang.contracts.schema.physical import RealizedExecutionTrace
from tilesight_for_tilelang.contracts.schema.graph import ResolvedActor
from tilesight_for_tilelang.contracts.schema.graph import ResolvedPhase
from tilesight_for_tilelang.contracts.schema.graph import ResolvedDependency
from tilesight_for_tilelang.contracts.schema.graph import ResolvedState
from tilesight_for_tilelang.contracts.schema.graph import ResolvedCarry
from tilesight_for_tilelang.contracts.schema.graph import ResolvedPipelineBuffer
from tilesight_for_tilelang.contracts.schema.graph import ResolvedResourceOrder
from tilesight_for_tilelang.contracts.schema.graph import ResolvedCompiledConstraintWitness
from tilesight_for_tilelang.contracts.schema.graph import PeriodicRegionAnnotation
from tilesight_for_tilelang.contracts.schema.graph import ResolvedExecutionRegion
from tilesight_for_tilelang.contracts.schema.graph import ResolvedScheduleGraph
from tilesight_for_tilelang.contracts.schema.bundle import AnalysisPlanBundle
from tilesight_for_tilelang.contracts.schema.execution import DeviceExecutionContext, DeviceSharedAllocation
from tilesight_for_tilelang.contracts.schema.common import PostconditionReport
from tilesight_for_tilelang.contracts.schema.common import _error
from tilesight_for_tilelang.contracts.schema.common import _duplicate_ids
from tilesight_for_tilelang.contracts.schema.validation import _derived_payload_fact_ids
from tilesight_for_tilelang.contracts.schema.common import _invalid_identity_paths
from tilesight_for_tilelang.contracts.schema.validation import validate_kernel_plan_purity
from tilesight_for_tilelang.contracts.schema.validation import _validate_semantic_references
from tilesight_for_tilelang.contracts.schema.validation import validate_no_topology_duplication
from tilesight_for_tilelang.contracts.schema.validation import validate_domain_layout_physical_separation
from tilesight_for_tilelang.contracts.schema.validation import _physical_source_descriptor
from tilesight_for_tilelang.contracts.schema.validation import _checkpoint_owner_descriptors
from tilesight_for_tilelang.contracts.schema.validation import _canonical_composed_physical_source
from tilesight_for_tilelang.contracts.schema.validation import _physical_source_owner_ids
from tilesight_for_tilelang.contracts.schema.validation import _thread_group_members
from tilesight_for_tilelang.contracts.schema.validation import _leaf_thread_group_ids
from tilesight_for_tilelang.contracts.schema.validation import physical_group_coverage_signature
from tilesight_for_tilelang.contracts.schema.validation import _semantic_transport_direction
from tilesight_for_tilelang.contracts.schema.validation import _transport_contract_gaps
from tilesight_for_tilelang.contracts.schema.validation import _reduction_contract_gaps
from tilesight_for_tilelang.contracts.schema.validation import _occurrence_coverage_gaps
from tilesight_for_tilelang.contracts.schema.validation import physical_overlay_completeness_gaps

__all__ = ['DeviceExecutionContext', 'DeviceSharedAllocation', 'VNEXT_SCHEMA_VERSION', 'AcceptedGraphConstructionHints', 'AccessCanonicalizationEvidence', 'ActorIntentEvidence', 'AnalysisPlanBundle', 'BindingKind', 'BufferAccessFact', 'CallEffect', 'CandidateScheduleAction', 'CompiledScheduleConstraints', 'CompletionDerivationEvidence', 'CompletionSemantics', 'ContractionDomainEvidence', 'ControlFact', 'DependencyDerivationEvidence', 'DerivedEvidencePayload', 'DerivedEvidenceRecord', 'DerivedEvidenceStatus', 'ExplicitDependencyFact', 'ExpressionClass', 'FloatLiteralFact', 'GraphConstructionHint', 'GraphHintKind', 'GraphHintPolicy', 'KernelPlan', 'LayoutKind', 'LayoutMappingFact', 'LogicalDomainFact', 'LogicalMultiplicityEvidence', 'MmaLoweringPolicyEvidence', 'OccurrenceDisposition', 'PeriodicRegionAnnotation', 'PhaseGroupingEvidence', 'PhaseGroupingRationale', 'PhysicalCheckpoint', 'PhysicalCompiledKernelEvidence', 'PhysicalControlGroup', 'PhysicalControlKind', 'PhysicalExecutionOverlay', 'PhysicalInstructionGroup', 'PhysicalInstructionKind', 'PhysicalLaneMappingEvidence', 'PhysicalLaunchEvidence', 'PhysicalLimitingResource', 'PhysicalMemoryAllocationEvidence', 'PhysicalMemoryScope', 'PhysicalOccupancyEvidence', 'PhysicalOccurrenceCoverage', 'PhysicalReductionEvidence', 'PhysicalReductionTopology', 'PhysicalRegisterPolicy', 'PhysicalRegisterPolicyEvidence', 'PhysicalThreadGroup', 'PhysicalThreadKind', 'PhysicalTransportDirection', 'PhysicalTransportEvidence', 'PhysicalTransportKind', 'PhysicalUnknownGroup', 'PostconditionReport', 'PrimitiveArgument', 'PrimitiveCallOccurrence', 'PrimitiveCallPayload', 'RealizedExecutionTrace', 'ResolvedActor', 'ResolvedActorRole', 'ResolvedCarry', 'ResolvedCompiledConstraintWitness', 'ResolvedDependency', 'ResolvedExecutionRegion', 'ResolvedPhase', 'ResolvedPipelineBuffer', 'ResolvedRegionKind', 'ResolvedResourceKind', 'ResolvedResourceOrder', 'ResolvedResourceOrderPolicy', 'ResolvedScheduleGraph', 'ResolvedState', 'SemanticAnnotationFact', 'SemanticAxisFact', 'SemanticAxisKind', 'SemanticBufferFact', 'SemanticBufferScope', 'SemanticControlKind', 'SemanticDependencyKind', 'SemanticLaunchFact', 'SemanticLoopFact', 'SemanticOperationFact', 'SemanticOperationKind', 'SemanticPhysicalBinding', 'SemanticProgramTree', 'VariableDefinitionFact', 'SemanticRegionFact', 'SemanticRegionKind', 'SemanticStateCarryFact', 'StateDerivationEvidence', 'UnknownDerivedEvidence', 'ValueExpressionFact', 'physical_overlay_completeness_gaps', 'require_valid_vnext_bundle', 'validate_domain_layout_physical_separation', 'validate_graph_completeness', 'validate_kernel_plan_purity', 'validate_no_topology_duplication', 'validate_vnext_bundle']

_MODEL_SYMBOLS = {'_validate_resolution_references': 'tilesight_for_tilelang.model.validation.resolution', 'validate_graph_completeness': 'tilesight_for_tilelang.model.validation.bundle', 'validate_vnext_bundle': 'tilesight_for_tilelang.model.validation.bundle', 'require_valid_vnext_bundle': 'tilesight_for_tilelang.model.validation.bundle'}

def __getattr__(name: str):
    module_name = _MODEL_SYMBOLS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(_import_module(module_name), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | _MODEL_SYMBOLS.keys())
