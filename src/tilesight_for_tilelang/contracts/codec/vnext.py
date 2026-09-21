"""Pure tagged JSON machinery for canonical vNext contract types.

Public encode/decode with complete postconditions lives in model.codec.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from math import isfinite
from typing import Any
from tilesight_for_tilelang.contracts.core import Diagnostic, FactSource, _FrozenJsonMap
from tilesight_for_tilelang.contracts.schema.graph import AcceptedGraphConstructionHints
from tilesight_for_tilelang.contracts.schema.graph import AccessCanonicalizationEvidence
from tilesight_for_tilelang.contracts.schema.graph import ActorIntentEvidence
from tilesight_for_tilelang.contracts.schema.bundle import AnalysisPlanBundle
from tilesight_for_tilelang.contracts.schema.execution import DeviceExecutionContext, DeviceSharedAllocation, KernelExecutionSelection
from tilesight_for_tilelang.contracts.schema.semantic import BufferAccessFact
from tilesight_for_tilelang.contracts.schema.graph import CandidateScheduleAction
from tilesight_for_tilelang.contracts.schema.physical import CompiledScheduleConstraints
from tilesight_for_tilelang.contracts.schema.graph import CompletionDerivationEvidence
from tilesight_for_tilelang.contracts.schema.graph import ContractionDomainEvidence
from tilesight_for_tilelang.contracts.schema.semantic import ControlFact
from tilesight_for_tilelang.contracts.schema.graph import DependencyDerivationEvidence
from tilesight_for_tilelang.contracts.schema.graph import DerivedEvidenceRecord
from tilesight_for_tilelang.contracts.schema.semantic import ExplicitDependencyFact
from tilesight_for_tilelang.contracts.schema.semantic import FloatLiteralFact
from tilesight_for_tilelang.contracts.schema.graph import GraphConstructionHint
from tilesight_for_tilelang.contracts.schema.semantic import KernelPlan
from tilesight_for_tilelang.contracts.schema.semantic import LayoutMappingFact
from tilesight_for_tilelang.contracts.schema.semantic import LogicalDomainFact
from tilesight_for_tilelang.contracts.schema.graph import LogicalMultiplicityEvidence
from tilesight_for_tilelang.contracts.schema.graph import MmaLoweringPolicyEvidence
from tilesight_for_tilelang.contracts.schema.semantic import OccurrenceDisposition
from tilesight_for_tilelang.contracts.schema.graph import PeriodicRegionAnnotation
from tilesight_for_tilelang.contracts.schema.graph import PhaseGroupingEvidence
from tilesight_for_tilelang.contracts.schema.physical import PhysicalCheckpoint
from tilesight_for_tilelang.contracts.schema.physical import PhysicalCompiledKernelEvidence
from tilesight_for_tilelang.contracts.schema.physical import PhysicalControlGroup
from tilesight_for_tilelang.contracts.schema.physical import PhysicalExecutionOverlay
from tilesight_for_tilelang.contracts.schema.physical import PhysicalInstructionGroup
from tilesight_for_tilelang.contracts.schema.physical import PhysicalLaneMappingEvidence
from tilesight_for_tilelang.contracts.schema.physical import PhysicalLaunchEvidence
from tilesight_for_tilelang.contracts.schema.physical import PhysicalMemoryAllocationEvidence
from tilesight_for_tilelang.contracts.schema.physical import PhysicalOccupancyEvidence
from tilesight_for_tilelang.contracts.schema.physical import PhysicalOccurrenceCoverage
from tilesight_for_tilelang.contracts.schema.physical import PhysicalReductionEvidence
from tilesight_for_tilelang.contracts.schema.physical import PhysicalRegisterPolicyEvidence
from tilesight_for_tilelang.contracts.schema.physical import PhysicalThreadGroup
from tilesight_for_tilelang.contracts.schema.physical import PhysicalTransportEvidence
from tilesight_for_tilelang.contracts.schema.physical import PhysicalUnknownGroup
from tilesight_for_tilelang.contracts.schema.common import PostconditionReport
from tilesight_for_tilelang.contracts.schema.semantic import PrimitiveArgument
from tilesight_for_tilelang.contracts.schema.semantic import PrimitiveCallOccurrence
from tilesight_for_tilelang.contracts.schema.semantic import PrimitiveCallPayload
from tilesight_for_tilelang.contracts.schema.physical import RealizedExecutionTrace
from tilesight_for_tilelang.contracts.schema.graph import ResolvedActor
from tilesight_for_tilelang.contracts.schema.graph import ResolvedCarry
from tilesight_for_tilelang.contracts.schema.graph import ResolvedCompiledConstraintWitness
from tilesight_for_tilelang.contracts.schema.graph import ResolvedDependency
from tilesight_for_tilelang.contracts.schema.graph import ResolvedExecutionRegion
from tilesight_for_tilelang.contracts.schema.graph import ResolvedPhase
from tilesight_for_tilelang.contracts.schema.graph import ResolvedPipelineBuffer
from tilesight_for_tilelang.contracts.schema.graph import ResolvedResourceOrder
from tilesight_for_tilelang.contracts.schema.graph import ResolvedScheduleGraph
from tilesight_for_tilelang.contracts.schema.graph import ResolvedState
from tilesight_for_tilelang.contracts.schema.semantic import SemanticAnnotationFact
from tilesight_for_tilelang.contracts.schema.semantic import SemanticAxisFact
from tilesight_for_tilelang.contracts.schema.semantic import SemanticBufferFact
from tilesight_for_tilelang.contracts.schema.semantic import SemanticLaunchFact
from tilesight_for_tilelang.contracts.schema.semantic import SemanticLoopFact
from tilesight_for_tilelang.contracts.schema.semantic import SemanticOperationFact
from tilesight_for_tilelang.contracts.schema.physical import SemanticPhysicalBinding
from tilesight_for_tilelang.contracts.schema.semantic import SemanticProgramTree
from tilesight_for_tilelang.contracts.schema.semantic import VariableDefinitionFact
from tilesight_for_tilelang.contracts.schema.semantic import SemanticRegionFact
from tilesight_for_tilelang.contracts.schema.semantic import SemanticStateCarryFact
from tilesight_for_tilelang.contracts.schema.graph import StateDerivationEvidence
from tilesight_for_tilelang.contracts.schema.graph import UnknownDerivedEvidence
from tilesight_for_tilelang.contracts.schema.semantic import ValueExpressionFact

TYPE_TAG = "$type"
MAP_TAG = "$map"


def _type_registry() -> dict[str, type[Any]]:
    return {
        "KernelExecutionSelection": KernelExecutionSelection,
        "DeviceExecutionContext": DeviceExecutionContext,
        "DeviceSharedAllocation": DeviceSharedAllocation,
        "Diagnostic": Diagnostic,
        "FactSource": FactSource,
        "AcceptedGraphConstructionHints": AcceptedGraphConstructionHints,
        "AccessCanonicalizationEvidence": AccessCanonicalizationEvidence,
        "ActorIntentEvidence": ActorIntentEvidence,
        "AnalysisPlanBundle": AnalysisPlanBundle,
        "BufferAccessFact": BufferAccessFact,
        "CandidateScheduleAction": CandidateScheduleAction,
        "CompiledScheduleConstraints": CompiledScheduleConstraints,
        "CompletionDerivationEvidence": CompletionDerivationEvidence,
        "ContractionDomainEvidence": ContractionDomainEvidence,
        "ControlFact": ControlFact,
        "DependencyDerivationEvidence": DependencyDerivationEvidence,
        "DerivedEvidenceRecord": DerivedEvidenceRecord,
        "ExplicitDependencyFact": ExplicitDependencyFact,
        "FloatLiteralFact": FloatLiteralFact,
        "GraphConstructionHint": GraphConstructionHint,
        "KernelPlan": KernelPlan,
        "LayoutMappingFact": LayoutMappingFact,
        "LogicalDomainFact": LogicalDomainFact,
        "LogicalMultiplicityEvidence": LogicalMultiplicityEvidence,
        "MmaLoweringPolicyEvidence": MmaLoweringPolicyEvidence,
        "OccurrenceDisposition": OccurrenceDisposition,
        "PeriodicRegionAnnotation": PeriodicRegionAnnotation,
        "PhaseGroupingEvidence": PhaseGroupingEvidence,
        "PhysicalCheckpoint": PhysicalCheckpoint,
        "PhysicalCompiledKernelEvidence": PhysicalCompiledKernelEvidence,
        "PhysicalControlGroup": PhysicalControlGroup,
        "PhysicalExecutionOverlay": PhysicalExecutionOverlay,
        "PhysicalInstructionGroup": PhysicalInstructionGroup,
        "PhysicalLaneMappingEvidence": PhysicalLaneMappingEvidence,
        "PhysicalLaunchEvidence": PhysicalLaunchEvidence,
        "PhysicalMemoryAllocationEvidence": PhysicalMemoryAllocationEvidence,
        "PhysicalOccupancyEvidence": PhysicalOccupancyEvidence,
        "PhysicalOccurrenceCoverage": PhysicalOccurrenceCoverage,
        "PhysicalReductionEvidence": PhysicalReductionEvidence,
        "PhysicalRegisterPolicyEvidence": PhysicalRegisterPolicyEvidence,
        "PhysicalThreadGroup": PhysicalThreadGroup,
        "PhysicalTransportEvidence": PhysicalTransportEvidence,
        "PhysicalUnknownGroup": PhysicalUnknownGroup,
        "PostconditionReport": PostconditionReport,
        "PrimitiveArgument": PrimitiveArgument,
        "PrimitiveCallOccurrence": PrimitiveCallOccurrence,
        "PrimitiveCallPayload": PrimitiveCallPayload,
        "RealizedExecutionTrace": RealizedExecutionTrace,
        "ResolvedActor": ResolvedActor,
        "ResolvedCarry": ResolvedCarry,
        "ResolvedCompiledConstraintWitness": ResolvedCompiledConstraintWitness,
        "ResolvedDependency": ResolvedDependency,
        "ResolvedExecutionRegion": ResolvedExecutionRegion,
        "ResolvedPhase": ResolvedPhase,
        "ResolvedPipelineBuffer": ResolvedPipelineBuffer,
        "ResolvedResourceOrder": ResolvedResourceOrder,
        "ResolvedScheduleGraph": ResolvedScheduleGraph,
        "ResolvedState": ResolvedState,
        "SemanticAnnotationFact": SemanticAnnotationFact,
        "SemanticAxisFact": SemanticAxisFact,
        "SemanticBufferFact": SemanticBufferFact,
        "SemanticLaunchFact": SemanticLaunchFact,
        "SemanticLoopFact": SemanticLoopFact,
        "SemanticOperationFact": SemanticOperationFact,
        "SemanticPhysicalBinding": SemanticPhysicalBinding,
        "SemanticProgramTree": SemanticProgramTree,
        "VariableDefinitionFact": VariableDefinitionFact,
        "SemanticRegionFact": SemanticRegionFact,
        "SemanticStateCarryFact": SemanticStateCarryFact,
        "StateDerivationEvidence": StateDerivationEvidence,
        "UnknownDerivedEvidence": UnknownDerivedEvidence,
        "ValueExpressionFact": ValueExpressionFact,
    }


def _encode(value: Any) -> Any:
    if type(value) is float and not isfinite(value):
        raise ValueError("vNext JSON floats must be finite")
    if is_dataclass(value):
        return {
            TYPE_TAG: type(value).__name__,
            **{item.name: _encode(getattr(value, item.name)) for item in fields(value)},
        }
    if type(value) in {dict, _FrozenJsonMap}:
        if any(type(key) is not str for key in value):
            raise TypeError("vNext JSON mapping keys must be exact strings")
        return {
            MAP_TAG: [
                [key, _encode(item)]
                for key, item in sorted(value.items(), key=lambda item: item[0])
            ]
        }
    if type(value) in {tuple, list}:
        return [_encode(item) for item in value]
    if type(value) in {set, frozenset}:
        return [_encode(item) for item in sorted(value, key=repr)]
    if value is None or type(value) in {str, int, float, bool}:
        return value
    raise TypeError(f"vNext codec does not support {type(value).__name__}")


def _decode(value: Any, registry: Mapping[str, type[Any]]) -> Any:
    if type(value) is list:
        return tuple(_decode(item, registry) for item in value)
    if type(value) is float and not isfinite(value):
        raise ValueError("vNext JSON floats must be finite")
    if type(value) is not dict:
        if value is None or type(value) in {str, int, float, bool}:
            return value
        raise TypeError(f"invalid vNext JSON leaf: {type(value).__name__}")
    if any(type(key) is not str for key in value):
        raise TypeError("vNext JSON object keys must be exact strings")
    type_name = value.get(TYPE_TAG)
    if type_name is None and set(value) == {MAP_TAG}:
        entries = value[MAP_TAG]
        if type(entries) is not list:
            raise TypeError("vNext encoded map entries must be an array")
        result: dict[str, Any] = {}
        for entry in entries:
            if (
                type(entry) is not list
                or len(entry) != 2
                or type(entry[0]) is not str
            ):
                raise TypeError("vNext encoded map entry must be [string, value]")
            if entry[0] in result:
                raise ValueError(f"duplicate vNext encoded map key: {entry[0]!r}")
            result[entry[0]] = _decode(entry[1], registry)
        return result
    if type_name is None:
        raise ValueError("untagged object is not valid vNext codec data")
    if type(type_name) is not str or type_name not in registry:
        raise ValueError(f"unknown vNext codec type: {type_name!r}")
    contract = registry[type_name]
    contract_fields = fields(contract)
    expected = {TYPE_TAG, *(item.name for item in contract_fields)}
    actual = set(value)
    if type_name == "AnalysisPlanBundle" and "device_execution" not in actual:
        # Historical source-only bundles have no compiler context to authorize.
        value = {**value, "device_execution": None}
        actual = set(value)
    if type_name == "AnalysisPlanBundle" and "execution_selection" not in actual:
        # Historical reports remain readable; decoding confers no live proof.
        value = {**value, "execution_selection": None}
        actual = set(value)
    if actual != expected:
        raise ValueError(
            f"{type_name} fields mismatch: missing={sorted(expected - actual)}, "
            f"extra={sorted(actual - expected)}"
        )
    arguments = {
        item.name: _decode(value[item.name], registry)
        for item in contract_fields
        if item.init
    }
    instance = contract(**arguments)
    for item in contract_fields:
        if item.init:
            continue
        encoded_value = _decode(value[item.name], registry)
        if getattr(instance, item.name) != encoded_value:
            raise ValueError(
                f"{type_name}.{item.name} does not match recomputed contract value"
            )
    return instance
