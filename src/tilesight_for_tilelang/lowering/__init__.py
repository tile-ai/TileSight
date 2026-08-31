"""Public contracts for the semantic-to-TileSight lowering boundary."""

# ruff: noqa: PLE0604

from .actors import DefaultModelingActorAssigner, validate_actor_assignments
from .assembler import build_stage4_reports
from .codec import decode_lowering_contract, encode_lowering_contract
from .components import (
    ComponentSelection,
    WorkComponentDescriptor,
    WorkComponentRegistry,
    builtin_work_component_registry,
)
from .contracts import *
from .contracts import __all__ as _contract_exports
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
    "resolve_pipeline_releases",
    "validate_pipeline_release_bindings",
    "validate_actor_assignments",
    "build_work_multiplicity",
    "build_stage4_reports",
    "validate_resource_orders",
]
