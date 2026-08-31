"""Narrow extension protocols for the new lowering pipeline."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from .components import ComponentSelection
from .contracts import (
    ActorAssignment,
    CostBindingDescriptor,
    InterpretedWork,
    JsonFields,
    LogicalWorkSpec,
    PhaseTopologyCostContext,
    ResourceOrderBinding,
    WorkDomainOwnership,
)


@runtime_checkable
class TopologyView(Protocol):
    """Read-only public view; the concrete projection remains package-private."""

    @property
    def phase_ids(self) -> tuple[str, ...]: ...

    @property
    def region_ids(self) -> tuple[str, ...]: ...

    @property
    def status(self) -> str: ...


@runtime_checkable
class SemanticInterpreter(Protocol):
    def interpret(
        self,
        *,
        operation: Any,
        facts: Any,
        domain_ownership: WorkDomainOwnership,
        parameter_bindings: JsonFields,
    ) -> InterpretedWork: ...


@runtime_checkable
class StructuralDeriver(Protocol):
    def derive(
        self, *, semantic: Any, parameter_bindings: JsonFields
    ) -> TopologyView: ...


@runtime_checkable
class ModelingActorAssigner(Protocol):
    def assign(
        self,
        *,
        topology: TopologyView,
        interpreted: tuple[InterpretedWork, ...],
    ) -> tuple[ActorAssignment, ...]: ...


@runtime_checkable
class WorkComponentSelector(Protocol):
    def select(
        self,
        *,
        phase_id: str,
        work: LogicalWorkSpec,
        topology_context: PhaseTopologyCostContext,
    ) -> ComponentSelection: ...


@runtime_checkable
class ResourceOrderBinder(Protocol):
    def bind(
        self,
        *,
        topology: TopologyView,
        actors: tuple[ActorAssignment, ...],
        cost_bindings: tuple[CostBindingDescriptor, ...],
    ) -> tuple[ResourceOrderBinding, ...]: ...


__all__ = [
    "ModelingActorAssigner",
    "ResourceOrderBinder",
    "SemanticInterpreter",
    "StructuralDeriver",
    "TopologyView",
    "WorkComponentSelector",
]
