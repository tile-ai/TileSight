"""Stable read-only queries over the adapter-owned analysis facts."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any, Literal

from .models import (
    AnalysisPlanBundle,
    FactSource,
    PeriodicLoopPlan,
    PhaseOccurrencePlan,
    PhasePhysicalBinding,
    ScheduleActorPlan,
    ScheduleBufferPlan,
    SchedulePhasePlan,
    SourceReferencePlan,
)


class AnalysisFactView:
    """Versioned public query boundary for workload-model components.

    The view intentionally returns immutable plan value objects.  Components
    must not rely on parser-private maps, TVM object identity, or CUDA AST
    nodes.  Duplicate public IDs are rejected here instead of being resolved
    by discovery order.
    """

    def __init__(self, bundle: AnalysisPlanBundle) -> None:
        self._bundle = bundle
        self.schema_version = bundle.schema_version
        self.facts_digest = bundle.facts_digest

        loops = tuple(bundle.schedule.periodic_loops) if bundle.schedule is not None else ()
        phases = tuple(
            phase
            for loop in loops
            for phase in loop.phases
        ) + (tuple(bundle.schedule.standalone_phases) if bundle.schedule is not None else ())
        actors = tuple(actor for loop in loops for actor in loop.actors)
        buffers = tuple(buffer for loop in loops for buffer in loop.buffers)

        self._loops = self._unique_index(loops, "periodic loop")
        self._phases = self._unique_index(phases, "phase")
        self._actors = self._unique_index(actors, "actor")
        self._schedule_buffers = self._unique_index(buffers, "schedule buffer")
        self._operations = self._unique_index(bundle.semantic.operations, "semantic operation")
        self._semantic_buffers = self._unique_index(bundle.semantic.buffers, "semantic buffer")

        phase_to_loop: dict[str, PeriodicLoopPlan] = {}
        for loop in loops:
            for phase in loop.phases:
                phase_to_loop[phase.id] = loop
        self._phase_to_loop = phase_to_loop

        for binding in bundle.phase_bindings:
            if binding.phase_id not in self._phases:
                raise ValueError(
                    f"physical binding references unknown phase {binding.phase_id!r}"
                )

    @staticmethod
    def _unique_index(values: Iterable[Any], label: str) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for value in values:
            identifier = str(value.id)
            if identifier in result:
                raise ValueError(f"duplicate {label} id {identifier!r}")
            result[identifier] = value
        return result

    @property
    def bundle(self) -> AnalysisPlanBundle:
        """Return the immutable contract object, not any parser internals."""

        return self._bundle

    def phase(self, phase_id: str) -> SchedulePhasePlan:
        return self._phases[phase_id]

    def phases(
        self,
        *,
        region: str | None = None,
        actor: str | None = None,
        resource: str | None = None,
    ) -> tuple[SchedulePhasePlan, ...]:
        values = tuple(self._phases.values())
        if region is not None:
            loop = self._loops.get(region)
            if loop is None:
                return ()
            allowed = {item.id for item in loop.phases}
            values = tuple(item for item in values if item.id in allowed)
        if actor is not None:
            values = tuple(item for item in values if item.actor_id == actor)
        if resource is not None:
            values = tuple(item for item in values if item.work.engine == resource)
        return values

    def operations(
        self,
        *,
        phase: str | None = None,
        opcode: str | None = None,
    ) -> tuple[Any, ...]:
        values = tuple(self._operations.values())
        if phase is not None:
            semantic_ids = set(self.phase(phase).semantic_op_ids)
            values = tuple(item for item in values if item.id in semantic_ids)
        if opcode is not None:
            values = tuple(
                item
                for item in values
                if getattr(item, "kind", None) == opcode
                or opcode in getattr(item, "expression_ops", ())
                or getattr(item, "original_op_name", None) == opcode
            )
        return values

    def dependencies(
        self,
        *,
        src: str | None = None,
        dst: str | None = None,
        kind: str | None = None,
        layer: Literal["semantic", "schedule", "all"] = "all",
    ) -> tuple[Any, ...]:
        result: list[Any] = []
        if layer in ("semantic", "all"):
            for edge in self._bundle.semantic.dependencies:
                if src is not None and edge.source_op_id != src:
                    continue
                if dst is not None and edge.destination_op_id != dst:
                    continue
                if kind is not None and edge.reason != kind:
                    continue
                result.append(edge)
        if layer in ("schedule", "all"):
            for loop in self._loops.values():
                for edge in loop.dependencies:
                    if src is not None and edge.source.phase_id != src:
                        continue
                    if dst is not None and edge.target.phase_id != dst:
                        continue
                    if kind is not None and edge.reason != kind:
                        continue
                    result.append(edge)
        return tuple(result)

    def buffers(
        self,
        *,
        phase: str | None = None,
        layer: Literal["semantic", "schedule", "all"] = "all",
    ) -> tuple[Any, ...]:
        semantic_values = tuple(self._semantic_buffers.values())
        schedule_values = tuple(self._schedule_buffers.values())
        if phase is not None:
            value = self.phase(phase)
            schedule_ids = set(value.read_buffer_ids + value.write_buffer_ids)
            schedule_values = tuple(item for item in schedule_values if item.id in schedule_ids)
            semantic_ids = {
                item.semantic_buffer_id
                for item in schedule_values
                if item.semantic_buffer_id is not None
            }
            semantic_values = tuple(item for item in semantic_values if item.id in semantic_ids)
        if layer == "semantic":
            return semantic_values
        if layer == "schedule":
            return schedule_values
        return semantic_values + schedule_values

    def actors(
        self,
        *,
        role: str | None = None,
        scope: str | None = None,
    ) -> tuple[ScheduleActorPlan, ...]:
        values = tuple(self._actors.values())
        if role is not None:
            values = tuple(item for item in values if item.role == role)
        if scope is not None:
            values = tuple(item for item in values if item.execution_scope == scope)
        return values

    def actor_for_phase(self, phase_id: str) -> ScheduleActorPlan | None:
        actor_id = self.phase(phase_id).actor_id
        return self._actors.get(actor_id)

    def physical_bindings(
        self, *, phase: str | None = None
    ) -> tuple[PhasePhysicalBinding, ...]:
        values = self._bundle.phase_bindings
        return values if phase is None else tuple(item for item in values if item.phase_id == phase)

    def periodic_region(self, phase_id: str) -> PeriodicLoopPlan | None:
        self.phase(phase_id)
        return self._phase_to_loop.get(phase_id)

    def resource_sequence(
        self,
        *,
        actor: str,
        region: str,
        resource: str | None = None,
    ) -> tuple[PhaseOccurrencePlan, ...]:
        loop = self._loops.get(region)
        if loop is None:
            return ()
        actor_plan = next((item for item in loop.actors if item.id == actor), None)
        if actor_plan is None:
            return ()
        if resource is None:
            return actor_plan.sequence
        return tuple(
            occurrence
            for occurrence in actor_plan.sequence
            if self.phase(occurrence.phase_id).work.engine == resource
        )

    @staticmethod
    def provenance(fact_ref: SourceReferencePlan | FactSource) -> SourceReferencePlan | str | None:
        if isinstance(fact_ref, SourceReferencePlan):
            return fact_ref
        return fact_ref.source_ref


__all__ = ["AnalysisFactView"]
