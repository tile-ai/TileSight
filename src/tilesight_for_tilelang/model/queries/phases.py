"""Non-owning, auditable fact queries for one resolved vNext phase.

The serialized bundle remains the only fact owner.  This module builds a
reconstructible index of references into that bundle; it never parses TIR or
generated CUDA and never manufactures semantic or physical evidence.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from tilesight_for_tilelang.contracts.relations import direct_phase_semantic_ids as _direct_phase_semantic_ids
from tilesight_for_tilelang.vnext_schema import (
    AnalysisPlanBundle,
    BufferAccessFact,
    CandidateScheduleAction,
    ControlFact,
    DependencyDerivationEvidence,
    DerivedEvidenceRecord,
    ExplicitDependencyFact,
    LayoutMappingFact,
    LogicalDomainFact,
    PeriodicRegionAnnotation,
    PhysicalCompiledKernelEvidence,
    PhysicalControlGroup,
    PhysicalInstructionGroup,
    PhysicalLaneMappingEvidence,
    PhysicalLaunchEvidence,
    PhysicalMemoryAllocationEvidence,
    PhysicalOccupancyEvidence,
    PhysicalReductionEvidence,
    PhysicalRegisterPolicyEvidence,
    PhysicalThreadGroup,
    PhysicalTransportEvidence,
    PhysicalUnknownGroup,
    ResolvedActor,
    ResolvedCarry,
    ResolvedCompiledConstraintWitness,
    ResolvedDependency,
    ResolvedExecutionRegion,
    ResolvedPhase,
    ResolvedPipelineBuffer,
    ResolvedResourceOrder,
    ResolvedState,
    SemanticAnnotationFact,
    SemanticAxisFact,
    SemanticBufferFact,
    SemanticLoopFact,
    SemanticOperationFact,
    SemanticPhysicalBinding,
    SemanticRegionFact,
    SemanticStateCarryFact,
    ValueExpressionFact,
    require_valid_vnext_bundle,
)


def _unique(values: tuple[str, ...] | list[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(values))


def direct_phase_semantic_ids(
    bundle: AnalysisPlanBundle, phase: ResolvedPhase
) -> frozenset[str]:
    """Return only semantic origins directly owned by the phase/action.

    Context such as enclosing loops, referenced buffers, and expression roots
    is deliberately excluded.  Callers that need the complete read-only view
    should use :class:`PhaseFactView`.
    """

    return _direct_phase_semantic_ids(bundle, phase)


def _region_context_ids(
    bundle: AnalysisPlanBundle, phase: ResolvedPhase
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    regions = {item.id: item for item in bundle.semantic.regions}
    direct = list(phase.semantic_region_ids)
    actions = {item.id: item for item in bundle.candidate_actions}
    for action_id in phase.candidate_action_ids:
        action = actions.get(action_id)
        if action is not None:
            direct.extend(action.semantic_region_ids)
    direct_ids = _unique(direct)
    enclosing: list[str] = []
    for region_id in direct_ids:
        current: str | None = region_id
        seen: set[str] = set()
        while current is not None and current not in seen:
            seen.add(current)
            enclosing.append(current)
            region = regions.get(current)
            current = None if region is None else region.parent_id
    return direct_ids, _unique(enclosing)


@dataclass(frozen=True)
class PhaseUnresolvedFacts:
    """Unresolved inputs that can be attributed to one phase."""

    semantic_fact_ids: tuple[str, ...] = ()
    binding_candidate_ids: tuple[str, ...] = ()
    grouping_evidence_ids: tuple[str, ...] = ()
    carry_fact_ids: tuple[str, ...] = ()
    compiled_constraint_ids: tuple[str, ...] = ()
    dependency_evidence_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class PhaseFactIndex:
    """Reconstructible bidirectional index over one resolved bundle."""

    bundle: AnalysisPlanBundle = field(repr=False, compare=False)
    phase_ids: tuple[str, ...]
    action_owner_pairs: tuple[tuple[str, tuple[str, ...]], ...]
    physical_group_owner_pairs: tuple[tuple[str, tuple[str, ...]], ...]
    direct_semantic_owner_pairs: tuple[tuple[str, tuple[str, ...]], ...]
    semantic_relevance_pairs: tuple[tuple[str, tuple[str, ...]], ...]
    execution_region_owner_pairs: tuple[tuple[str, tuple[str, ...]], ...]
    direct_semantic_phase_pairs: tuple[tuple[str, tuple[str, ...]], ...]
    semantic_relevance_phase_pairs: tuple[tuple[str, tuple[str, ...]], ...]

    @classmethod
    def build(cls, bundle: AnalysisPlanBundle) -> PhaseFactIndex:
        if type(bundle) is not AnalysisPlanBundle:
            raise TypeError("PhaseFactIndex requires an exact AnalysisPlanBundle")
        require_valid_vnext_bundle(bundle)
        graph = bundle.resolved_schedule
        if graph is None:
            raise ValueError("PhaseFactIndex requires a resolved schedule")

        def invert(
            pairs: list[tuple[str, str]],
        ) -> tuple[tuple[str, tuple[str, ...]], ...]:
            owners: dict[str, list[str]] = {}
            for fact_id, phase_id in pairs:
                owners.setdefault(fact_id, []).append(phase_id)
            return tuple(
                (fact_id, _unique(phase_ids))
                for fact_id, phase_ids in sorted(owners.items())
            )

        def group_by_phase(
            pairs: list[tuple[str, str]],
        ) -> tuple[tuple[str, tuple[str, ...]], ...]:
            facts: dict[str, list[str]] = {}
            for fact_id, phase_id in pairs:
                facts.setdefault(phase_id, []).append(fact_id)
            return tuple(
                (phase.id, _unique(facts.get(phase.id, [])))
                for phase in graph.phases
            )

        action_pairs = [
            (action_id, phase.id)
            for phase in graph.phases
            for action_id in phase.candidate_action_ids
        ]
        physical_pairs = [
            (group_id, phase.id)
            for phase in graph.phases
            for group_id in phase.physical_group_ids
        ]
        direct_pairs = [
            (fact_id, phase.id)
            for phase in graph.phases
            for fact_id in direct_phase_semantic_ids(bundle, phase)
        ]
        relevance_pairs = [
            (fact_id, phase.id)
            for phase in graph.phases
            for fact_id in phase_semantic_fact_ids(bundle, phase)
        ]
        region_pairs = [
            (region.id, phase_id)
            for region in graph.execution_regions
            for phase_id in region.phase_ids
        ]
        phase_region_counts: dict[str, int] = {}
        for _, phase_id in region_pairs:
            phase_region_counts[phase_id] = phase_region_counts.get(phase_id, 0) + 1
        invalid_region_owners = {
            phase.id: phase_region_counts.get(phase.id, 0)
            for phase in graph.phases
            if phase_region_counts.get(phase.id, 0) != 1
        }
        if invalid_region_owners:
            raise ValueError(
                "each resolved phase requires exactly one execution-region owner: "
                f"{invalid_region_owners!r}"
            )
        index = cls(
            bundle,
            tuple(phase.id for phase in graph.phases),
            invert(action_pairs),
            invert(physical_pairs),
            invert(direct_pairs),
            invert(relevance_pairs),
            invert(region_pairs),
            group_by_phase(direct_pairs),
            group_by_phase(relevance_pairs),
        )
        reverse_relevance = {
            (fact_id, phase_id)
            for fact_id, phase_ids in index.semantic_relevance_pairs
            for phase_id in phase_ids
        }
        if any(
            (fact_id, phase_id) not in reverse_relevance
            for phase_id, fact_ids in index.semantic_relevance_phase_pairs
            for fact_id in fact_ids
        ):
            raise ValueError("phase index and fact view relevance disagree")
        return index

    @staticmethod
    def _owners(
        pairs: tuple[tuple[str, tuple[str, ...]], ...], fact_id: str
    ) -> tuple[str, ...]:
        return next((owners for key, owners in pairs if key == fact_id), ())

    def phase(self, phase_id: str) -> ResolvedPhase:
        graph = self.bundle.resolved_schedule
        assert graph is not None
        phase = next((item for item in graph.phases if item.id == phase_id), None)
        if phase is None:
            raise KeyError(f"unknown resolved phase: {phase_id!r}")
        return phase

    def view(self, phase_id: str) -> PhaseFactView:
        self.phase(phase_id)
        return PhaseFactView(self, phase_id)

    def views(self) -> tuple[PhaseFactView, ...]:
        return tuple(self.view(phase_id) for phase_id in self.phase_ids)

    def phase_ids_for_action(self, action_id: str) -> tuple[str, ...]:
        return self._owners(self.action_owner_pairs, action_id)

    def phase_ids_for_physical_group(self, group_id: str) -> tuple[str, ...]:
        return self._owners(self.physical_group_owner_pairs, group_id)

    def direct_phase_ids_for_semantic_fact(self, fact_id: str) -> tuple[str, ...]:
        return self._owners(self.direct_semantic_owner_pairs, fact_id)

    def relevant_phase_ids_for_semantic_fact(self, fact_id: str) -> tuple[str, ...]:
        return self._owners(self.semantic_relevance_pairs, fact_id)

    def phase_ids_for_execution_region(self, region_id: str) -> tuple[str, ...]:
        return self._owners(self.execution_region_owner_pairs, region_id)

    @property
    def unresolved_semantic_fact_ids(self) -> tuple[str, ...]:
        return self.bundle.unresolved_semantic_fact_ids

    @property
    def unresolved_binding_candidate_ids(self) -> tuple[str, ...]:
        graph = self.bundle.resolved_schedule
        assert graph is not None
        return graph.unresolved_binding_candidate_ids

    @property
    def unresolved_grouping_evidence_ids(self) -> tuple[str, ...]:
        graph = self.bundle.resolved_schedule
        assert graph is not None
        return graph.unresolved_grouping_evidence_ids

    @property
    def unresolved_thread_group_ids(self) -> tuple[str, ...]:
        graph = self.bundle.resolved_schedule
        assert graph is not None
        return graph.unresolved_thread_group_ids

    @property
    def unresolved_carry_fact_ids(self) -> tuple[str, ...]:
        graph = self.bundle.resolved_schedule
        assert graph is not None
        return graph.unresolved_carry_fact_ids

    @property
    def unresolved_dependency_evidence_ids(self) -> tuple[str, ...]:
        graph = self.bundle.resolved_schedule
        assert graph is not None
        return graph.unresolved_dependency_evidence_ids

    @property
    def consumed_internal_dependency_evidence_ids(self) -> tuple[str, ...]:
        graph = self.bundle.resolved_schedule
        assert graph is not None
        return graph.consumed_internal_dependency_evidence_ids

    @property
    def unresolved_graph_hint_ids(self) -> tuple[str, ...]:
        graph = self.bundle.resolved_schedule
        assert graph is not None
        return graph.unresolved_graph_hint_ids

    @property
    def unresolved_periodic_loop_ids(self) -> tuple[str, ...]:
        graph = self.bundle.resolved_schedule
        assert graph is not None
        return graph.unresolved_periodic_loop_ids

    @property
    def unresolved_state_evidence_ids(self) -> tuple[str, ...]:
        graph = self.bundle.resolved_schedule
        assert graph is not None
        return graph.unresolved_state_evidence_ids

    @property
    def unresolved_compiled_constraint_ids(self) -> tuple[str, ...]:
        graph = self.bundle.resolved_schedule
        assert graph is not None
        return graph.unresolved_compiled_constraint_ids


@dataclass(frozen=True)
class PhaseFactView:
    """Read-only references and execution context for one resolved phase."""

    index: PhaseFactIndex = field(repr=False, compare=False)
    phase_id: str

    def __post_init__(self) -> None:
        self.index.phase(self.phase_id)

    @property
    def bundle(self) -> AnalysisPlanBundle:
        return self.index.bundle

    @property
    def phase(self) -> ResolvedPhase:
        return self.index.phase(self.phase_id)

    @property
    def actor(self) -> ResolvedActor:
        graph = self.bundle.resolved_schedule
        assert graph is not None
        return next(item for item in graph.actors if item.id == self.phase.actor_id)

    @property
    def candidate_actions(self) -> tuple[CandidateScheduleAction, ...]:
        ids = set(self.phase.candidate_action_ids)
        return tuple(item for item in self.bundle.candidate_actions if item.id in ids)

    @property
    def direct_semantic_fact_ids(self) -> frozenset[str]:
        return frozenset(
            next(
                facts
                for phase_id, facts in self.index.direct_semantic_phase_pairs
                if phase_id == self.phase_id
            )
        )

    @property
    def semantic_fact_ids(self) -> frozenset[str]:
        return frozenset(
            next(
                facts
                for phase_id, facts in self.index.semantic_relevance_phase_pairs
                if phase_id == self.phase_id
            )
        )

    @property
    def direct_semantic_regions(self) -> tuple[SemanticRegionFact, ...]:
        direct, _ = _region_context_ids(self.bundle, self.phase)
        ids = set(direct)
        return tuple(item for item in self.bundle.semantic.regions if item.id in ids)

    @property
    def enclosing_semantic_regions(self) -> tuple[SemanticRegionFact, ...]:
        _, enclosing = _region_context_ids(self.bundle, self.phase)
        ids = set(enclosing)
        return tuple(item for item in self.bundle.semantic.regions if item.id in ids)

    @property
    def semantic_operations(self) -> tuple[SemanticOperationFact, ...]:
        ids = self.semantic_fact_ids
        return tuple(item for item in self.bundle.semantic.operations if item.id in ids)

    @property
    def semantic_accesses(self) -> tuple[BufferAccessFact, ...]:
        ids = self.semantic_fact_ids
        return tuple(item for item in self.bundle.semantic.accesses if item.id in ids)

    @property
    def semantic_controls(self) -> tuple[ControlFact, ...]:
        ids = self.semantic_fact_ids
        return tuple(item for item in self.bundle.semantic.controls if item.id in ids)

    @property
    def semantic_buffers(self) -> tuple[SemanticBufferFact, ...]:
        ids = self.semantic_fact_ids
        return tuple(item for item in self.bundle.semantic.buffers if item.id in ids)

    @property
    def semantic_domains(self) -> tuple[LogicalDomainFact, ...]:
        ids = self.semantic_fact_ids
        return tuple(item for item in self.bundle.semantic.domains if item.id in ids)

    @property
    def semantic_loops(self) -> tuple[SemanticLoopFact, ...]:
        ids = self.semantic_fact_ids
        return tuple(item for item in self.bundle.semantic.loops if item.id in ids)

    @property
    def semantic_axes(self) -> tuple[SemanticAxisFact, ...]:
        ids = self.semantic_fact_ids
        return tuple(item for item in self.bundle.semantic.axes if item.id in ids)

    @property
    def semantic_layouts(self) -> tuple[LayoutMappingFact, ...]:
        ids = self.semantic_fact_ids
        return tuple(item for item in self.bundle.semantic.layouts if item.id in ids)

    @property
    def semantic_state_carries(self) -> tuple[SemanticStateCarryFact, ...]:
        ids = self.semantic_fact_ids
        return tuple(item for item in self.bundle.semantic.carries if item.id in ids)

    @property
    def semantic_dependencies(self) -> tuple[ExplicitDependencyFact, ...]:
        ids = self.semantic_fact_ids
        return tuple(
            item
            for item in self.bundle.semantic.explicit_dependencies
            if item.id in ids
        )

    @property
    def semantic_annotations(self) -> tuple[SemanticAnnotationFact, ...]:
        ids = self.semantic_fact_ids
        return tuple(
            item for item in self.bundle.semantic.annotations if item.id in ids
        )

    @property
    def semantic_expressions(self) -> tuple[ValueExpressionFact, ...]:
        ids = self.semantic_fact_ids
        return tuple(
            item for item in self.bundle.semantic.expressions if item.id in ids
        )

    @property
    def derived_evidence(self) -> tuple[DerivedEvidenceRecord, ...]:
        semantic_ids = self.semantic_fact_ids
        action_evidence = {
            evidence_id
            for action in self.candidate_actions
            for evidence_id in action.evidence_ids
        }
        return tuple(
            item
            for item in self.bundle.derived_evidence
            if item.id in action_evidence
            or semantic_ids.intersection(item.input_fact_ids)
        )

    @property
    def resolved_bindings(self) -> tuple[SemanticPhysicalBinding, ...]:
        graph = self.bundle.resolved_schedule
        assert graph is not None
        ids = set(self.phase.binding_ids)
        return tuple(item for item in graph.bindings if item.id in ids)

    @property
    def execution_region(self) -> ResolvedExecutionRegion:
        graph = self.bundle.resolved_schedule
        assert graph is not None
        return next(
            item for item in graph.execution_regions if self.phase_id in item.phase_ids
        )

    @property
    def enclosing_execution_regions(self) -> tuple[ResolvedExecutionRegion, ...]:
        graph = self.bundle.resolved_schedule
        assert graph is not None
        regions = {item.id: item for item in graph.execution_regions}
        result: list[ResolvedExecutionRegion] = []
        current: str | None = self.execution_region.id
        while current is not None:
            region = regions[current]
            result.append(region)
            current = region.parent_id
        return tuple(result)

    @property
    def periodic_annotations(self) -> tuple[PeriodicRegionAnnotation, ...]:
        graph = self.bundle.resolved_schedule
        assert graph is not None
        ids = {
            item.periodic_annotation_id
            for item in self.enclosing_execution_regions
            if item.periodic_annotation_id is not None
        }
        return tuple(item for item in graph.periodic_annotations if item.id in ids)

    @property
    def physical_instruction_groups(self) -> tuple[PhysicalInstructionGroup, ...]:
        overlay = self.bundle.physical_overlay
        if overlay is None:
            return ()
        ids = set(self.phase.physical_group_ids)
        return tuple(item for item in overlay.instruction_groups if item.id in ids)

    @property
    def physical_control_groups(self) -> tuple[PhysicalControlGroup, ...]:
        overlay = self.bundle.physical_overlay
        if overlay is None:
            return ()
        ids = set(self.phase.physical_group_ids)
        return tuple(item for item in overlay.control_groups if item.id in ids)

    @property
    def physical_unknown_groups(self) -> tuple[PhysicalUnknownGroup, ...]:
        overlay = self.bundle.physical_overlay
        if overlay is None:
            return ()
        ids = set(self.phase.physical_group_ids)
        return tuple(item for item in overlay.unknown_groups if item.id in ids)

    @property
    def physical_thread_groups(self) -> tuple[PhysicalThreadGroup, ...]:
        overlay = self.bundle.physical_overlay
        if overlay is None:
            return ()
        binding_ids = set(self.actor.binding_ids)
        group_ids = {
            group_id
            for binding in self.bundle.resolved_schedule.bindings
            if binding.id in binding_ids
            for group_id in binding.physical_group_ids
        }
        return tuple(item for item in overlay.thread_groups if item.id in group_ids)

    @property
    def physical_transports(self) -> tuple[PhysicalTransportEvidence, ...]:
        overlay = self.bundle.physical_overlay
        if overlay is None:
            return ()
        physical_ids = set(self.phase.physical_group_ids)
        semantic_ids = self.semantic_fact_ids
        return tuple(
            item
            for item in overlay.transports
            if physical_ids.intersection(item.physical_group_ids)
            or semantic_ids.intersection(item.semantic_fact_ids)
        )

    @property
    def physical_reductions(self) -> tuple[PhysicalReductionEvidence, ...]:
        overlay = self.bundle.physical_overlay
        if overlay is None:
            return ()
        physical_ids = set(self.phase.physical_group_ids)
        operation_ids = {item.id for item in self.semantic_operations}
        return tuple(
            item
            for item in overlay.reductions
            if item.operation_id in operation_ids
            or physical_ids.intersection(item.physical_group_ids)
        )

    @property
    def physical_memory_allocations(
        self,
    ) -> tuple[PhysicalMemoryAllocationEvidence, ...]:
        overlay = self.bundle.physical_overlay
        if overlay is None:
            return ()
        buffer_ids = {item.id for item in self.semantic_buffers}
        return tuple(
            item
            for item in overlay.memory_allocations
            if item.buffer_id is None or item.buffer_id in buffer_ids
        )

    @property
    def physical_register_policies(self) -> tuple[PhysicalRegisterPolicyEvidence, ...]:
        overlay = self.bundle.physical_overlay
        if overlay is None:
            return ()
        thread_ids = {item.id for item in self.physical_thread_groups}
        return tuple(
            item
            for item in overlay.register_policies
            if item.thread_group_id in thread_ids
        )

    @property
    def physical_lane_mappings(self) -> tuple[PhysicalLaneMappingEvidence, ...]:
        overlay = self.bundle.physical_overlay
        if overlay is None:
            return ()
        thread_ids = {item.id for item in self.physical_thread_groups}
        layout_ids = {item.id for item in self.semantic_layouts}
        return tuple(
            item
            for item in overlay.lane_mappings
            if item.thread_group_id in thread_ids
            or item.layout_mapping_id in layout_ids
        )

    @property
    def compiled_kernels(self) -> tuple[PhysicalCompiledKernelEvidence, ...]:
        overlay = self.bundle.physical_overlay
        if overlay is None:
            return ()
        kernel_ids = {
            *(item.compiled_kernel_id for item in self.physical_instruction_groups),
            *(item.compiled_kernel_id for item in self.physical_control_groups),
            *(item.compiled_kernel_id for item in self.physical_unknown_groups),
            *(item.compiled_kernel_id for item in self.physical_thread_groups),
        }
        if not kernel_ids and len(overlay.compiled_kernels) == 1:
            kernel_ids.add(overlay.compiled_kernels[0].id)
        return tuple(item for item in overlay.compiled_kernels if item.id in kernel_ids)

    @property
    def physical_launches(self) -> tuple[PhysicalLaunchEvidence, ...]:
        overlay = self.bundle.physical_overlay
        if overlay is None:
            return ()
        kernel_ids = {item.id for item in self.compiled_kernels}
        return tuple(
            item for item in overlay.launches if item.compiled_kernel_id in kernel_ids
        )

    @property
    def physical_occupancy(self) -> tuple[PhysicalOccupancyEvidence, ...]:
        overlay = self.bundle.physical_overlay
        if overlay is None:
            return ()
        kernel_ids = {item.id for item in self.compiled_kernels}
        return tuple(
            item for item in overlay.occupancy if item.compiled_kernel_id in kernel_ids
        )

    @property
    def incoming_dependencies(self) -> tuple[ResolvedDependency, ...]:
        graph = self.bundle.resolved_schedule
        assert graph is not None
        return tuple(
            item for item in graph.dependencies if item.target_phase_id == self.phase_id
        )

    @property
    def outgoing_dependencies(self) -> tuple[ResolvedDependency, ...]:
        graph = self.bundle.resolved_schedule
        assert graph is not None
        return tuple(
            item for item in graph.dependencies if item.source_phase_id == self.phase_id
        )

    @property
    def states(self) -> tuple[ResolvedState, ...]:
        graph = self.bundle.resolved_schedule
        assert graph is not None
        return tuple(item for item in graph.states if self.phase_id in item.phase_ids)

    @property
    def carries(self) -> tuple[ResolvedCarry, ...]:
        graph = self.bundle.resolved_schedule
        assert graph is not None
        return tuple(
            item
            for item in graph.carries
            if self.phase_id in {item.source_phase_id, item.target_phase_id}
        )

    @property
    def pipeline_buffers(self) -> tuple[ResolvedPipelineBuffer, ...]:
        graph = self.bundle.resolved_schedule
        assert graph is not None
        return tuple(
            item
            for item in graph.pipeline_buffers
            if self.phase_id in item.producer_phase_ids
            or self.phase_id in item.consumer_phase_ids
        )

    @property
    def resource_orders(self) -> tuple[ResolvedResourceOrder, ...]:
        graph = self.bundle.resolved_schedule
        assert graph is not None
        return tuple(
            item for item in graph.resource_orders if self.phase_id in item.phase_ids
        )

    @property
    def compiled_constraint_witnesses(
        self,
    ) -> tuple[ResolvedCompiledConstraintWitness, ...]:
        graph = self.bundle.resolved_schedule
        assert graph is not None
        return tuple(
            item
            for item in graph.compiled_constraint_witnesses
            if self.phase_id in item.phase_ids
        )

    @property
    def unresolved(self) -> PhaseUnresolvedFacts:
        graph = self.bundle.resolved_schedule
        assert graph is not None
        overlay = self.bundle.physical_overlay
        semantic_ids = self.semantic_fact_ids
        action_ids = set(self.phase.candidate_action_ids)
        physical_ids = set(self.phase.physical_group_ids)
        candidates = () if overlay is None else overlay.binding_candidates
        binding_ids = tuple(
            item.id
            for item in candidates
            if item.id in graph.unresolved_binding_candidate_ids
            and (
                action_ids.intersection(item.semantic_fact_ids)
                or semantic_ids.intersection(item.semantic_fact_ids)
                or physical_ids.intersection(item.physical_group_ids)
            )
        )
        grouping_ids = tuple(
            item.id
            for item in self.bundle.phase_grouping_evidence
            if item.id in graph.unresolved_grouping_evidence_ids
            and action_ids.intersection(item.action_ids)
        )
        carry_ids = {
            item.id
            for item in self.semantic_state_carries
            if item.id in graph.unresolved_carry_fact_ids
        }
        unresolved_constraint_ids: tuple[str, ...] = ()
        constraints = self.bundle.compiled_constraints
        if (
            constraints is not None
            and constraints.id in graph.unresolved_compiled_constraint_ids
            and any(
                input_id in self.phase.candidate_action_ids
                or input_id in self.phase.physical_group_ids
                for input_id in (
                    constraints.ordered_input_ids or constraints.best_effort_input_ids
                )
            )
        ):
            unresolved_constraint_ids = (constraints.id,)
        unresolved_dependency_ids = set(graph.unresolved_dependency_evidence_ids)
        dependency_ids: list[str] = []
        for dependency in self.bundle.semantic.explicit_dependencies:
            if dependency.id in unresolved_dependency_ids and (
                dependency.source_fact_id in semantic_ids
                or dependency.target_fact_id in semantic_ids
            ):
                dependency_ids.append(dependency.id)
        for evidence in self.bundle.derived_evidence:
            payload = evidence.payload
            if (
                evidence.id in unresolved_dependency_ids
                and isinstance(payload, DependencyDerivationEvidence)
                and (
                    set(payload.source_fact_ids).intersection(semantic_ids)
                    or set(payload.target_fact_ids).intersection(semantic_ids)
                )
            ):
                dependency_ids.append(evidence.id)
        return PhaseUnresolvedFacts(
            tuple(
                item
                for item in self.bundle.unresolved_semantic_fact_ids
                if item in semantic_ids
            ),
            binding_ids,
            grouping_ids,
            tuple(sorted(carry_ids)),
            unresolved_constraint_ids,
            tuple(dict.fromkeys(dependency_ids)),
        )


def phase_semantic_fact_ids(
    bundle: AnalysisPlanBundle, phase: ResolvedPhase
) -> frozenset[str]:
    """Return one canonical typed reachability closure for phase consumers."""

    tree = bundle.semantic
    direct_ids = set(direct_phase_semantic_ids(bundle, phase))
    _, enclosing_regions = _region_context_ids(bundle, phase)
    relevant = {*direct_ids, *enclosing_regions}
    regions = {item.id: item for item in tree.regions}
    operations = {item.id: item for item in tree.operations}
    accesses = {item.id: item for item in tree.accesses}
    controls = {item.id: item for item in tree.controls}
    loops = {item.id: item for item in tree.loops}
    carries = {item.id: item for item in tree.carries}
    domains = {item.id: item for item in tree.domains}
    layouts = {item.id: item for item in tree.layouts}
    annotations = {item.id: item for item in tree.annotations}
    expressions = {item.id: item for item in tree.expressions}
    axes = {item.id: item for item in tree.axes}
    for dependency in tree.explicit_dependencies:
        if (
            dependency.source_fact_id in direct_ids
            or dependency.target_fact_id in direct_ids
        ):
            relevant.add(dependency.id)
            relevant.update(dependency.token_expr_ids)

    def add(*values: str | None) -> None:
        relevant.update(item for item in values if item is not None)

    changed = True
    while changed:
        before = len(relevant)
        for item in tuple(regions.values()):
            if item.id in relevant:
                add(
                    item.parent_id,
                    item.loop_axis_id,
                    item.predicate_expr_id,
                    item.operation_id,
                    item.control_id,
                )
        for item in tuple(operations.values()):
            if item.id not in relevant:
                continue
            add(item.region_id, item.domain_id, *item.value_root_ids)
            add(*item.access_ids, *item.control_ids)
            if item.primitive_payload is not None:
                add(*item.primitive_payload.result_expr_ids)
                for argument in item.primitive_payload.arguments:
                    add(*argument.value_expr_ids, *argument.semantic_fact_ids)
        for item in tuple(accesses.values()):
            if item.id in relevant:
                add(
                    item.buffer_id,
                    *item.index_root_ids,
                    item.value_root_id,
                    item.predicate_expr_id,
                    *item.enclosing_axis_ids,
                )
        for item in tuple(controls.values()):
            if item.id in relevant:
                add(
                    item.region_id,
                    *item.token_expr_ids,
                    item.participant_domain_id,
                    item.condition_expr_id,
                    item.loop_region_id,
                    item.work_assignment_expr_id,
                )
        for item in tuple(loops.values()):
            if item.region_id in relevant or item.id in relevant:
                add(
                    item.id,
                    item.region_id,
                    item.axis_id,
                    item.trip_count_expr_id,
                    item.work_assignment_expr_id,
                    *item.exit_control_ids,
                    *item.carry_ids,
                )
        for item in tuple(carries.values()):
            if item.id in relevant:
                add(
                    item.loop_id,
                    item.state_buffer_id,
                    *item.state_access_ids,
                    item.source_control_id,
                    item.target_control_id,
                )
        for item in tuple(domains.values()):
            if item.id in relevant:
                add(*item.axis_ids, *item.mapping_expr_ids, *item.fact_refs)
        for item in tuple(layouts.values()):
            if item.id in relevant or item.logical_domain_id in relevant:
                add(
                    item.id,
                    item.logical_domain_id,
                    *item.mapping_expr_ids,
                    *item.fact_refs,
                )
        for item in tuple(annotations.values()):
            if item.id in relevant or set(item.target_fact_ids).intersection(relevant):
                add(item.id, *item.value_expr_ids)
        for item in tuple(expressions.values()):
            if item.id in relevant:
                add(*item.operand_ids, item.access_leaf_id)
        for item in tuple(axes.values()):
            if item.id in relevant:
                add(item.parent_axis_id)
        changed = len(relevant) != before

    # Dependency records are relationship context. Their opposite semantic
    # endpoint is intentionally not traversed into this phase's local closure.
    return frozenset(relevant)


__all__ = [
    "PhaseFactIndex",
    "PhaseFactView",
    "PhaseUnresolvedFacts",
    "direct_phase_semantic_ids",
    "phase_semantic_fact_ids",
]
