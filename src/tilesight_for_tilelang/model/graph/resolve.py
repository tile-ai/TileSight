"""Resolve vNext semantic and compiled facts into an execution topology.

The resolver is deliberately family-agnostic.  It accepts only relationships
already present in the semantic/physical layers and never calls a cost model.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace

from tilesight_for_tilelang.model.graph.actor_projector import project_actor_role, project_phase_actor_bindings
from tilesight_for_tilelang.contracts import content_digest
from tilesight_for_tilelang.model.graph.dependency_projector import project_dependencies, project_pipeline_buffers
from tilesight_for_tilelang.model.graph.hint_projector import project_graph_hints
from tilesight_for_tilelang.contracts.core import Diagnostic, FactSource
from tilesight_for_tilelang.model.graph.periodic_projector import project_periodic_regions
from tilesight_for_tilelang.model.queries.phases import direct_phase_semantic_ids
from tilesight_for_tilelang.model.graph.phase_projector import action_semantic_regions
from tilesight_for_tilelang.model.graph.region_projector import project_execution_region_ownership
from tilesight_for_tilelang.contracts.relations import (
    semantic_region_ancestors,
    semantic_region_precedes,
    semantic_region_preorder,
)
from tilesight_for_tilelang.model.graph.state_projector import project_derived_states, project_semantic_carries
from tilesight_for_tilelang.vnext_schema import (
    VNEXT_SCHEMA_VERSION,
    AnalysisPlanBundle,
    CandidateScheduleAction,
    PeriodicRegionAnnotation,
    ResolvedActor,
    ResolvedCarry,
    ResolvedCompiledConstraintWitness,
    ResolvedDependency,
    ResolvedExecutionRegion,
    ResolvedPhase,
    ResolvedPipelineBuffer,
    ResolvedResourceOrder,
    ResolvedScheduleGraph,
    ResolvedState,
    SemanticPhysicalBinding,
    require_valid_vnext_bundle,
)

RESOLVER_ID = "tilesight_for_tilelang.schedule_resolver"
RESOLVER_VERSION = "1"


def _id(kind: str, *parts: object) -> str:
    return f"{kind}:{content_digest((kind, *parts))[:20]}"


def _diagnostic(code: str, message: str, **details: object) -> Diagnostic:
    return Diagnostic(
        code,
        "warning",
        message,
        details=details,
        category="unsupported",
        stage="schedule_resolution",
        boundary="adapter.schedule_resolver",
    )


def _binding_source(candidate_ids: tuple[str, ...]) -> FactSource:
    digest = content_digest(candidate_ids)
    return FactSource(
        "compiled_fact",
        RESOLVER_ID,
        checkpoint="schedule_resolution",
        confidence="high",
        details={"candidate_binding_ids": candidate_ids},
        source_ref=f"schedule-resolution:{digest}",
        extractor_version=RESOLVER_VERSION,
    )


def _candidate_kind(candidate: SemanticPhysicalBinding) -> str | None:
    """Classify only the relation explicitly witnessed by one candidate."""

    semantic_count = len(candidate.semantic_fact_ids)
    physical_count = len(candidate.physical_group_ids)
    if semantic_count == physical_count == 1:
        return "exact"
    if semantic_count == 1 and physical_count > 1:
        return "split"
    if semantic_count > 1 and physical_count == 1:
        return "fused"
    return None


def _candidate_subsumes(
    witness: SemanticPhysicalBinding, other: SemanticPhysicalBinding
) -> bool:
    """Return whether one explicit witness makes another record redundant."""

    return (
        witness.scope == other.scope
        and witness.id != other.id
        and set(other.semantic_fact_ids).issubset(witness.semantic_fact_ids)
        and set(other.physical_group_ids).issubset(witness.physical_group_ids)
        and (
            set(other.semantic_fact_ids) != set(witness.semantic_fact_ids)
            or set(other.physical_group_ids) != set(witness.physical_group_ids)
        )
    )


def _same_candidate_relation(
    left: SemanticPhysicalBinding, right: SemanticPhysicalBinding
) -> bool:
    return (
        left.scope == right.scope
        and set(left.semantic_fact_ids) == set(right.semantic_fact_ids)
        and set(left.physical_group_ids) == set(right.physical_group_ids)
    )


def _accepted_bindings(
    bundle: AnalysisPlanBundle,
) -> tuple[
    tuple[SemanticPhysicalBinding, ...],
    tuple[str, ...],
    tuple[Diagnostic, ...],
]:
    overlay = bundle.physical_overlay
    if overlay is None:
        return (), (), ()
    eligible = tuple(
        sorted(
            (
                item
                for item in overlay.binding_candidates
                if item.kind == "candidate" and item.confidence > 0.0
            ),
            key=lambda item: item.id,
        )
    )
    unresolved = {
        item.id for item in overlay.binding_candidates if item not in eligible
    }
    accepted: list[SemanticPhysicalBinding] = []
    diagnostics: list[Diagnostic] = []
    classified = tuple((item, _candidate_kind(item)) for item in eligible)
    maximal: list[SemanticPhysicalBinding] = []
    for candidate, kind in classified:
        if kind is None:
            unresolved.add(candidate.id)
            diagnostics.append(
                _diagnostic(
                    "VNEXT_BINDING_CANDIDATE_AMBIGUOUS",
                    "candidate does not independently prove exact, split, or fused binding",
                    candidate_binding_id=candidate.id,
                    semantic_fact_ids=candidate.semantic_fact_ids,
                    physical_group_ids=candidate.physical_group_ids,
                )
            )
            continue
        if any(
            other_kind is not None and _candidate_subsumes(other, candidate)
            for other, other_kind in classified
        ):
            continue
        if any(
            other_kind is not None
            and other.id < candidate.id
            and _same_candidate_relation(other, candidate)
            for other, other_kind in classified
        ):
            continue
        maximal.append(candidate)

    absorbed_by_maximal = {
        candidate.id: {
            item.id
            for item, item_kind in classified
            if item_kind is not None
            and (
                _same_candidate_relation(candidate, item)
                or _candidate_subsumes(candidate, item)
            )
        }
        for candidate in maximal
    }
    conflicting: set[str] = set()
    for index, left in enumerate(maximal):
        for right in maximal[index + 1 :]:
            if left.scope != right.scope:
                continue
            if set(left.semantic_fact_ids).intersection(right.semantic_fact_ids) or set(
                left.physical_group_ids
            ).intersection(right.physical_group_ids):
                conflicting.update((left.id, right.id))
    if conflicting:
        unresolved.update(
            candidate_id
            for maximal_id in conflicting
            for candidate_id in absorbed_by_maximal[maximal_id]
        )
        diagnostics.append(
            _diagnostic(
                "VNEXT_BINDING_CANDIDATES_CONFLICT",
                "overlapping candidates lack one explicit joint relation witness",
                candidate_binding_ids=tuple(sorted(conflicting)),
            )
        )

    for candidate in maximal:
        if candidate.id in conflicting:
            continue
        kind = _candidate_kind(candidate)
        assert kind is not None
        # A split actor binding would erase which physical group owns each actor,
        # because ResolvedActor intentionally stores only binding IDs.  Keep it
        # unresolved until an exact per-actor candidate exists.
        if candidate.scope == "actor" and kind == "split":
            unresolved.update(absorbed_by_maximal[candidate.id])
            diagnostics.append(
                _diagnostic(
                    "VNEXT_SPLIT_ACTOR_BINDING_UNRESOLVED",
                    "split actor candidate lacks an exact per-actor identity partition",
                    candidate_binding_ids=(candidate.id,),
                )
            )
            continue
        absorbed_ids = tuple(sorted(absorbed_by_maximal[candidate.id]))
        accepted.append(
            SemanticPhysicalBinding(
                _id(
                    "resolved_binding",
                    candidate.scope,
                    kind,
                    candidate.semantic_fact_ids,
                    candidate.physical_group_ids,
                    absorbed_ids,
                ),
                candidate.scope,
                kind,
                candidate.semantic_fact_ids,
                candidate.physical_group_ids,
                _binding_source(absorbed_ids),
                min(
                    item.confidence for item, _ in classified if item.id in absorbed_ids
                ),
                absorbed_ids,
            )
        )
    return (
        tuple(sorted(accepted, key=lambda item: item.id)),
        tuple(sorted(unresolved)),
        tuple(diagnostics),
    )


def _region_ancestors(bundle: AnalysisPlanBundle, region_id: str) -> tuple[str, ...]:
    return semantic_region_ancestors(bundle.semantic.regions, region_id)


def _action_regions(
    bundle: AnalysisPlanBundle, action: CandidateScheduleAction
) -> tuple[str, ...]:
    return action_semantic_regions(bundle, action)


def _phase_semantic_ids(
    bundle: AnalysisPlanBundle, phase: ResolvedPhase
) -> frozenset[str]:
    return direct_phase_semantic_ids(bundle, phase)


def _semantic_region_preorder(bundle: AnalysisPlanBundle) -> dict[str, int]:
    """Return a stable presentation order, never an execution-order proof."""

    return semantic_region_preorder(
        bundle.semantic.regions, bundle.semantic.root_region_id
    )


def _semantic_action_presentation_keys(
    bundle: AnalysisPlanBundle,
) -> dict[str, int]:
    """Order containers deterministically without asserting execution order."""

    preorder = _semantic_region_preorder(bundle)
    result: dict[str, int] = {}
    for action in bundle.candidate_actions:
        ranks = tuple(
            preorder[item]
            for item in _action_regions(bundle, action)
            if item in preorder
        )
        if ranks:
            result[action.id] = min(ranks)
    return result


def _semantic_region_precedes(
    bundle: AnalysisPlanBundle, left_region_id: str, right_region_id: str
) -> bool:
    """Prove lexical order only through one sequential region's child order."""
    return semantic_region_precedes(
        bundle.semantic.regions, left_region_id, right_region_id
    )


def _resolved_dependencies(
    bundle: AnalysisPlanBundle,
    phases: tuple[ResolvedPhase, ...],
) -> tuple[
    tuple[ResolvedDependency, ...],
    tuple[Diagnostic, ...],
    tuple[str, ...],
    tuple[str, ...],
]:
    projection = project_dependencies(bundle, phases)
    dependencies = tuple(
        ResolvedDependency(
            _id(
                "dependency",
                item.source_phase_id,
                item.target_phase_id,
                item.kind,
                item.iteration_distance,
                item.evidence_ids,
            ),
            item.source_phase_id,
            item.target_phase_id,
            item.kind,
            item.evidence_ids,
            item.iteration_distance,
        )
        for item in projection.dependencies
    )
    return (
        dependencies,
        projection.diagnostics,
        projection.consumed_internal_evidence_ids,
        projection.unresolved_evidence_ids,
    )


def project_schedule_dependencies(
    bundle: AnalysisPlanBundle,
    phases: tuple[ResolvedPhase, ...],
) -> tuple[
    tuple[ResolvedDependency, ...],
    tuple[Diagnostic, ...],
    tuple[str, ...],
    tuple[str, ...],
]:
    """Pure, shared dependency projection used by resolver and postcondition."""

    return _resolved_dependencies(bundle, phases)


def _resolved_state_and_carries(
    bundle: AnalysisPlanBundle,
    phases: tuple[ResolvedPhase, ...],
    resolved_region_ids: dict[str, str],
) -> tuple[
    tuple[ResolvedState, ...],
    tuple[ResolvedCarry, ...],
    tuple[str, ...],
    tuple[str, ...],
]:
    states: list[ResolvedState] = []
    carries: list[ResolvedCarry] = []
    semantic_projection = project_semantic_carries(bundle, phases)
    state_id_by_carry_fact: dict[str, str] = {}
    for projected in semantic_projection.states:
        state_id = _id("state", projected.carry_fact_id)
        state_id_by_carry_fact[projected.carry_fact_id] = state_id
        states.append(
            ResolvedState(
                state_id,
                resolved_region_ids[projected.semantic_region_id],
                projected.phase_ids,
                projected.semantic_fact_ids,
                (projected.carry_fact_id,),
            )
        )
    for projected in semantic_projection.carries:
        carries.append(
            ResolvedCarry(
                _id(
                    "carry",
                    projected.carry_fact_id,
                    projected.source_phase_id,
                    projected.target_phase_id,
                ),
                state_id_by_carry_fact[projected.carry_fact_id],
                projected.source_phase_id,
                projected.target_phase_id,
                projected.iteration_distance,
                (projected.carry_fact_id,),
            )
        )
    state_projection = project_derived_states(bundle, phases)
    for projected in state_projection.states:
        region_id = resolved_region_ids.get(projected.semantic_region_id)
        if region_id is None:
            continue
        matching_index = next(
            (
                index
                for index, state in enumerate(states)
                if state.region_id == region_id
                and set(state.phase_ids) == set(projected.phase_ids)
                and set(state.semantic_fact_ids)
                == set(projected.semantic_fact_ids)
            ),
            None,
        )
        if matching_index is not None:
            state = states[matching_index]
            states[matching_index] = replace(
                state,
                evidence_ids=tuple(
                    dict.fromkeys((*state.evidence_ids, projected.evidence_id))
                ),
            )
            continue
        states.append(
            ResolvedState(
                _id("state", projected.evidence_id),
                region_id,
                projected.phase_ids,
                projected.semantic_fact_ids,
                (projected.evidence_id,),
            )
        )
    return (
        tuple(states),
        tuple(carries),
        semantic_projection.unresolved_carry_fact_ids,
        state_projection.unresolved_evidence_ids,
    )


def _pipeline_buffers(
    bundle: AnalysisPlanBundle,
    phases: tuple[ResolvedPhase, ...],
    dependencies: tuple[ResolvedDependency, ...],
) -> tuple[ResolvedPipelineBuffer, ...]:
    return tuple(
        ResolvedPipelineBuffer(
            _id(
                "pipeline_buffer",
                item.semantic_buffer_ids,
                item.producer_phase_ids,
                item.consumer_phase_ids,
            ),
            item.semantic_buffer_ids,
            item.producer_phase_ids,
            item.consumer_phase_ids,
            item.capacity,
            item.evidence_ids,
        )
        for item in project_pipeline_buffers(bundle, phases, dependencies)
    )


def _resolve_schedule(bundle: AnalysisPlanBundle) -> AnalysisPlanBundle:
    """Attach one immutable, auditable resolved graph to a vNext bundle."""

    if bundle.resolved_schedule is not None or bundle.realized_trace is not None:
        raise ValueError(
            "schedule resolution is single-assignment and precedes tracing"
        )
    require_valid_vnext_bundle(bundle)
    accepted_bindings, unresolved_candidates, binding_diagnostics = _accepted_bindings(
        bundle
    )
    action_bindings = tuple(
        item for item in accepted_bindings if item.scope == "action"
    )
    actor_bindings = tuple(item for item in accepted_bindings if item.scope == "actor")
    deferred_bindings = tuple(
        item for item in accepted_bindings if item.scope not in {"action", "actor"}
    )
    diagnostics: list[Diagnostic] = list(binding_diagnostics)

    action_by_id = {item.id: item for item in bundle.candidate_actions}
    phases: list[ResolvedPhase] = []
    consumed_actions: set[str] = set()
    consumed_physical: set[str] = set()
    for binding in action_bindings:
        semantic_regions = tuple(
            dict.fromkeys(
                region_id
                for action_id in binding.semantic_fact_ids
                if action_id in action_by_id
                for region_id in _action_regions(bundle, action_by_id[action_id])
            )
        )
        if binding.kind == "split":
            for physical_group_id in binding.physical_group_ids:
                phases.append(
                    ResolvedPhase(
                        _id("phase", binding.id, physical_group_id),
                        "actor:generic",
                        semantic_regions,
                        binding.semantic_fact_ids,
                        (physical_group_id,),
                        (binding.id,),
                    )
                )
        else:
            phases.append(
                ResolvedPhase(
                    _id("phase", binding.id),
                    "actor:generic",
                    semantic_regions,
                    binding.semantic_fact_ids,
                    binding.physical_group_ids,
                    (binding.id,),
                )
            )
        consumed_actions.update(binding.semantic_fact_ids)
        consumed_physical.update(binding.physical_group_ids)
    for action in bundle.candidate_actions:
        if action.id in consumed_actions:
            continue
        phases.append(
            ResolvedPhase(
                _id("phase", action.id),
                "actor:generic",
                _action_regions(bundle, action),
                (action.id,),
            )
        )
        consumed_actions.add(action.id)

    consumed_groupings: list[str] = []
    unresolved_groupings: list[str] = []
    for grouping in bundle.phase_grouping_evidence:
        owners = tuple(
            phase
            for phase in phases
            if set(phase.candidate_action_ids).intersection(grouping.action_ids)
        )
        owned_actions = {
            action_id
            for phase in owners
            for action_id in phase.candidate_action_ids
            if action_id in grouping.action_ids
        }
        can_group = (
            grouping.rationale != "unknown"
            and owned_actions == set(grouping.action_ids)
            and len(owners) == len(grouping.action_ids)
            and all(
                not phase.physical_group_ids and len(phase.candidate_action_ids) == 1
                for phase in owners
            )
        )
        if not can_group:
            unresolved_groupings.append(grouping.id)
            continue
        owner_ids = {item.id for item in owners}
        semantic_regions = tuple(
            dict.fromkeys(
                region_id for phase in owners for region_id in phase.semantic_region_ids
            )
        )
        phases = [phase for phase in phases if phase.id not in owner_ids]
        phases.append(
            ResolvedPhase(
                _id("phase", grouping.id),
                "actor:generic",
                semantic_regions,
                grouping.action_ids,
                grouping_evidence_ids=(grouping.id,),
            )
        )
        consumed_groupings.append(grouping.id)

    overlay = bundle.physical_overlay
    schedulable_groups = (
        () if overlay is None else tuple(overlay.schedulable_group_ids())
    )
    for physical_group_id in sorted(schedulable_groups):
        if physical_group_id in consumed_physical:
            continue
        phases.append(
            ResolvedPhase(
                _id("phase", physical_group_id),
                "actor:generic",
                (),
                physical_group_ids=(physical_group_id,),
            )
        )
        consumed_physical.add(physical_group_id)

    # Canonical container order is derived from semantic topology. It is not a
    # hardware order claim, but it prevents input collection order from leaking
    # into an otherwise identical resolved graph.
    semantic_action_ranks = _semantic_action_presentation_keys(bundle)
    phases.sort(
        key=lambda phase: (
            min(
                (
                    semantic_action_ranks[action_id]
                    for action_id in phase.candidate_action_ids
                    if action_id in semantic_action_ranks
                ),
                default=len(semantic_action_ranks) + 1,
            ),
            0 if phase.candidate_action_ids else 1,
            phase.id,
        )
    )

    # Non-action bindings are accepted only when their semantic endpoints and
    # physical endpoint partition already agree with the action-derived phases.
    kept_deferred: list[SemanticPhysicalBinding] = []
    for binding in deferred_bindings:
        owners = tuple(
            phase
            for phase in phases
            if set(phase.physical_group_ids).intersection(binding.physical_group_ids)
        )
        semantic_match = all(
            set(binding.semantic_fact_ids).issubset(_phase_semantic_ids(bundle, phase))
            for phase in owners
        )
        physical_union = {
            group_id
            for phase in owners
            for group_id in phase.physical_group_ids
            if group_id in binding.physical_group_ids
        }
        owner_count_valid = (
            len(owners) >= 2 if binding.kind == "split" else len(owners) == 1
        )
        if (
            semantic_match
            and owner_count_valid
            and physical_union == set(binding.physical_group_ids)
        ):
            kept_deferred.append(binding)
            owner_ids = {item.id for item in owners}
            phases = [
                replace(
                    phase,
                    binding_ids=(*phase.binding_ids, binding.id),
                )
                if phase.id in owner_ids
                else phase
                for phase in phases
            ]
        else:
            unresolved_candidates = tuple(
                sorted(
                    {
                        *unresolved_candidates,
                        *(
                            evidence_id
                            for evidence_id in binding.evidence_ids
                            if overlay is not None
                            and evidence_id
                            in {item.id for item in overlay.binding_candidates}
                        ),
                    }
                )
            )
            diagnostics.append(
                _diagnostic(
                    "VNEXT_DEFERRED_BINDING_UNRESOLVED",
                    "non-action binding does not agree with the resolved phase partition",
                    binding_id=binding.id,
                )
            )

    accepted_bindings = (*actor_bindings, *action_bindings, *kept_deferred)
    actors: list[ResolvedActor] = [ResolvedActor("actor:generic", "generic")]
    actor_for_binding: dict[str, str] = {}
    for binding in actor_bindings:
        actor_id = _id("actor", binding.id)
        actors.append(
            ResolvedActor(
                actor_id,
                project_actor_role(bundle, binding),
                (binding.id,),
            )
        )
        actor_for_binding[binding.id] = actor_id

    constraints = bundle.compiled_constraints
    actor_projection = {
        item.phase_id: item
        for item in project_phase_actor_bindings(bundle, tuple(phases), actor_bindings)
    }
    # Source-only actors are logical thread domains, not physical bindings.
    # Use the same proof as dependency projection; do not fabricate CUDA facts.
    source_actors: dict[str, ResolvedActor] = {}
    updated_phases: list[ResolvedPhase] = []
    actor_ambiguity = False
    for phase in phases:
        selection = actor_projection[phase.id]
        actor_id = (
            actor_for_binding[selection.binding_id]
            if selection.binding_id is not None
            else "actor:generic"
        )
        if selection.source_actor_id is not None:
            actor_id = selection.source_actor_id
            source_actors.setdefault(actor_id, ResolvedActor(actor_id, selection.role))
        if selection.ambiguous:
            actor_ambiguity = True
            diagnostics.append(
                _diagnostic(
                    "VNEXT_PHASE_ACTOR_AMBIGUOUS",
                    "incomparable actor bindings match the same phase",
                    phase_id=phase.id,
                    binding_ids=selection.applicable_binding_ids,
                )
            )
        updated_phases.append(replace(phase, actor_id=actor_id))
    phases_tuple = tuple(updated_phases)
    actors.extend(source_actors.values())

    resolved_region_ids = {
        region.id: _id("resolved_region", region.id)
        for region in bundle.semantic.regions
    }
    phase_ids_by_region: dict[str, list[str]] = defaultdict(list)
    physical_ids_by_region: dict[str, list[str]] = defaultdict(list)
    physical_only_region_ids: list[str] = []
    for ownership in project_execution_region_ownership(bundle, phases_tuple):
        if ownership.semantic_region_id is None:
            resolved_region_id = _id(
                "resolved_region", "physical_only", ownership.phase_ids[0]
            )
            physical_only_region_ids.append(resolved_region_id)
        else:
            resolved_region_id = resolved_region_ids[ownership.semantic_region_id]
        phase_ids_by_region[resolved_region_id].extend(ownership.phase_ids)
        physical_ids_by_region[resolved_region_id].extend(
            ownership.physical_group_ids
        )

    periodic_annotations: list[PeriodicRegionAnnotation] = []
    annotation_by_region: dict[str, str] = {}
    periodic_projection = project_periodic_regions(bundle, phases_tuple)
    for projected in periodic_projection.annotations:
        resolved_region_id = resolved_region_ids[projected.semantic_region_id]
        annotation_id = _id("periodic", projected.semantic_loop_ids[0])
        periodic_annotations.append(
            PeriodicRegionAnnotation(
                annotation_id,
                resolved_region_id,
                projected.semantic_loop_ids,
                projected.iterations,
                projected.iterations_expr_id,
                projected.stages,
                projected.boundary_anchor_phase_id,
                projected.selection_evidence_ids,
            )
        )
        annotation_by_region[projected.semantic_region_id] = annotation_id

    kind_map = {
        "kernel": "kernel",
        "sequence": "sequence",
        "loop": "loop",
        "pipelined_loop": "periodic_loop",
        "persistent_loop": "persistent_loop",
        "branch": "branch",
        "actor": "actor",
        "native": "native",
        "operation": "operation",
        "unknown": "unknown",
    }
    execution_regions: list[ResolvedExecutionRegion] = []
    for semantic_region in bundle.semantic.regions:
        resolved_region_id = resolved_region_ids[semantic_region.id]
        child_ids = tuple(
            resolved_region_ids[item] for item in semantic_region.child_ids
        )
        if semantic_region.id == bundle.semantic.root_region_id:
            child_ids = (*child_ids, *physical_only_region_ids)
        execution_regions.append(
            ResolvedExecutionRegion(
                resolved_region_id,
                kind_map[semantic_region.kind],
                None
                if semantic_region.parent_id is None
                else resolved_region_ids[semantic_region.parent_id],
                child_ids,
                (semantic_region.id,),
                tuple(phase_ids_by_region.get(resolved_region_id, ())),
                tuple(
                    dict.fromkeys(physical_ids_by_region.get(resolved_region_id, ()))
                ),
                annotation_by_region.get(semantic_region.id),
            )
        )
    for resolved_region_id in physical_only_region_ids:
        execution_regions.append(
            ResolvedExecutionRegion(
                resolved_region_id,
                "physical_only",
                resolved_region_ids[bundle.semantic.root_region_id],
                phase_ids=tuple(phase_ids_by_region[resolved_region_id]),
                physical_group_ids=tuple(physical_ids_by_region[resolved_region_id]),
            )
        )

    (
        dependencies,
        dependency_diagnostics,
        consumed_internal_dependency_evidence_ids,
        unresolved_dependency_evidence_ids,
    ) = project_schedule_dependencies(bundle, phases_tuple)
    diagnostics.extend(dependency_diagnostics)
    (
        states,
        carries,
        unresolved_carries,
        unresolved_state_evidence_ids,
    ) = _resolved_state_and_carries(bundle, phases_tuple, resolved_region_ids)
    pipeline_buffers = _pipeline_buffers(bundle, phases_tuple, dependencies)

    hint_projection = project_graph_hints(bundle, phases_tuple)
    resource_orders = tuple(
        ResolvedResourceOrder(
            _id("resource_order", item.hint_id, item.phase_ids),
            item.resource,
            item.phase_ids,
            item.policy,
            (item.hint_id,),
        )
        for item in hint_projection.resource_orders
    )
    unconsumed_hint_ids = hint_projection.unresolved_hint_ids
    if unconsumed_hint_ids:
        diagnostics.append(
            _diagnostic(
                "VNEXT_GRAPH_HINT_UNRESOLVED",
                "accepted graph hints without sufficient typed resolution evidence were preserved as partial",
                hint_ids=unconsumed_hint_ids,
            )
        )

    witnesses: tuple[ResolvedCompiledConstraintWitness, ...] = ()
    unresolved_compiled_constraints: tuple[str, ...] = ()
    if constraints is not None:
        inputs = constraints.ordered_input_ids or constraints.best_effort_input_ids
        owners_by_input = {
            input_id: tuple(
                phase.id
                for phase in phases_tuple
                if input_id in phase.candidate_action_ids
                or input_id in phase.physical_group_ids
            )
            for input_id in inputs
        }
        fixed_ambiguous = constraints.order_policy == "fixed" and any(
            len(owners) != 1 for owners in owners_by_input.values()
        )
        missing_input = any(not owners for owners in owners_by_input.values())
        unresolved_dependency_constraint = bool(
            set(constraints.semantic_dependency_ids).intersection(
                unresolved_dependency_evidence_ids
            )
        )
        if fixed_ambiguous or missing_input or unresolved_dependency_constraint:
            unresolved_compiled_constraints = (constraints.id,)
            diagnostics.append(
                _diagnostic(
                    "VNEXT_COMPILED_CONSTRAINT_UNRESOLVED",
                    "compiled input-to-phase projection lacks a provable ordered witness",
                    constraint_id=constraints.id,
                    input_phase_ids=tuple(owners_by_input.items()),
                    unresolved_dependency_evidence_ids=tuple(
                        sorted(
                            set(constraints.semantic_dependency_ids).intersection(
                                unresolved_dependency_evidence_ids
                            )
                        )
                    ),
                )
            )
        else:
            input_phase_ids = tuple(
                dict.fromkeys(
                    phase_id
                    for input_id in inputs
                    for phase_id in owners_by_input[input_id]
                )
            )
            relevant_binding_ids = tuple(
                binding.id
                for binding in accepted_bindings
                if set(inputs).intersection(
                    (*binding.semantic_fact_ids, *binding.physical_group_ids)
                )
            )
            relevant_dependency_ids = tuple(
                dependency.id
                for dependency in dependencies
                if set(dependency.evidence_ids).intersection(
                    constraints.semantic_dependency_ids
                )
            )
            witnesses = (
                ResolvedCompiledConstraintWitness(
                    _id("compiled_witness", constraints.id, input_phase_ids),
                    constraints.id,
                    input_phase_ids,
                    (
                        "preserved"
                        if constraints.order_policy == "fixed"
                        else "selected"
                    ),
                    relevant_dependency_ids,
                    relevant_binding_ids,
                ),
            )

    thread_group_ids = (
        set() if overlay is None else {item.id for item in overlay.thread_groups}
    )
    bound_thread_group_ids = {
        group_id
        for binding in actor_bindings
        for group_id in binding.physical_group_ids
    }
    unresolved_thread_groups = tuple(sorted(thread_group_ids - bound_thread_group_ids))
    partial_reasons: set[str] = set()
    if overlay is None:
        partial_reasons.add("physical_overlay_absent")
    if bundle.semantic.coverage_state != "complete":
        partial_reasons.add("semantic_partial")
    if overlay is not None and overlay.coverage_state != "complete":
        partial_reasons.add("physical_partial")
    if unresolved_candidates:
        partial_reasons.add("unresolved_binding_candidate")
    if unresolved_groupings:
        partial_reasons.add("unresolved_phase_grouping")
    if unconsumed_hint_ids:
        partial_reasons.add("unresolved_graph_hint")
    if unresolved_thread_groups:
        partial_reasons.add("unresolved_thread_group")
    if unresolved_carries:
        partial_reasons.add("unresolved_semantic_carry")
    if unresolved_state_evidence_ids:
        partial_reasons.add("unresolved_state_evidence")
    if periodic_projection.unresolved_loop_ids:
        partial_reasons.add("unresolved_periodic_loop")
        diagnostics.append(
            _diagnostic(
                "VNEXT_PERIODIC_PROJECTION_UNRESOLVED",
                "periodic loop lacks stages, anchor, or selection evidence",
                loop_ids=periodic_projection.unresolved_loop_ids,
            )
        )
    if actor_ambiguity:
        partial_reasons.add("ambiguous_phase_actor")
    if unresolved_compiled_constraints:
        partial_reasons.add("unresolved_compiled_constraint")
    if dependency_diagnostics:
        partial_reasons.add("unresolved_dependency_order")
    if unresolved_dependency_evidence_ids:
        partial_reasons.add("unresolved_typed_dependency")
    if bundle.unresolved_semantic_fact_ids:
        partial_reasons.add("unresolved_semantic_fact")
    if any(
        item.requested_completion_semantics == "unknown"
        for item in bundle.candidate_actions
    ):
        partial_reasons.add("unknown_completion")
    if partial_reasons:
        diagnostics.append(
            _diagnostic(
                "VNEXT_RESOLVED_SCHEDULE_PARTIAL",
                "resolved topology preserves all inputs but some execution facts remain partial",
                reasons=tuple(sorted(partial_reasons)),
            )
        )
    resolved = ResolvedScheduleGraph(
        VNEXT_SCHEMA_VERSION,
        RESOLVER_ID,
        RESOLVER_VERSION,
        bundle.semantic.root_region_id,
        resolved_region_ids[bundle.semantic.root_region_id],
        tuple(execution_regions),
        tuple(periodic_annotations),
        phases_tuple,
        tuple(actors),
        dependencies,
        states,
        carries,
        pipeline_buffers,
        resource_orders=tuple(resource_orders),
        compiled_constraint_witnesses=witnesses,
        bindings=tuple(accepted_bindings),
        consumed_action_ids=tuple(item.id for item in bundle.candidate_actions),
        consumed_grouping_evidence_ids=tuple(consumed_groupings),
        unresolved_grouping_evidence_ids=tuple(unresolved_groupings),
        consumed_physical_group_ids=tuple(sorted(consumed_physical)),
        unresolved_thread_group_ids=unresolved_thread_groups,
        unresolved_binding_candidate_ids=unresolved_candidates,
        unresolved_carry_fact_ids=unresolved_carries,
        consumed_internal_dependency_evidence_ids=(
            consumed_internal_dependency_evidence_ids
        ),
        unresolved_dependency_evidence_ids=unresolved_dependency_evidence_ids,
        unresolved_graph_hint_ids=unconsumed_hint_ids,
        unresolved_periodic_loop_ids=periodic_projection.unresolved_loop_ids,
        unresolved_state_evidence_ids=unresolved_state_evidence_ids,
        unresolved_compiled_constraint_ids=unresolved_compiled_constraints,
        coverage_state="partial" if partial_reasons else "complete",
        diagnostics=tuple(diagnostics),
    )
    result = replace(bundle, resolved_schedule=resolved)
    require_valid_vnext_bundle(result)
    return result


class ScheduleResolver:
    """Versioned, stateless Phase-3 resolver boundary."""

    resolver_id = RESOLVER_ID
    resolver_version = RESOLVER_VERSION

    def resolve(self, bundle: AnalysisPlanBundle) -> AnalysisPlanBundle:
        return _resolve_schedule(bundle)


DEFAULT_SCHEDULE_RESOLVER = ScheduleResolver()


def resolve_schedule(bundle: AnalysisPlanBundle) -> AnalysisPlanBundle:
    """Resolve with the adapter's default versioned resolver."""

    return DEFAULT_SCHEDULE_RESOLVER.resolve(bundle)


__all__ = [
    "DEFAULT_SCHEDULE_RESOLVER",
    "RESOLVER_ID",
    "RESOLVER_VERSION",
    "ScheduleResolver",
    "project_schedule_dependencies",
    "resolve_schedule",
]
