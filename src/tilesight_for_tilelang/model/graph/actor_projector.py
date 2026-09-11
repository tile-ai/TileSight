"""Schema-independent phase-to-actor binding selection contract."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from tilesight_for_tilelang.contracts.relations import semantic_region_ancestors


@dataclass(frozen=True)
class ProjectedPhaseActor:
    phase_id: str
    binding_id: str | None
    role: str
    ambiguous: bool
    applicable_binding_ids: tuple[str, ...] = ()
    source_actor_id: str | None = None


def project_actor_role(bundle: object, binding: object) -> str:
    """Derive the canonical actor role from typed intent and thread-group kind."""

    roles = {
        evidence.payload.role
        for evidence in bundle.derived_evidence
        if getattr(evidence.payload, "kind", None) == "actor_intent"
        and evidence.payload.status == "exact"
        and evidence.payload.region_id in binding.semantic_fact_ids
    }
    overlay = bundle.physical_overlay
    thread_kinds = {
        group.kind
        for group in (() if overlay is None else overlay.thread_groups)
        if group.id in binding.physical_group_ids
    }
    if len(roles) == 1:
        return next(iter(roles))
    if thread_kinds == {"producer_warpgroup"}:
        return "producer"
    if thread_kinds == {"consumer_warpgroup"}:
        return "consumer"
    return "mixed" if roles or len(thread_kinds) > 1 else "generic"


def _most_specific_binding(
    regions: tuple[object, ...],
    matched_regions: dict[str, set[str]],
) -> tuple[str | None, bool]:
    if not matched_regions:
        return None, False

    def at_least_as_specific(left_id: str, right_id: str) -> bool:
        return all(
            any(
                right_region
                in semantic_region_ancestors(regions, left_region)
                for left_region in matched_regions[left_id]
            )
            for right_region in matched_regions[right_id]
        )

    maximal = tuple(
        candidate_id
        for candidate_id in matched_regions
        if not any(
            other_id != candidate_id
            and at_least_as_specific(other_id, candidate_id)
            and not at_least_as_specific(candidate_id, other_id)
            for other_id in matched_regions
        )
    )
    return (maximal[0], False) if len(maximal) == 1 else (None, True)


def project_phase_actor_bindings(
    bundle: object,
    phases: tuple[object, ...],
    actor_bindings: tuple[object, ...],
) -> tuple[ProjectedPhaseActor, ...]:
    """Select assignment > explicit > unique-most-specific inherited actor."""

    actions = {item.id: item for item in bundle.candidate_actions}
    constraints = bundle.compiled_constraints
    assignments = (
        {} if constraints is None else dict(constraints.action_thread_group_assignments)
    )
    binding_by_group = {
        group_id: binding
        for binding in actor_bindings
        for group_id in binding.physical_group_ids
    }
    semantic_region_ids = {item.id for item in bundle.semantic.regions}
    from tilesight_for_tilelang.model.graph.partition import infer_warp_specialized_partitions

    source_partitions = (
        infer_warp_specialized_partitions(bundle.semantic)
        if bundle.physical_overlay is None and constraints is None else ()
    )
    result: list[ProjectedPhaseActor] = []
    for phase in phases:
        inherited_matches: dict[str, set[str]] = defaultdict(set)
        for binding in actor_bindings:
            matching_regions = {
                semantic_region_id
                for phase_region_id in phase.semantic_region_ids
                for semantic_region_id in binding.semantic_fact_ids
                if semantic_region_id in semantic_region_ids
                and semantic_region_id
                in semantic_region_ancestors(
                    bundle.semantic.regions, phase_region_id
                )
            }
            if matching_regions:
                inherited_matches[binding.id].update(matching_regions)

        explicit_matches: dict[str, set[str]] = defaultdict(set)
        assigned_binding_ids: set[str] = set()
        for action_id in phase.candidate_action_ids:
            action = actions.get(action_id)
            if action is not None:
                for binding in actor_bindings:
                    explicit_actor_ids = set(
                        action.candidate_actor_ids
                    ).intersection(binding.semantic_fact_ids)
                    if explicit_actor_ids:
                        explicit_matches[binding.id].update(
                            item
                            for item in explicit_actor_ids
                            if item in semantic_region_ids
                        )
            binding = binding_by_group.get(assignments.get(action_id))
            if binding is not None:
                assigned_binding_ids.add(binding.id)

        if assigned_binding_ids:
            selected = (
                next(iter(assigned_binding_ids))
                if len(assigned_binding_ids) == 1
                else None
            )
            ambiguous = len(assigned_binding_ids) > 1
            applicable = assigned_binding_ids
        elif explicit_matches:
            selected, ambiguous = _most_specific_binding(
                bundle.semantic.regions, explicit_matches
            )
            applicable = set(explicit_matches)
        else:
            selected, ambiguous = _most_specific_binding(
                bundle.semantic.regions, inherited_matches
            )
            applicable = set(inherited_matches)
        source_actor = None
        if selected is None and not ambiguous:
            owners = []
            for region_id in phase.semantic_region_ids:
                ancestors = semantic_region_ancestors(bundle.semantic.regions, region_id)
                matching = [p for p in source_partitions if p.region_id in ancestors]
                owners.append(matching[0] if len(matching) == 1 else None)
            if (owners and all(owner is not None for owner in owners)
                    and len({owner.actor_key for owner in owners}) == 1):
                source_actor = owners[0]
        result.append(
            ProjectedPhaseActor(
                phase.id,
                selected,
                (
                    (source_actor.role if source_actor else "generic")
                    if selected is None
                    else project_actor_role(
                        bundle,
                        next(item for item in actor_bindings if item.id == selected),
                    )
                ),
                ambiguous,
                tuple(sorted(applicable)),
                source_actor.actor_key if source_actor else None,
            )
        )
    return tuple(result)


__all__ = [
    "ProjectedPhaseActor",
    "project_actor_role",
    "project_phase_actor_bindings",
]
