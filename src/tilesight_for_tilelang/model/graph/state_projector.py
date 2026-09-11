"""Schema-independent derived-state projection contract."""

from __future__ import annotations

from dataclasses import dataclass

from tilesight_for_tilelang.contracts.relations import direct_phase_semantic_ids, semantic_region_ancestors


@dataclass(frozen=True)
class ProjectedState:
    evidence_id: str
    semantic_region_id: str
    phase_ids: tuple[str, ...]
    semantic_fact_ids: tuple[str, ...]


@dataclass(frozen=True)
class StateProjection:
    states: tuple[ProjectedState, ...]
    unresolved_evidence_ids: tuple[str, ...]


@dataclass(frozen=True)
class ProjectedSemanticState:
    carry_fact_id: str
    semantic_region_id: str
    phase_ids: tuple[str, ...]
    semantic_fact_ids: tuple[str, ...]


@dataclass(frozen=True)
class ProjectedSemanticCarry:
    carry_fact_id: str
    source_phase_id: str
    target_phase_id: str
    iteration_distance: int


@dataclass(frozen=True)
class SemanticCarryProjection:
    states: tuple[ProjectedSemanticState, ...]
    carries: tuple[ProjectedSemanticCarry, ...]
    unresolved_carry_fact_ids: tuple[str, ...]


def project_semantic_carries(
    bundle: object, phases: tuple[object, ...]
) -> SemanticCarryProjection:
    """Project typed semantic carries into their canonical state and edge sets."""

    phase_facts = {
        item.id: direct_phase_semantic_ids(bundle, item) for item in phases
    }
    phase_by_id = {item.id: item for item in phases}
    loops = {item.id: item for item in bundle.semantic.loops}
    states: list[ProjectedSemanticState] = []
    carries: list[ProjectedSemanticCarry] = []
    unresolved: list[str] = []
    for semantic_carry in bundle.semantic.carries:
        loop = loops.get(semantic_carry.loop_id)
        if loop is None:
            unresolved.append(semantic_carry.id)
            continue

        def phase_is_inside_loop(
            phase_id: str, loop_region_id: str = loop.region_id
        ) -> bool:
            phase = phase_by_id.get(phase_id)
            return phase is not None and any(
                loop_region_id
                in semantic_region_ancestors(
                    bundle.semantic.regions, phase_region_id
                )
                for phase_region_id in phase.semantic_region_ids
            )

        source_owners = {
            access_id: tuple(
                phase_id
                for phase_id, facts in phase_facts.items()
                if access_id in facts
                and phase_is_inside_loop(phase_id)
                and (
                    semantic_carry.source_control_id is None
                    or semantic_carry.source_control_id in facts
                )
            )
            for access_id in semantic_carry.source_write_access_ids
        }
        target_owners = {
            access_id: tuple(
                phase_id
                for phase_id, facts in phase_facts.items()
                if access_id in facts
                and phase_is_inside_loop(phase_id)
                and (
                    semantic_carry.target_control_id is None
                    or semantic_carry.target_control_id in facts
                )
            )
            for access_id in semantic_carry.target_read_access_ids
        }
        if any(not owners for owners in source_owners.values()) or any(
            not owners for owners in target_owners.values()
        ):
            unresolved.append(semantic_carry.id)
            continue
        source_phases = tuple(
            dict.fromkeys(
                phase_id
                for owners in source_owners.values()
                for phase_id in owners
            )
        )
        target_phases = tuple(
            dict.fromkeys(
                phase_id
                for owners in target_owners.values()
                for phase_id in owners
            )
        )
        states.append(
            ProjectedSemanticState(
                semantic_carry.id,
                loop.region_id,
                tuple(dict.fromkeys((*source_phases, *target_phases))),
                semantic_carry.state_access_ids,
            )
        )
        carries.extend(
            ProjectedSemanticCarry(
                semantic_carry.id,
                source_phase_id,
                target_phase_id,
                semantic_carry.iteration_distance,
            )
            for source_phase_id in source_phases
            for target_phase_id in target_phases
        )
    return SemanticCarryProjection(
        tuple(states),
        tuple(carries),
        tuple(unresolved),
    )


def project_derived_states(
    bundle: object, phases: tuple[object, ...]
) -> StateProjection:
    phase_facts = {
        phase.id: direct_phase_semantic_ids(bundle, phase) for phase in phases
    }
    regions = {item.id: item for item in bundle.semantic.regions}
    loops = {item.id: item for item in bundle.semantic.loops}
    phase_by_id = {item.id: item for item in phases}
    states: list[ProjectedState] = []
    unresolved: list[str] = []
    for evidence in bundle.derived_evidence:
        payload = evidence.payload
        if getattr(payload, "kind", None) != "state":
            continue
        if payload.status != "exact":
            unresolved.append(evidence.id)
            continue
        owners_by_access = {
            access_id: tuple(
                phase_id
                for phase_id, facts in phase_facts.items()
                if access_id in facts
            )
            for access_id in payload.state_access_ids
        }
        if any(not owners for owners in owners_by_access.values()):
            unresolved.append(evidence.id)
            continue
        phase_ids = tuple(
            dict.fromkeys(
                phase_id
                for owners in owners_by_access.values()
                for phase_id in owners
            )
        )
        semantic_region_id = bundle.semantic.root_region_id
        if payload.semantic_loop_ids:
            semantic_loops = tuple(
                loops.get(loop_id) for loop_id in payload.semantic_loop_ids
            )
            if any(item is None for item in semantic_loops):
                unresolved.append(evidence.id)
                continue
            loop_regions = tuple(item.region_id for item in semantic_loops)
            candidates = tuple(
                region_id
                for region_id in loop_regions
                if all(
                    any(
                        region_id
                        in semantic_region_ancestors(regions.values(), phase_region)
                        for phase_region in phase_by_id[phase_id].semantic_region_ids
                    )
                    for phase_id in phase_ids
                )
            )
            if not candidates:
                unresolved.append(evidence.id)
                continue
            semantic_region_id = max(
                candidates,
                key=lambda item: len(
                    semantic_region_ancestors(regions.values(), item)
                ),
            )
        states.append(
            ProjectedState(
                evidence.id,
                semantic_region_id,
                phase_ids,
                payload.state_access_ids,
            )
        )
    return StateProjection(tuple(states), tuple(dict.fromkeys(unresolved)))


__all__ = [
    "ProjectedSemanticCarry",
    "ProjectedSemanticState",
    "ProjectedState",
    "SemanticCarryProjection",
    "StateProjection",
    "project_derived_states",
    "project_semantic_carries",
]
