"""Schema-independent accepted graph-hint projection contract."""

from __future__ import annotations

from dataclasses import dataclass

from tilesight_for_tilelang.contracts.relations import direct_phase_semantic_ids


@dataclass(frozen=True)
class ProjectedResourceOrder:
    hint_id: str
    resource: str
    phase_ids: tuple[str, ...]
    policy: str


@dataclass(frozen=True)
class HintProjection:
    resource_orders: tuple[ProjectedResourceOrder, ...]
    consumed_periodic_hint_ids: tuple[str, ...]
    unresolved_hint_ids: tuple[str, ...]


def project_graph_hints(
    bundle: object, phases: tuple[object, ...]
) -> HintProjection:
    phase_semantics = {
        phase.id: direct_phase_semantic_ids(bundle, phase) for phase in phases
    }
    resource_orders: list[ProjectedResourceOrder] = []
    consumed_hint_ids: set[str] = set()
    # Periodic hints are consumed by the separately validated periodic
    # annotation projection. Record their presence here for global conservation.
    periodic_targets = {
        item.id for item in bundle.semantic.loops
    } | {item.region_id for item in bundle.semantic.loops}
    for hint in bundle.accepted_hints.hints:
        if hint.kind == "periodic_region" and set(
            hint.target_semantic_fact_ids
        ).intersection(periodic_targets):
            consumed_hint_ids.add(hint.id)
            continue
        if hint.kind != "resource_order":
            continue
        ordered_phase_ids: list[str] = []
        ambiguous = False
        for target_id in hint.ordered_target_ids:
            owners = tuple(
                phase_id
                for phase_id, semantic_ids in phase_semantics.items()
                if target_id in semantic_ids
            )
            if len(owners) != 1:
                ambiguous = True
                continue
            if not ordered_phase_ids or ordered_phase_ids[-1] != owners[0]:
                ordered_phase_ids.append(owners[0])
        if ambiguous or not ordered_phase_ids:
            continue
        resource_orders.append(
            ProjectedResourceOrder(
                hint.id,
                hint.resource,
                tuple(ordered_phase_ids),
                "selected" if hint.policy == "require" else "preferred",
            )
        )
        consumed_hint_ids.add(hint.id)
    unresolved = tuple(
        hint.id
        for hint in bundle.accepted_hints.hints
        if hint.id not in consumed_hint_ids
    )
    periodic = tuple(
        hint.id
        for hint in bundle.accepted_hints.hints
        if hint.kind == "periodic_region" and hint.id in consumed_hint_ids
    )
    return HintProjection(tuple(resource_orders), periodic, unresolved)


__all__ = ["HintProjection", "ProjectedResourceOrder", "project_graph_hints"]
