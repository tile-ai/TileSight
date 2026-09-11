"""Schema-independent execution-region ownership projection."""

from __future__ import annotations

from dataclasses import dataclass

from tilesight_for_tilelang.model.graph.phase_projector import project_phase_origins
from tilesight_for_tilelang.contracts.relations import semantic_region_ancestors


@dataclass(frozen=True)
class ProjectedRegionOwnership:
    semantic_region_id: str | None
    phase_ids: tuple[str, ...]
    physical_group_ids: tuple[str, ...]


def phase_region_owner(bundle: object, phase: object) -> str | None:
    """Return the canonical semantic owner, or ``None`` for physical-only work."""

    region_ids = next(
        item.semantic_region_ids
        for item in project_phase_origins(bundle, (phase,))
    )
    if not region_ids:
        return None
    ancestor_paths = tuple(
        semantic_region_ancestors(bundle.semantic.regions, item)
        for item in region_ids
    )
    common = set(ancestor_paths[0]).intersection(*ancestor_paths[1:])
    lca = next(
        (item for item in ancestor_paths[0] if item in common),
        bundle.semantic.root_region_id,
    )
    loop_regions = {item.region_id for item in bundle.semantic.loops}
    for ancestor in semantic_region_ancestors(bundle.semantic.regions, lca):
        if ancestor in common and ancestor in loop_regions:
            return ancestor
    return lca


def project_execution_region_ownership(
    bundle: object, phases: tuple[object, ...]
) -> tuple[ProjectedRegionOwnership, ...]:
    """Partition every phase into one canonical semantic/physical-only region."""

    owners = {phase.id: phase_region_owner(bundle, phase) for phase in phases}
    result: list[ProjectedRegionOwnership] = []
    for semantic_region in bundle.semantic.regions:
        owned = tuple(
            phase for phase in phases if owners[phase.id] == semantic_region.id
        )
        physical = tuple(
            dict.fromkeys(
                group_id
                for phase in owned
                for group_id in phase.physical_group_ids
            )
        )
        result.append(
            ProjectedRegionOwnership(
                semantic_region.id,
                tuple(phase.id for phase in owned),
                physical,
            )
        )
    for phase in phases:
        if owners[phase.id] is None:
            result.append(
                ProjectedRegionOwnership(
                    None,
                    (phase.id,),
                    tuple(phase.physical_group_ids),
                )
            )
    return tuple(result)


__all__ = [
    "ProjectedRegionOwnership",
    "phase_region_owner",
    "project_execution_region_ownership",
]
