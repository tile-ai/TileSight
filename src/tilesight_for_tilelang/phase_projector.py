"""Schema-independent phase semantic-origin projection."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ProjectedPhaseOrigin:
    phase_id: str
    semantic_region_ids: tuple[str, ...]


def action_semantic_regions(bundle: object, action: object) -> tuple[str, ...]:
    """Return the canonical regions owned by an action's typed fact origins.

    ``semantic_region_ids`` is a declaration that is validated against this
    projection.  It is authoritative only for the explicit region-only
    native/opaque action form, where no operation, access, or control fact is
    referenced.
    """

    operation_regions = {
        operation.id: operation.region_id for operation in bundle.semantic.operations
    }
    access_regions: dict[str, list[str]] = {}
    for operation in bundle.semantic.operations:
        for access_id in operation.access_ids:
            access_regions.setdefault(access_id, []).append(operation.region_id)
    control_regions = {
        control.id: control.region_id for control in bundle.semantic.controls
    }
    projected = tuple(
        dict.fromkeys(
            (
                *(
                    operation_regions[item]
                    for item in action.operation_ids
                    if item in operation_regions
                ),
                *(
                    region_id
                    for item in action.access_ids
                    if item in access_regions
                    for region_id in access_regions[item]
                ),
                *(
                    control_regions[item]
                    for item in action.control_ids
                    if item in control_regions
                ),
            )
        )
    )
    has_typed_origins = bool(
        action.operation_ids or action.access_ids or action.control_ids
    )
    return projected if has_typed_origins else tuple(action.semantic_region_ids)


def project_phase_origins(
    bundle: object, phases: tuple[object, ...]
) -> tuple[ProjectedPhaseOrigin, ...]:
    """Bind each resolved phase back to its immutable candidate-action origins."""

    actions = {item.id: item for item in bundle.candidate_actions}
    return tuple(
        ProjectedPhaseOrigin(
            phase.id,
            tuple(
                dict.fromkeys(
                    region_id
                    for action_id in phase.candidate_action_ids
                    if action_id in actions
                    for region_id in action_semantic_regions(
                        bundle, actions[action_id]
                    )
                )
            ),
        )
        for phase in phases
    )


__all__ = [
    "ProjectedPhaseOrigin",
    "action_semantic_regions",
    "project_phase_origins",
]
