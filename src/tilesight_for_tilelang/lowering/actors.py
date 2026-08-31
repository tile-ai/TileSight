"""Actor-assignment coverage checks for the new lowering path."""

from __future__ import annotations

from .contracts import ActorAssignment


def validate_actor_assignments(
    *, phase_ids: tuple[str, ...], assignments: tuple[ActorAssignment, ...]
) -> tuple[str, ...]:
    errors: list[str] = []
    known = set(phase_ids)
    owners: dict[str, list[str]] = {}
    for assignment in assignments:
        for phase_id in assignment.phase_ids:
            owners.setdefault(phase_id, []).append(assignment.actor_id)
    missing = sorted(known - set(owners))
    foreign = sorted(set(owners) - known)
    multiple = {key: value for key, value in owners.items() if len(value) != 1}
    if missing:
        errors.append(f"phases lack actor assignment: {missing}")
    if foreign:
        errors.append(f"actor assignments cite foreign phases: {foreign}")
    if multiple:
        errors.append(f"phases have multiple modeling actors: {multiple}")
    return tuple(errors)


__all__ = ["validate_actor_assignments"]
