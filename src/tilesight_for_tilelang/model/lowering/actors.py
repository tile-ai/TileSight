"""Actor-assignment coverage checks for the new lowering path."""

from __future__ import annotations

from collections import defaultdict

from tilesight_for_tilelang.contracts.work import ActorAssignment, InterpretedWork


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


class DefaultModelingActorAssigner:
    """Assign one logical owner to every phase from Work and structural hints."""

    producer_id = "tilelang.default_modeling_actor_assigner"
    producer_version = "1"

    def assign(
        self,
        *,
        topology: object,
        interpreted: tuple[InterpretedWork, ...],
    ) -> tuple[ActorAssignment, ...]:
        operation_family = {
            item.operation_id: item.work.kind
            for item in interpreted
            if item.status == "complete" and item.work is not None
        }
        phase_family: dict[str, str] = {}
        for phase in topology.phases:
            families = {
                operation_family[item]
                for item in phase.operation_ids
                if item in operation_family
            }
            if len(families) != 1:
                raise ValueError(
                    f"phase {phase.phase_id} has incomplete or conflicting Work family"
                )
            phase_family[phase.phase_id] = next(iter(families))

        hint_roles: dict[str, str] = {}
        for descriptor in topology.periodic_descriptors:
            if len(descriptor.source_loop_ids) != len(descriptor.actor_roles):
                if descriptor.actor_roles != ("cta",):
                    raise ValueError(
                        f"descriptor {descriptor.descriptor_id} actor hints are ambiguous"
                    )
                continue
            for hint_id, role in zip(
                descriptor.source_loop_ids, descriptor.actor_roles, strict=True
            ):
                previous = hint_roles.setdefault(hint_id, role)
                if previous != role:
                    raise ValueError(f"actor hint {hint_id} has conflicting roles")

        grouped: dict[str, list[str]] = defaultdict(list)
        hints_by_group: dict[str, set[str]] = defaultdict(set)
        explicit_groups: set[str] = set()
        for phase in topology.phases:
            roles = {
                hint_roles[item] for item in phase.actor_hint_ids if item in hint_roles
            }
            if len(roles) > 1:
                raise ValueError(f"phase {phase.phase_id} belongs to multiple actors")
            if roles:
                key = f"explicit.{next(iter(roles))}"
                explicit_groups.add(key)
                hints_by_group[key].update(phase.actor_hint_ids)
            else:
                key = f"family.{phase_family[phase.phase_id]}"
            grouped[key].append(phase.phase_id)

        family_role = {
            "transfer": "transfer",
            "contraction": "tensor",
            "pointwise": "scalar",
            "reduction": "reduce",
        }
        phase_position = {
            phase_id: index for index, phase_id in enumerate(topology.phase_ids)
        }
        assignments: list[ActorAssignment] = []
        for key in sorted(
            grouped, key=lambda item: min(phase_position[x] for x in grouped[item])
        ):
            phase_ids = tuple(sorted(grouped[key], key=phase_position.__getitem__))
            roles = {family_role[phase_family[item]] for item in phase_ids}
            role = next(iter(roles)) if len(roles) == 1 else "mixed"
            explicit = key in explicit_groups
            actor_name = key.removeprefix("explicit.").removeprefix("family.")
            assignments.append(
                ActorAssignment(
                    actor_id=f"actor.{actor_name}",
                    role=role,
                    phase_ids=phase_ids,
                    sequence=phase_ids,
                    execution_scope="warpgroup" if explicit else "cta",
                    hint_fact_ids=tuple(sorted(hints_by_group[key])),
                )
            )
        errors = validate_actor_assignments(
            phase_ids=topology.phase_ids, assignments=tuple(assignments)
        )
        if errors:
            raise ValueError("; ".join(errors))
        return tuple(assignments)


__all__ = ["DefaultModelingActorAssigner", "validate_actor_assignments"]
