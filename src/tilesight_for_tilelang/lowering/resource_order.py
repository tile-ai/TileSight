"""Resource-order postconditions independent of cost values."""

from __future__ import annotations

from .contracts import (
    CostBindingDescriptor,
    PipelineReleaseBinding,
    PipelineReleaseRequirement,
    ResourceOrderBinding,
)


def validate_resource_orders(
    *,
    phase_ids: tuple[str, ...],
    cost_bindings: tuple[CostBindingDescriptor, ...],
    resource_orders: tuple[ResourceOrderBinding, ...],
) -> tuple[str, ...]:
    """Require one total sequence for every declared logical resource.

    The check is deliberately phase/resource-only.  Timing is not accepted and
    therefore cannot feed back into phase partitioning or actor assignment.
    """

    errors: list[str] = []
    known_phases = set(phase_ids)
    if len(phase_ids) != len(known_phases):
        errors.append("phase_ids contain duplicates")
    binding_by_phase = {item.phase_id: item for item in cost_bindings}
    if len(binding_by_phase) != len(cost_bindings):
        errors.append("multiple component bindings target one phase")
    missing_bindings = sorted(known_phases - set(binding_by_phase))
    foreign_bindings = sorted(set(binding_by_phase) - known_phases)
    if missing_bindings:
        errors.append(f"phases lack component bindings: {missing_bindings}")
    if foreign_bindings:
        errors.append(f"component bindings cite foreign phases: {foreign_bindings}")

    expected: dict[str, set[str]] = {}
    for binding in cost_bindings:
        for resource in binding.logical_resources:
            expected.setdefault(resource, set()).add(binding.phase_id)
    observed: dict[str, ResourceOrderBinding] = {}
    for order in resource_orders:
        if order.resource in observed:
            errors.append(f"duplicate resource sequence: {order.resource}")
        observed[order.resource] = order
    if set(expected) != set(observed):
        errors.append(
            "resource sequence set differs from component declarations: "
            f"missing={sorted(set(expected) - set(observed))}, "
            f"extra={sorted(set(observed) - set(expected))}"
        )
    for resource in sorted(set(expected) & set(observed)):
        sequence = observed[resource].phase_ids
        if set(sequence) != expected[resource] or len(sequence) != len(
            expected[resource]
        ):
            errors.append(
                f"resource {resource} does not cover each declared phase exactly once"
            )
    return tuple(errors)


def resolve_pipeline_releases(
    *,
    requirements: tuple[PipelineReleaseRequirement, ...],
    cost_bindings: tuple[CostBindingDescriptor, ...],
    resource_orders: tuple[ResourceOrderBinding, ...],
) -> tuple[tuple[PipelineReleaseBinding, ...], tuple[str, ...]]:
    """Resolve multi-consumer frontiers to official single release events.

    Resolution uses only component-declared resources and their total sequences;
    it never falls back to source or phase lexical order. All common resources
    must agree on the same last candidate, otherwise assembly remains blocked.
    """

    bindings_by_phase = {item.phase_id: item for item in cost_bindings}
    orders_by_resource = {item.resource: item for item in resource_orders}
    resolved: list[PipelineReleaseBinding] = []
    errors: list[str] = []
    seen: set[str] = set()
    for requirement in requirements:
        if requirement.pipeline_id in seen:
            errors.append(
                f"duplicate pipeline release requirement: {requirement.pipeline_id}"
            )
            continue
        seen.add(requirement.pipeline_id)
        missing = tuple(
            phase_id
            for phase_id in requirement.candidate_phase_ids
            if phase_id not in bindings_by_phase
        )
        if missing:
            errors.append(
                f"pipeline {requirement.pipeline_id} candidates lack component "
                f"bindings: {list(missing)}"
            )
            continue
        common_resources = set(
            bindings_by_phase[requirement.candidate_phase_ids[0]].logical_resources
        )
        for phase_id in requirement.candidate_phase_ids[1:]:
            common_resources.intersection_update(
                bindings_by_phase[phase_id].logical_resources
            )
        ordered_resources = tuple(
            sorted(common_resources.intersection(orders_by_resource))
        )
        if not ordered_resources:
            errors.append(
                f"pipeline {requirement.pipeline_id} has no common ordered resource"
            )
            continue
        last_candidates: dict[str, str] = {}
        candidate_set = set(requirement.candidate_phase_ids)
        for resource in ordered_resources:
            sequence = orders_by_resource[resource].phase_ids
            present = tuple(item for item in sequence if item in candidate_set)
            if set(present) != candidate_set or len(present) != len(candidate_set):
                errors.append(
                    f"pipeline {requirement.pipeline_id} resource {resource} does not "
                    "order every release candidate exactly once"
                )
                break
            last_candidates[resource] = present[-1]
        else:
            selected = set(last_candidates.values())
            if len(selected) != 1:
                errors.append(
                    f"pipeline {requirement.pipeline_id} common resources disagree "
                    "on the last consumer"
                )
                continue
            evidence_ids = tuple(
                dict.fromkeys(
                    (
                        *requirement.evidence_ids,
                        *(
                            evidence_id
                            for resource in ordered_resources
                            for evidence_id in orders_by_resource[resource].evidence_ids
                        ),
                    )
                )
            )
            resolved.append(
                PipelineReleaseBinding(
                    pipeline_id=requirement.pipeline_id,
                    release_phase_id=next(iter(selected)),
                    ordering_resources=ordered_resources,
                    evidence_ids=evidence_ids,
                )
            )
    return tuple(resolved), tuple(errors)


__all__ = ["resolve_pipeline_releases", "validate_resource_orders"]
