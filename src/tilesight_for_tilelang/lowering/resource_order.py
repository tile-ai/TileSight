"""Resource-order postconditions independent of cost values."""

from __future__ import annotations

from .contracts import CostBindingDescriptor, ResourceOrderBinding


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


__all__ = ["validate_resource_orders"]
