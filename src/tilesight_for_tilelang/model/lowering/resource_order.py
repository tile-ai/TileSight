"""Resource-order postconditions independent of cost values."""

from __future__ import annotations

from collections.abc import Mapping

from tilesight_for_tilelang.contracts.work import (
    ActorAssignment,
    CostBindingDescriptor,
    PipelineReleaseBinding,
    PipelineReleaseRequirement,
    ResourceOrderBinding,
    WorkFamily,
)


class DefaultResourceOrderBinder:
    """Choose a deterministic legal linear extension before any Timing exists."""

    producer_id = "tilelang.default_resource_order_binder"
    producer_version = "1"

    def bind(
        self,
        *,
        topology: object,
        actors: tuple[ActorAssignment, ...],
        cost_bindings: tuple[CostBindingDescriptor, ...],
    ) -> tuple[ResourceOrderBinding, ...]:
        phase_ids = topology.phase_ids
        position = {item: index for index, item in enumerate(phase_ids)}
        edges: set[tuple[str, str]] = {
            (item.source_phase_id, item.target_phase_id)
            for item in topology.dependencies
            if item.iteration_distance == 0
            and item.source_phase_id != item.target_phase_id
        }
        for actor in actors:
            edges.update(zip(actor.sequence, actor.sequence[1:]))
        successors: dict[str, set[str]] = {item: set() for item in phase_ids}
        indegree = {item: 0 for item in phase_ids}
        for source, target in edges:
            if source not in successors or target not in successors:
                raise ValueError("resource-order dependency references a foreign phase")
            if target not in successors[source]:
                successors[source].add(target)
                indegree[target] += 1
        ready = sorted(
            (item for item, degree in indegree.items() if degree == 0),
            key=position.__getitem__,
        )
        order: list[str] = []
        while ready:
            source = ready.pop(0)
            order.append(source)
            for target in sorted(successors[source], key=position.__getitem__):
                indegree[target] -= 1
                if indegree[target] == 0:
                    ready.append(target)
                    ready.sort(key=position.__getitem__)
        if len(order) != len(phase_ids):
            raise ValueError(
                "zero-distance topology and actor sequences contain a cycle"
            )

        users: dict[str, set[str]] = {}
        for binding in cost_bindings:
            for resource in binding.logical_resources:
                users.setdefault(resource, set()).add(binding.phase_id)
        result = tuple(
            ResourceOrderBinding(
                resource=resource,
                phase_ids=tuple(item for item in order if item in users[resource]),
                evidence_ids=(f"evidence.resource_order.{resource}.linear_extension",),
            )
            for resource in sorted(users)
        )
        errors = validate_resource_orders(
            phase_ids=phase_ids,
            cost_bindings=cost_bindings,
            resource_orders=result,
        )
        if errors:
            raise ValueError("; ".join(errors))
        return result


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
    phase_work_families: Mapping[str, WorkFamily],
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
        wrong_family = tuple(
            phase_id
            for phase_id in requirement.candidate_phase_ids
            if phase_work_families.get(phase_id) != requirement.required_work_family
        )
        if wrong_family:
            errors.append(
                f"pipeline {requirement.pipeline_id} candidates lack required "
                f"{requirement.required_work_family} Work proof: {list(wrong_family)}"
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


def validate_pipeline_release_bindings(
    *,
    requirements: tuple[PipelineReleaseRequirement, ...],
    bindings: tuple[PipelineReleaseBinding, ...],
) -> tuple[str, ...]:
    """Assembly postcondition: every deferred frontier has one valid binding."""

    errors: list[str] = []
    requirement_by_id = {item.pipeline_id: item for item in requirements}
    binding_by_id = {item.pipeline_id: item for item in bindings}
    if len(requirement_by_id) != len(requirements):
        errors.append("pipeline release requirements contain duplicate IDs")
    if len(binding_by_id) != len(bindings):
        errors.append("pipeline release bindings contain duplicate IDs")
    missing = sorted(set(requirement_by_id) - set(binding_by_id))
    foreign = sorted(set(binding_by_id) - set(requirement_by_id))
    if missing:
        errors.append(f"pipeline release requirements remain unresolved: {missing}")
    if foreign:
        errors.append(f"pipeline release bindings target unknown pipelines: {foreign}")
    for pipeline_id in sorted(set(requirement_by_id) & set(binding_by_id)):
        requirement = requirement_by_id[pipeline_id]
        binding = binding_by_id[pipeline_id]
        if binding.release_phase_id not in requirement.candidate_phase_ids:
            errors.append(
                f"pipeline {pipeline_id} release is outside its consumer frontier"
            )
    return tuple(errors)


__all__ = [
    "DefaultResourceOrderBinder",
    "resolve_pipeline_releases",
    "validate_pipeline_release_bindings",
    "validate_resource_orders",
]
