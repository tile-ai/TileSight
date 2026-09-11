"""Contract-owned, schema-independent dependency projection.

This module uses structural protocols only. It does not import vNext schema or
the schedule resolver, so both layers can consume one deterministic proof.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass

from tilesight_for_tilelang.model.graph.access_relations import AccessRelationIndex, AccessUseIndex

from tilesight_for_tilelang.model.graph.partition import infer_warp_specialized_partitions
from tilesight_for_tilelang.contracts.core import Diagnostic
from tilesight_for_tilelang.contracts.relations import (
    direct_phase_semantic_ids,
    semantic_region_ancestors,
    semantic_region_precedes,
    semantic_region_preorder,
)
from tilesight_for_tilelang.model.queries.semantics import SourceSemanticIndex


@dataclass(frozen=True)
class ProjectedDependency:
    source_phase_id: str
    target_phase_id: str
    kind: str
    evidence_ids: tuple[str, ...]
    iteration_distance: int = 0


@dataclass(frozen=True)
class DependencyProjection:
    dependencies: tuple[ProjectedDependency, ...]
    diagnostics: tuple[Diagnostic, ...]
    consumed_internal_evidence_ids: tuple[str, ...]
    unresolved_evidence_ids: tuple[str, ...]


@dataclass(frozen=True)
class ProjectedPipelineBuffer:
    semantic_buffer_ids: tuple[str, ...]
    producer_phase_ids: tuple[str, ...]
    consumer_phase_ids: tuple[str, ...]
    capacity: int | str | None
    evidence_ids: tuple[str, ...]


def _diagnostic(code: str, message: str, **details: object) -> Diagnostic:
    return Diagnostic(
        code,
        "warning",
        message,
        details=details,
        category="unsupported",
        stage="schedule_resolution",
        boundary="adapter.schedule_resolver",
    )


def project_dependencies(
    bundle: object,
    phases: tuple[object, ...],
) -> DependencyProjection:
    phase_facts = {item.id: direct_phase_semantic_ids(bundle, item) for item in phases}
    action_phases: dict[str, tuple[str, ...]] = {
        action.id: tuple(
            phase.id for phase in phases if action.id in phase.candidate_action_ids
        )
        for action in bundle.candidate_actions
    }
    accesses = {item.id: item for item in bundle.semantic.accesses}
    source_region_order = semantic_region_preorder(
        bundle.semantic.regions, bundle.semantic.root_region_id
    )
    action_order = {
        action.id: index for index, action in enumerate(bundle.candidate_actions)
    }
    phase_actors = {phase.id: phase.actor_id for phase in phases}
    warp_partitions = infer_warp_specialized_partitions(bundle.semantic)
    action_warp_partitions = {
        action.id: {
            partition.actor_key
            for partition in warp_partitions
            if any(
                partition.region_id
                in semantic_region_ancestors(bundle.semantic.regions, region_id)
                for region_id in action.semantic_region_ids
            )
        }
        for action in bundle.candidate_actions
    }
    action_actors = {
        action_id: (
            {
                phase_actors[phase_id]
                for phase_id in phase_ids
                if phase_id in phase_actors
                and phase_actors[phase_id] != "actor:generic"
            }
            or action_warp_partitions.get(action_id, set())
            or {"actor:generic"}
        )
        for action_id, phase_ids in action_phases.items()
    }
    semantic_index = SourceSemanticIndex(bundle.semantic)
    thread_axis_names = {
        axis.name
        for axis in bundle.semantic.axes
        if axis.kind == "thread_binding"
        and (axis.binding_tag or "").startswith("threadIdx")
    }
    accumulator: dict[tuple[str, str, str, int], list[str]] = defaultdict(list)
    diagnostics: list[Diagnostic] = []
    unresolved_typed_evidence_ids: list[str] = []
    consumed_internal_typed_evidence_ids: list[str] = []

    def regions_mutually_exclusive(left_region_id: str, right_region_id: str) -> bool:
        return any(
            control.true_region_id is not None
            and control.false_region_id is not None
            and (
                control.true_region_id
                in semantic_region_ancestors(bundle.semantic.regions, left_region_id)
                and control.false_region_id
                in semantic_region_ancestors(bundle.semantic.regions, right_region_id)
                or control.false_region_id
                in semantic_region_ancestors(bundle.semantic.regions, left_region_id)
                and control.true_region_id
                in semantic_region_ancestors(bundle.semantic.regions, right_region_id)
            )
            for control in bundle.semantic.controls
            if control.kind == "conditional_branch"
            and not set(
                semantic_index.expression_dependencies(
                    control.condition_expr_id
                ).variable_names
            ).intersection(thread_axis_names)
        )

    def add(
        source_phase_id: str,
        target_phase_id: str,
        kind: str,
        distance: int,
        evidence_ids: Iterable[str],
    ) -> None:
        if source_phase_id == target_phase_id and kind != "loop_carried":
            return
        key = (source_phase_id, target_phase_id, kind, distance)
        for evidence_id in evidence_ids:
            if evidence_id not in accumulator[key]:
                accumulator[key].append(evidence_id)

    def add_typed_dependency(
        evidence_id: str,
        source_phase_ids: tuple[str, ...],
        target_phase_ids: tuple[str, ...],
        kind: str,
        iteration_distance: int,
    ) -> None:
        """Project one typed relation without losing split/fused semantics."""

        if not source_phase_ids or not target_phase_ids:
            unresolved_typed_evidence_ids.append(evidence_id)
            diagnostics.append(
                _diagnostic(
                    "VNEXT_TYPED_DEPENDENCY_UNRESOLVED",
                    "typed dependency endpoints do not map to one representable phase edge",
                    evidence_id=evidence_id,
                    source_phase_ids=source_phase_ids,
                    target_phase_ids=target_phase_ids,
                    dependency_kind=kind,
                    iteration_distance=iteration_distance,
                )
            )
            return
        external_pairs = tuple(
            (source_phase_id, target_phase_id)
            for source_phase_id in source_phase_ids
            for target_phase_id in target_phase_ids
            if source_phase_id != target_phase_id or kind == "loop_carried"
        )
        if not external_pairs:
            consumed_internal_typed_evidence_ids.append(evidence_id)
            return
        for source_phase_id, target_phase_id in external_pairs:
            add(
                source_phase_id,
                target_phase_id,
                kind,
                iteration_distance,
                (evidence_id,),
            )

    direct_phase_facts = {
        item.id: direct_phase_semantic_ids(bundle, item) for item in phases
    }

    def endpoint_owners(fact_ids: tuple[str, ...]) -> tuple[str, ...]:
        """Ownership comes only from phase origins, never shared context."""

        return tuple(
            phase_id
            for phase_id, facts in direct_phase_facts.items()
            if set(fact_ids).issubset(facts)
        )

    # Typed explicit and derived dependencies have priority over conservative
    # access analysis and retain their declared iteration distance. Every typed
    # record is conserved as either one resolved edge or explicit unresolved
    # evidence; none may disappear during phase projection.
    for dependency in bundle.semantic.explicit_dependencies:
        sources = endpoint_owners((dependency.source_fact_id,))
        targets = endpoint_owners((dependency.target_fact_id,))
        add_typed_dependency(
            dependency.id,
            sources,
            targets,
            dependency.kind,
            dependency.iteration_distance,
        )
    for evidence in bundle.derived_evidence:
        payload = evidence.payload
        if getattr(payload, "kind", None) != "dependency":
            continue
        if payload.status != "exact":
            unresolved_typed_evidence_ids.append(evidence.id)
            diagnostics.append(
                _diagnostic(
                    "VNEXT_TYPED_DEPENDENCY_EVIDENCE_INCOMPLETE",
                    "non-exact derived dependency cannot prove a schedule edge",
                    evidence_id=evidence.id,
                    evidence_status=payload.status,
                )
            )
            continue
        sources = endpoint_owners(payload.source_fact_ids)
        targets = endpoint_owners(payload.target_fact_ids)
        add_typed_dependency(
            evidence.id,
            sources,
            targets,
            payload.dependency_kind,
            payload.iteration_distance,
        )

    # Conservative imperative dataflow. Each access is ordered by its owning
    # semantic region; a multi-region action cannot lend its earliest position
    # to later accesses.
    uses = AccessUseIndex(bundle.semantic)
    access_regions = {a.id: set(uses.regions(a.id)) for a in bundle.semantic.accesses}
    relations = AccessRelationIndex(bundle.semantic, uses)
    by_buffer: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    for action in bundle.candidate_actions:
        for access_id in action.access_ids:
            access = accesses.get(access_id)
            if access is not None:
                by_buffer[access.buffer_id].append(
                    (action.id, access.id, access.access_kind)
                )

    read_modes = {"read", "read_write", "atomic"}
    write_modes = {"write", "read_write", "atomic"}
    unresolved_hazards: set[tuple[str, str, str]] = set()

    def event_precedes(left: tuple[str, str, str], right: tuple[str, str, str]) -> bool:
        left_actors = action_actors.get(left[0], set())
        right_actors = action_actors.get(right[0], set())
        if (
            len(left_actors) != 1
            or len(right_actors) != 1
            or (
                left_actors != right_actors
                and "actor:generic" not in left_actors | right_actors
            )
        ):
            return False
        # An all-thread prologue/epilogue can precede/follow a partition in the
        # semantic sequence. Distinct specialized partitions cannot use it.
        left_regions = access_regions.get(left[1], set())
        right_regions = access_regions.get(right[1], set())
        if len(left_regions) == 1 and len(right_regions) == 1:
            left_region = next(iter(left_regions))
            right_region = next(iter(right_regions))
            if semantic_region_precedes(
                bundle.semantic.regions, left_region, right_region
            ):
                return True
            # The semantic region tree preserves TIR statement order.  The
            # strict LCA proof above handles ordinary sibling sequences;
            # preorder closes same-region and nested statement cases without
            # consulting generated code.  Mutually exclusive branches are
            # removed by the caller before this order is used.
            left_ancestors = semantic_region_ancestors(
                bundle.semantic.regions, left_region
            )
            right_ancestors = semantic_region_ancestors(
                bundle.semantic.regions, right_region
            )
            if left_region in right_ancestors or right_region in left_ancestors:
                left_index = source_region_order.get(left_region)
                right_index = source_region_order.get(right_region)
                if (
                    left_index is not None
                    and right_index is not None
                    and left_index != right_index
                ):
                    return left_index < right_index
            return False
        # A lexical action fallback is valid only inside one proved actor.
        # Cross-actor source order is not an execution-order fact.
        left_actors = action_actors.get(left[0], set())
        right_actors = action_actors.get(right[0], set())
        if len(left_actors) != 1 or left_actors != right_actors:
            return False
        return action_order.get(left[0], 10**9) < action_order.get(right[0], 10**9)

    def events_mutually_exclusive(
        left: tuple[str, str, str], right: tuple[str, str, str]
    ) -> bool:
        left_regions = access_regions.get(left[1], set())
        right_regions = access_regions.get(right[1], set())
        return len(left_regions) == len(right_regions) == 1 and all(
            regions_mutually_exclusive(left_region, right_region)
            for left_region in left_regions
            for right_region in right_regions
        )

    def add_access_hazard(
        first: tuple[str, str, str],
        second: tuple[str, str, str],
        kind: str,
    ) -> None:
        first_action, first_access, _ = first
        second_action, second_access, _ = second
        for source_phase_id in action_phases.get(first_action, ()):
            for target_phase_id in action_phases.get(second_action, ()):
                add(
                    source_phase_id,
                    target_phase_id,
                    kind,
                    0,
                    (first_access, second_access),
                )

    semantic_buffers = {item.id: item for item in bundle.semantic.buffers}
    for buffer_id, entries in by_buffer.items():
        for index, left in enumerate(entries):
            for right in entries[index + 1 :]:
                left_action, _, left_mode = left
                right_action, _, right_mode = right
                if left_action == right_action or events_mutually_exclusive(
                    left, right
                ) or relations.compare(left[1], right[1]).relation == "disjoint":
                    continue
                if left_mode not in write_modes and right_mode not in write_modes:
                    continue
                left_actors = action_actors.get(left_action, set())
                right_actors = action_actors.get(right_action, set())
                cross_actor = (
                    len(left_actors) == len(right_actors) == 1
                    and left_actors != right_actors
                )
                buffer = semantic_buffers.get(buffer_id)
                if (
                    cross_actor
                    and buffer is not None
                    and buffer.scope in {"shared", "dynamic_shared", "tensor_memory"}
                ):
                    if left_mode in write_modes and right_mode in read_modes:
                        add_access_hazard(left, right, "read_after_write")
                        continue
                    if right_mode in write_modes and left_mode in read_modes:
                        add_access_hazard(right, left, "read_after_write")
                        continue
                if not event_precedes(left, right) and not event_precedes(right, left):
                    unresolved_hazards.add((buffer_id, left_action, right_action))

        # Compute a minimal dependency frontier in the proven partial order.
        # Earlier writers hidden by a later writer are transitive and omitted;
        # WAR readers remain live only until the next proven write.
        for target in entries:
            preceding = [
                source
                for source in entries
                if source != target
                and not events_mutually_exclusive(source, target)
                and relations.compare(source[1], target[1]).relation != "disjoint"
                and event_precedes(source, target)
            ]
            preceding_writers = [
                source for source in preceding if source[2] in write_modes
            ]
            frontier_writers = [
                source
                for source in preceding_writers
                if not any(
                    other != source
                    and relations.compare(other[1], source[1]).left_covers_right
                    and event_precedes(source, other)
                    and event_precedes(other, target)
                    for other in preceding_writers
                )
            ]
            if target[2] in read_modes:
                for writer in frontier_writers:
                    add_access_hazard(writer, target, "read_after_write")
            if target[2] in write_modes:
                for writer in frontier_writers:
                    add_access_hazard(writer, target, "write_after_write")
                for reader in (
                    source for source in preceding if source[2] in read_modes
                ):
                    if any(
                        event_precedes(reader, writer)
                        and relations.compare(writer[1], reader[1]).left_covers_right
                        and event_precedes(writer, target)
                        for writer in preceding_writers
                    ):
                        continue
                    add_access_hazard(reader, target, "write_after_read")
    if unresolved_hazards:
        diagnostics.append(
            _diagnostic(
                "VNEXT_ACCESS_ORDER_UNRESOLVED",
                "same-buffer hazard lacks a provable semantic execution order",
                hazards=tuple(sorted(unresolved_hazards)),
            )
        )

    controls = {item.id: item for item in bundle.semantic.controls}
    control_phases = {
        control_id: tuple(
            phase_id for phase_id, facts in phase_facts.items() if control_id in facts
        )
        for control_id in controls
    }
    for control in controls.values():
        for paired_id in control.paired_control_ids:
            if paired_id not in controls:
                continue
            for left in control_phases.get(control.id, ()):
                for right in control_phases.get(paired_id, ()):
                    paired_control = controls[paired_id]
                    control_first = semantic_region_precedes(
                        bundle.semantic.regions,
                        control.region_id,
                        paired_control.region_id,
                    )
                    paired_first = semantic_region_precedes(
                        bundle.semantic.regions,
                        paired_control.region_id,
                        control.region_id,
                    )
                    if not control_first and not paired_first:
                        continue
                    source_phase_id, target_phase_id = (
                        (left, right) if control_first else (right, left)
                    )
                    kind = (
                        "barrier"
                        if control.kind in {"barrier", "sync"}
                        else "token"
                        if control.kind in {"commit", "wait", "token"}
                        else "control"
                    )
                    add(
                        source_phase_id,
                        target_phase_id,
                        kind,
                        0,
                        (control.id, paired_id),
                    )

    overlay = bundle.physical_overlay
    if overlay is not None:
        physical_owner = {
            group_id: phase.id
            for phase in phases
            for group_id in phase.physical_group_ids
        }
        physical_controls = {item.id: item for item in overlay.control_groups}
        kind_map = {
            "barrier": "barrier",
            "sync": "barrier",
            "token": "token",
            "commit": "token",
            "wait": "token",
            "fence": "control",
            "branch": "control",
            "loop": "control",
        }
        for control in physical_controls.values():
            source_phase_id = physical_owner.get(control.id)
            if source_phase_id is None:
                continue
            for paired_id in control.paired_group_ids:
                target_phase_id = physical_owner.get(paired_id)
                if target_phase_id is not None:
                    add(
                        source_phase_id,
                        target_phase_id,
                        kind_map[control.kind],
                        0,
                        (control.id,),
                    )

    # Phase compression can expose a zero-distance cycle even when every
    # access pair has a locally valid region order (for example one action
    # spans statements on both sides of another action). Such access-only
    # relations are not representable at this phase granularity, so preserve
    # them as unresolved instead of emitting a non-DAG schedule.
    def cyclic_zero_distance_components() -> list[set[str]]:
        adjacency: dict[str, set[str]] = defaultdict(set)
        for source_id, target_id, _kind, distance in accumulator:
            if distance == 0:
                adjacency[source_id].add(target_id)
                adjacency.setdefault(target_id, set())

        index = 0
        indices: dict[str, int] = {}
        lowlinks: dict[str, int] = {}
        stack: list[str] = []
        on_stack: set[str] = set()
        cyclic_components: list[set[str]] = []

        def strong_connect(node: str) -> None:
            nonlocal index
            indices[node] = lowlinks[node] = index
            index += 1
            stack.append(node)
            on_stack.add(node)
            for target in adjacency[node]:
                if target not in indices:
                    strong_connect(target)
                    lowlinks[node] = min(lowlinks[node], lowlinks[target])
                elif target in on_stack:
                    lowlinks[node] = min(lowlinks[node], indices[target])
            if lowlinks[node] != indices[node]:
                return
            component: set[str] = set()
            while stack:
                member = stack.pop()
                on_stack.remove(member)
                component.add(member)
                if member == node:
                    break
            if len(component) > 1 or any(
                member in adjacency[member] for member in component
            ):
                cyclic_components.append(component)

        for phase_id in tuple(adjacency):
            if phase_id not in indices:
                strong_connect(phase_id)
        return cyclic_components

    typed_dependency_ids = {
        *(item.id for item in bundle.semantic.explicit_dependencies),
        *(
            item.id
            for item in bundle.derived_evidence
            if getattr(item.payload, "kind", None) == "dependency"
        ),
    }
    access_ids = set(accesses)
    while cyclic_components := cyclic_zero_distance_components():
        cycle_keys = tuple(
            key
            for component in cyclic_components
            for key in tuple(accumulator)
            if key[3] == 0 and key[0] in component and key[1] in component
        )
        typed_cycle_evidence_ids = tuple(
            dict.fromkeys(
                evidence_id
                for key in cycle_keys
                for evidence_id in accumulator[key]
                if evidence_id in typed_dependency_ids
            )
        )
        if typed_cycle_evidence_ids:
            conflicting_typed_ids = set(typed_cycle_evidence_ids)
            # One typed fact is atomic even when split projection emitted more
            # than one edge. If any projected edge conflicts with the chosen
            # phase partition, retract all of that fact's edges.
            for key, evidence_ids in tuple(accumulator.items()):
                retained = [
                    item for item in evidence_ids if item not in conflicting_typed_ids
                ]
                if retained:
                    accumulator[key] = retained
                else:
                    del accumulator[key]
            unresolved_typed_evidence_ids.extend(typed_cycle_evidence_ids)
            diagnostics.append(
                _diagnostic(
                    "VNEXT_TYPED_DEPENDENCY_CYCLE_UNRESOLVED",
                    "typed dependencies form a cycle after phase compression",
                    dependency_evidence_ids=typed_cycle_evidence_ids,
                    conflicting_edges=tuple(sorted(cycle_keys)),
                )
            )
            continue

        # No typed fact is sacrificed here. Remaining cyclic edges are
        # resolver-derived relations; their source facts stay in the bundle and
        # the diagnostic records why this phase granularity cannot express them.
        access_only = all(
            accumulator[key] and set(accumulator[key]).issubset(access_ids)
            for key in cycle_keys
        )
        for key in cycle_keys:
            del accumulator[key]
        diagnostics.append(
            _diagnostic(
                (
                    "VNEXT_ZERO_DISTANCE_ACCESS_CYCLE_UNRESOLVED"
                    if access_only
                    else "VNEXT_ZERO_DISTANCE_INFERRED_CYCLE_UNRESOLVED"
                ),
                "inferred relations form a cycle after phase compression",
                removed_edges=tuple(sorted(cycle_keys)),
            )
        )
    return DependencyProjection(
        tuple(
            ProjectedDependency(
                key[0],
                key[1],
                key[2],
                tuple(evidence_ids),
                key[3],
            )
            for key, evidence_ids in sorted(accumulator.items())
        ),
        tuple(diagnostics),
        tuple(dict.fromkeys(consumed_internal_typed_evidence_ids)),
        tuple(dict.fromkeys(unresolved_typed_evidence_ids)),
    )


def project_pipeline_buffers(
    bundle: object,
    phases: tuple[object, ...],
    dependencies: tuple[object, ...],
) -> tuple[ProjectedPipelineBuffer, ...]:
    """Project inter-phase shared/tensor-memory RAW relations into buffers."""

    accesses = {item.id: item for item in bundle.semantic.accesses}
    buffers = {
        item.id: item
        for item in bundle.semantic.buffers
        if item.scope in {"shared", "dynamic_shared", "tensor_memory"}
    }
    phase_facts = {item.id: direct_phase_semantic_ids(bundle, item) for item in phases}
    result: list[ProjectedPipelineBuffer] = []
    for buffer_id in buffers:
        producer_ids: list[str] = []
        consumer_ids: list[str] = []
        evidence_ids: list[str] = []
        for dependency in dependencies:
            if dependency.kind != "read_after_write":
                continue
            source_accesses = tuple(
                access
                for access in accesses.values()
                if access.id in phase_facts.get(dependency.source_phase_id, ())
                and access.buffer_id == buffer_id
                and access.access_kind in {"write", "read_write", "atomic"}
            )
            target_accesses = tuple(
                access
                for access in accesses.values()
                if access.id in phase_facts.get(dependency.target_phase_id, ())
                and access.buffer_id == buffer_id
                and access.access_kind in {"read", "read_write", "atomic"}
            )
            if not source_accesses or not target_accesses:
                continue
            producer_ids.append(dependency.source_phase_id)
            consumer_ids.append(dependency.target_phase_id)
            evidence_ids.extend(item.id for item in source_accesses)
            evidence_ids.extend(item.id for item in target_accesses)
        producer_ids = list(dict.fromkeys(producer_ids))
        consumer_ids = list(dict.fromkeys(consumer_ids))
        if (
            not producer_ids
            or not consumer_ids
            or set(producer_ids) == set(consumer_ids)
        ):
            continue
        result.append(
            ProjectedPipelineBuffer(
                (buffer_id,),
                tuple(producer_ids),
                tuple(consumer_ids),
                None,
                tuple(dict.fromkeys(evidence_ids)),
            )
        )
    return tuple(result)


__all__ = [
    "DependencyProjection",
    "ProjectedDependency",
    "ProjectedPipelineBuffer",
    "project_dependencies",
    "project_pipeline_buffers",
]
