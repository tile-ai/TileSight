"""Schema-independent semantic-loop to periodic-annotation projection."""

from __future__ import annotations

from dataclasses import dataclass

from tilesight_for_tilelang.model.graph.partition import (
    infer_warp_specialized_partitions,
    prove_parameterized_selectors,
)
from tilesight_for_tilelang.model.graph.region_projector import project_execution_region_ownership
from tilesight_for_tilelang.contracts.relations import semantic_region_ancestors


@dataclass(frozen=True)
class ProjectedPeriodicAnnotation:
    semantic_region_id: str
    semantic_loop_ids: tuple[str, ...]
    iterations: int | None
    iterations_expr_id: str | None
    stages: int | None
    boundary_anchor_phase_id: str | None
    selection_evidence_ids: tuple[str, ...]


@dataclass(frozen=True)
class PeriodicProjection:
    annotations: tuple[ProjectedPeriodicAnnotation, ...]
    unresolved_loop_ids: tuple[str, ...]


def project_periodic_regions(
    bundle: object, phases: tuple[object, ...]
) -> PeriodicProjection:
    """Project every authoritative pipelined/persistent or explicitly hinted loop."""

    phase_ids_by_region = {
        item.semantic_region_id: item.phase_ids
        for item in project_execution_region_ownership(bundle, phases)
        if item.semantic_region_id is not None
    }
    periodic_hints = tuple(
        hint for hint in bundle.accepted_hints.hints if hint.kind == "periodic_region"
    )
    hinted_targets = {
        fact_id for hint in periodic_hints for fact_id in hint.target_semantic_fact_ids
    }
    result: list[ProjectedPeriodicAnnotation] = []
    unresolved: list[str] = []
    handled_loop_ids: set[str] = set()

    def boundary_anchor(phase_ids: tuple[str, ...]) -> str | None:
        """Anchor finite decomposition to the last source data write.

        Loop counter and barrier bookkeeping are independent of data completion
        and can run far ahead; using them makes nearly all work appear as drain.
        This is a reporting anchor, not an added scheduling constraint.
        """
        selected = set(phase_ids)
        accesses = {item.id: item for item in bundle.semantic.accesses}
        buffers = {item.id: item for item in bundle.semantic.buffers}
        data_regions = {
            operation.region_id
            for operation in bundle.semantic.operations
            if any(
                accesses[access_id].access_kind in {"write", "read_write", "atomic"}
                and buffers[accesses[access_id].buffer_id].scope
                not in {"scalar_state", "barrier"}
                for access_id in operation.access_ids
            )
        }
        candidates = tuple(
            phase.id
            for phase in phases
            if phase.id in selected
            and data_regions.intersection(phase.semantic_region_ids)
        )
        return candidates[-1] if candidates else phase_ids[0] if phase_ids else None

    selector_proofs = prove_parameterized_selectors(bundle.semantic)
    warp_partitions = infer_warp_specialized_partitions(bundle.semantic)
    partitions_by_control: dict[str, list[object]] = {}
    for partition in warp_partitions:
        partitions_by_control.setdefault(partition.control_fact_id, []).append(
            partition
        )

    proof_by_partition: dict[str, list[object]] = {
        partition.actor_key: [] for partition in warp_partitions
    }
    for proof in selector_proofs:
        ancestors = set(
            semantic_region_ancestors(bundle.semantic.regions, proof.periodic_region_id)
        )
        for partition in warp_partitions:
            if partition.region_id in ancestors:
                proof_by_partition[partition.actor_key].append(proof)

    controls = {item.id: item for item in bundle.semantic.controls}
    for control_id, partitions in sorted(partitions_by_control.items()):
        proofs = tuple(
            proof
            for partition in partitions
            for proof in proof_by_partition[partition.actor_key]
        )
        if len(proofs) < 2:
            continue
        if len({(item.periodic_iterations, item.stages) for item in proofs}) != 1:
            continue
        if len({item.periodic_loop_id for item in proofs}) != len(proofs):
            continue
        control = controls[control_id]
        loop_regions = {proof.periodic_region_id for proof in proofs}
        phase_ids = tuple(
            phase_id
            for region_id, owned_phase_ids in phase_ids_by_region.items()
            if loop_regions.intersection(
                semantic_region_ancestors(bundle.semantic.regions, region_id)
            )
            for phase_id in owned_phase_ids
        )
        result.append(
            ProjectedPeriodicAnnotation(
                control.region_id,
                tuple(item.periodic_loop_id for item in proofs),
                proofs[0].periodic_iterations,
                None,
                proofs[0].stages,
                boundary_anchor(phase_ids),
                tuple(
                    dict.fromkeys(
                        evidence_id
                        for item in proofs
                        for evidence_id in item.evidence_ids
                    )
                ),
            )
        )
        handled_loop_ids.update(item.periodic_loop_id for item in proofs)

    for proof in selector_proofs:
        if proof.periodic_loop_id in handled_loop_ids:
            continue
        phase_ids = phase_ids_by_region.get(proof.periodic_region_id, ())
        result.append(
            ProjectedPeriodicAnnotation(
                proof.periodic_region_id,
                (proof.periodic_loop_id,),
                proof.periodic_iterations,
                None,
                proof.stages,
                boundary_anchor(phase_ids),
                proof.evidence_ids,
            )
        )
        handled_loop_ids.add(proof.periodic_loop_id)

    for loop in bundle.semantic.loops:
        if loop.id in handled_loop_ids:
            continue
        matching_hints = tuple(
            hint
            for hint in periodic_hints
            if loop.id in hint.target_semantic_fact_ids
            or loop.region_id in hint.target_semantic_fact_ids
        )
        if (
            loop.loop_kind not in {"pipelined", "persistent"}
            and loop.id not in hinted_targets
            and loop.region_id not in hinted_targets
        ):
            continue
        direct_phase_ids = phase_ids_by_region.get(loop.region_id, ())
        annotation = ProjectedPeriodicAnnotation(
            loop.region_id,
            (loop.id,),
            None if loop.loop_kind == "persistent" else loop.trip_count,
            (None if loop.loop_kind == "persistent" else loop.trip_count_expr_id),
            loop.pipeline_stages,
            boundary_anchor(direct_phase_ids),
            tuple(item.id for item in matching_hints) or (loop.id,),
        )
        result.append(annotation)
        if (
            annotation.stages is None
            or annotation.boundary_anchor_phase_id is None
            or not annotation.selection_evidence_ids
        ):
            unresolved.append(loop.id)
    return PeriodicProjection(tuple(result), tuple(unresolved))


def project_periodic_annotations(
    bundle: object, phases: tuple[object, ...]
) -> tuple[ProjectedPeriodicAnnotation, ...]:
    """Compatibility view for consumers that only need projected annotations."""

    return project_periodic_regions(bundle, phases).annotations


__all__ = [
    "PeriodicProjection",
    "ProjectedPeriodicAnnotation",
    "project_periodic_annotations",
    "project_periodic_regions",
]
