"""Schema-independent semantic-loop to periodic-annotation projection."""

from __future__ import annotations

from dataclasses import dataclass

from .region_projector import project_execution_region_ownership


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
        fact_id
        for hint in periodic_hints
        for fact_id in hint.target_semantic_fact_ids
    }
    result: list[ProjectedPeriodicAnnotation] = []
    unresolved: list[str] = []
    for loop in bundle.semantic.loops:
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
                (
                    None
                    if loop.loop_kind == "persistent"
                    else loop.trip_count_expr_id
                ),
                loop.pipeline_stages,
                direct_phase_ids[0] if direct_phase_ids else None,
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
