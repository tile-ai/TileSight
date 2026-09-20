"""Small prevalidated synchronization projections for coordinate/folding tests.

These test records exercise the folding boundary, not barrier protocol parsing
(covered separately by test_source_synchronization).
"""

from dataclasses import dataclass, replace

import pytest

from tilesight_for_tilelang.contracts import content_digest
from tilesight_for_tilelang.source_pipeline import (
    PipelineInstance,
    PipelineInstanceEdge,
    SourceEventPhaseProjection,
)
from tilesight_for_tilelang.source_pipeline_data import SourcePipelineDataProof
from tilesight_for_tilelang.source_pipeline_periodic import fold_source_pipeline
from tilesight_for_tilelang.model.graph.periodic_pipeline import (
    PeriodicFoldingCapabilityGap,
    PeriodicFoldingGapReason,
)
from tilesight_for_tilelang.source_synchronization import (
    BarrierContract,
    BarrierGeneration,
    PipelineEvent,
    SyncAction,
)


@dataclass(frozen=True)
class AlignmentInput:
    actions: tuple
    events: tuple
    generations: tuple
    contracts: tuple


def folding_fixture():
    actions, events, groups, instances, edges = [], [], [], [], []
    for i in range(8):
        for actor, axis, value, kind in (
            ("producer", "p_axis", i, "tma_submit"),
            ("consumer", "c_axis", i + 5, "wgmma_submit_group"),
        ):
            name = f"{actor}{i}"
            coordinate = ((axis, value),)
            actions.append(
                SyncAction(
                    name,
                    actor,
                    actor,
                    actor,
                    "region",
                    kind,
                    "bar",
                    i % 2,
                    None,
                    1,
                    1,
                    None,
                    coordinate,
                    (),
                )
            )
            events.append(
                PipelineEvent(
                    name,
                    actor,
                    actor,
                    actor,
                    "completion" if actor == "producer" else "wait_entry",
                    coordinate,
                    (),
                )
            )
            instances.append(
                PipelineInstance(
                    name, actor, actor, actor, "work", coordinate, (name,), True
                )
            )
        groups.append(
            BarrierGeneration(
                f"gen{i}",
                "cta",
                "bar",
                i % 2,
                i // 2,
                (i // 2) % 2,
                1,
                (),
                (),
                (f"producer{i}",),
                (f"consumer{i}",),
                None,
                (),
                "complete",
            )
        )
        edges.append(
            PipelineInstanceEdge(f"producer{i}", "done", f"consumer{i}", "ready", ())
        )
        if i >= 2:
            edges.append(
                PipelineInstanceEdge(
                    f"consumer{i - 2}", "done", f"producer{i}", "reuse", ()
                )
            )
    sync = AlignmentInput(
        tuple(actions),
        tuple(events),
        tuple(groups),
        (BarrierContract("cta", "bar", (1, 1), "init"),),
    )
    projection = SourceEventPhaseProjection(
        "semantic", "schedule", content_digest(sync), tuple(instances), tuple(edges), ()
    )
    proof = SourcePipelineDataProof(
        (), (), (), (), "complete", content_digest(projection)
    )
    return sync, projection, proof


def test_offsets_come_from_handoff_not_equal_loop_values():
    sync, projection, proof = folding_fixture()
    folded = fold_source_pipeline(sync, projection, proof)
    assert {c.actor_id: c.offset for c in folded.coordinates} == {
        "producer": 0,
        "consumer": -5,
    }
    assert folded.logical_iterations_per_period == 2
    assert folded.verified_windows == (1, 2, 3)
    assert len(folded.nodes) == 4
    assert {e.iteration_distance for e in folded.edges} == {0, 1}


def test_an_internal_missing_dependency_does_not_become_a_boundary():
    sync, projection, _ = folding_fixture()
    projection = replace(
        projection,
        edges=tuple(e for e in projection.edges if e.target_id != "consumer4"),
    )
    proof = SourcePipelineDataProof(
        (), (), (), (), "complete", content_digest(projection)
    )
    with pytest.raises(ValueError, match="not_translation_invariant"):
        fold_source_pipeline(sync, projection, proof)


def test_alignment_requires_every_repeated_axis_value():
    sync, projection, proof = folding_fixture()
    sync = replace(sync, generations=sync.generations[:-1])
    projection = replace(projection, synchronization_digest=content_digest(sync))
    proof = replace(proof, projection_digest=content_digest(projection))
    with pytest.raises(ValueError, match="no_barrier_links_all_repeated_actor_axes"):
        fold_source_pipeline(sync, projection, proof)


def test_stale_access_proof_is_not_reused():
    sync, projection, proof = folding_fixture()
    with pytest.raises(ValueError, match="identity mismatch"):
        fold_source_pipeline(
            sync, replace(projection, edges=projection.edges[:-1]), proof
        )


@pytest.mark.parametrize("reason", tuple(PeriodicFoldingGapReason))
def test_nested_coordinate_capability_gaps_have_structured_reasons(reason):
    sync, projection, proof = folding_fixture()
    if reason is PeriodicFoldingGapReason.NESTED_ASYNC_TIME_AXES:
        action = sync.actions[0]
        sync = replace(sync, actions=(replace(
            action, iteration_coordinates=(*action.iteration_coordinates, ("nested", 0))
        ), *sync.actions[1:]))
        projection = replace(projection, synchronization_digest=content_digest(sync))
    else:
        instance = projection.instances[0]
        projection = replace(projection, instances=(replace(
            instance, iteration_coordinates=(*instance.iteration_coordinates, ("nested", 0))
        ), *projection.instances[1:]))
    proof = replace(proof, projection_digest=content_digest(projection))
    with pytest.raises(PeriodicFoldingCapabilityGap) as caught:
        fold_source_pipeline(sync, projection, proof)
    assert caught.value.reason is reason
    assert str(caught.value) == reason.value
