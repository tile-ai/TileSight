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
    elif reason is PeriodicFoldingGapReason.NESTED_INSTANCE_TIME_COORDINATES:
        instance = projection.instances[0]
        projection = replace(projection, instances=(replace(
            instance, iteration_coordinates=(*instance.iteration_coordinates, ("nested", 0))
        ), *projection.instances[1:]))
    elif reason is PeriodicFoldingGapReason.NO_UNIQUE_REPEATED_ASYNC_AXIS:
        sync = replace(sync, actions=tuple(replace(a, iteration_coordinates=()) for a in sync.actions))
        projection = replace(projection, synchronization_digest=content_digest(sync))
    elif reason is PeriodicFoldingGapReason.INSUFFICIENT_PERIODIC_WINDOWS:
        sync = replace(sync, actions=sync.actions[:8], events=sync.events[:8], generations=sync.generations[:4])
        instances = projection.instances[:8]
        ids = {i.id for i in instances}
        projection = replace(projection, synchronization_digest=content_digest(sync), instances=instances,
                             edges=tuple(e for e in projection.edges if e.source_id in ids and e.target_id in ids))
    else:
        prefix = replace(projection.instances[0], id="prefix", source_phase_id="prefix",
                         actor_id="actor:generic", iteration_coordinates=(("prefix_axis", 0),))
        projection = replace(projection, instances=(prefix, *projection.instances))
    proof = replace(proof, projection_digest=content_digest(projection))
    with pytest.raises(PeriodicFoldingCapabilityGap) as caught:
        fold_source_pipeline(sync, projection, proof)
    assert caught.value.reason is reason
    assert str(caught.value) == reason.value


def test_multiple_sequential_async_axes_are_a_finite_capability_gap():
    from tilesight_for_tilelang.model.graph.periodic_pipeline import _coordinate_alignment
    sync, _, _ = folding_fixture()
    action = replace(sync.actions[0], id="later", iteration_coordinates=(("later_axis", 0),))
    sync = replace(sync, actions=(*sync.actions, action))
    with pytest.raises(PeriodicFoldingCapabilityGap) as caught:
        _coordinate_alignment(sync)
    assert caught.value.reason is PeriodicFoldingGapReason.NO_UNIQUE_REPEATED_ASYNC_AXIS


def test_no_repeated_axis_does_not_override_incomplete_access_proof():
    sync, projection, proof = folding_fixture()
    sync = replace(sync, actions=())
    projection = replace(projection, synchronization_digest=content_digest(sync))
    proof = replace(proof, status="incomplete", projection_digest=content_digest(projection))
    with pytest.raises(ValueError, match="complete access-version") as caught:
        fold_source_pipeline(sync, projection, proof)
    assert not isinstance(caught.value, PeriodicFoldingCapabilityGap)


def packed_fixture():
    """Two independent data-ready rings and a startup slot share one array."""
    sync, projection, proof = folding_fixture()
    second_events = tuple(replace(e, event_id="second:" + e.event_id,
                                  source_fact_id="second:" + e.source_fact_id) for e in sync.events)
    second_actions = tuple(replace(a, id="second:" + a.id,
                                   source_fact_id="second:" + a.source_fact_id,
                                   slot=a.slot + 2) for a in sync.actions)
    second_groups = tuple(replace(g, generation_id="second:" + g.generation_id, slot=g.slot + 2,
                                  async_completion_event_ids=tuple("second:" + x for x in g.async_completion_event_ids),
                                  waiting_event_ids=tuple("second:" + x for x in g.waiting_event_ids)) for g in sync.generations)
    boot = replace(sync.events[0], event_id="boot", source_fact_id="init",
                   actor_id="actor:generic", iteration_coordinates=())
    boot_wait = replace(sync.events[1], event_id="boot_wait", source_fact_id="init_wait")
    boot_group = replace(sync.generations[0], generation_id="boot_generation", slot=8,
                         async_completion_event_ids=("boot",), waiting_event_ids=("boot_wait",))
    sync = replace(sync, events=(*sync.events, *second_events, boot, boot_wait),
                   actions=(*sync.actions, *second_actions),
                   generations=(*sync.generations, *second_groups, boot_group),
                   contracts=(replace(sync.contracts[0], expected_arrivals_by_slot=(1,) * 9),))
    second_instances = tuple(replace(n, id="second:" + n.id, source_phase_id="second:" + n.source_phase_id,
                                     source_fact_id="second:" + n.source_fact_id,
                                     source_event_ids=tuple("second:" + x for x in n.source_event_ids)) for n in projection.instances)
    second_edges = tuple(replace(e, source_id="second:" + e.source_id, target_id="second:" + e.target_id) for e in projection.edges)
    projection = replace(projection, synchronization_digest=content_digest(sync),
                         instances=(*projection.instances, *second_instances),
                         edges=(*projection.edges, *second_edges))
    proof = replace(proof, projection_digest=content_digest(projection))
    return sync, projection, proof


def test_packed_array_channels_are_not_one_nine_slot_ring():
    sync, projection, proof = packed_fixture()
    folded = fold_source_pipeline(sync, projection, proof)
    assert folded.logical_iterations_per_period == 2
    assert {c.actor_id: c.offset for c in folded.coordinates} == {"producer": 0, "consumer": -5}
    assert len(folded.nodes) == 8
    assert all("boot_generation" not in c.generation_ids for c in folded.coordinates)
    assert len(folded.instance_mapping) == len(projection.instances)


def test_packed_channels_do_not_fill_each_others_missing_generation():
    sync, projection, proof = packed_fixture()
    sync = replace(sync, generations=tuple(g for g in sync.generations if g.generation_id not in {"gen7", "second:gen6"}))
    projection = replace(projection, synchronization_digest=content_digest(sync))
    proof = replace(proof, projection_digest=content_digest(projection))
    with pytest.raises(ValueError, match="no_barrier_links") as caught:
        fold_source_pipeline(sync, projection, proof)
    assert not isinstance(caught.value, PeriodicFoldingCapabilityGap)


def test_packed_channels_do_not_hide_a_missing_internal_dependency():
    sync, projection, proof = packed_fixture()
    projection = replace(projection, edges=tuple(e for e in projection.edges if e.target_id != "consumer4"))
    proof = replace(proof, projection_digest=content_digest(projection))
    with pytest.raises(ValueError, match="not_translation_invariant") as caught:
        fold_source_pipeline(sync, projection, proof)
    assert not isinstance(caught.value, PeriodicFoldingCapabilityGap)


def test_unaligned_axis_does_not_override_incomplete_or_stale_data():
    sync, projection, proof = folding_fixture()
    prefix = replace(projection.instances[0], id="prefix", actor_id="actor:generic",
                     iteration_coordinates=(("prefix_axis", 0),))
    projection = replace(projection, instances=(prefix, *projection.instances))
    with pytest.raises(ValueError, match="identity mismatch"):
        fold_source_pipeline(sync, projection, proof)
    proof = replace(proof, status="incomplete", projection_digest=content_digest(projection))
    with pytest.raises(ValueError, match="complete access-version"):
        fold_source_pipeline(sync, projection, proof)
