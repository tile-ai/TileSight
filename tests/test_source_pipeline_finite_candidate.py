"""Synthetic finite candidates exercise the pinned official CPU scheduler."""

import os
from dataclasses import replace
from types import SimpleNamespace

import pytest

from tilesight_for_tilelang.contracts import content_digest
from tilesight_for_tilelang.model.backends.tilesight.source_pipeline import (
    assemble_finite_source_pipeline_dag,
    assemble_source_pipeline_dags,
    finite_source_resource_orders,
    schedule_finite_source_order_candidate,
    schedule_finite_source_pipeline,
)
from tilesight_for_tilelang.source_pipeline import (
    PipelineInstance,
    PipelineInstanceEdge,
    SourceEventPhaseProjection,
)


@pytest.fixture(scope="module")
def official():
    if not os.environ.get("TILESIGHT_SOURCE_ROOT"):
        pytest.skip("requires pinned official TileSight source checkout")
    from tilesight_for_tilelang.model.backends.tilesight.capabilities import (
        load_official_tilesight,
    )

    return load_official_tilesight()


def finite_fixture(official):
    ir = official.modules["tilesight.tilesight_new_api.ir"]
    # Names deliberately oppose source declaration order. Coordinates span a
    # nested outer boundary; assembly must not collapse them to one iteration.
    names = ("zload", "acompute", "load-tail", "compute-tail", "release")
    instances = tuple(
        PipelineInstance(
            name,
            name,
            "fact:" + name,
            "actor",
            "work" if i < 4 else "release",
            (("outer", i // 2), ("inner", i % 2)),
            ("event:" + name,),
            i < 4,
        )
        for i, name in enumerate(names)
    )
    edges = tuple(
        PipelineInstanceEdge(before, endpoint, after, reason, ("evidence:" + reason,))
        for before, endpoint, after, reason in (
            ("zload", "start", "acompute", "source_issue"),
            ("acompute", "done", "load-tail", "reuse"),
            ("load-tail", "done", "compute-tail", "ready"),
            ("compute-tail", "done", "release", "drain"),
        )
    )
    projection = SourceEventPhaseProjection(
        "semantic",
        "schedule",
        "sync",
        instances,
        edges,
        (),
    )
    timings = {
        "zload": ir.Timing(
            4.0,
            (
                ir.ResourceTiming("memory", 4.0),
                ir.ResourceTiming("l2", 1.0, 2.0),
            ),
        ),
        "acompute": ir.Timing(3.0, (ir.ResourceTiming("compute", 3.0),)),
        "load-tail": ir.Timing(2.0, (ir.ResourceTiming("memory", 2.0),)),
        "compute-tail": ir.Timing(3.0, (ir.ResourceTiming("compute", 3.0),)),
    }
    return projection, timings


def test_nested_finite_assembly_preserves_work_and_source_endpoints(official):
    projection, timings = finite_fixture(official)
    dag = assemble_finite_source_pipeline_dag(official, projection, timings)
    assert tuple(p.name for p in dag.phases) == tuple(
        n.id for n in projection.instances
    )
    assert tuple(p.latency for p in dag.phases) == (4.0, 3.0, 2.0, 3.0, 0.0)
    assert not dag.phases[-1].resources
    assert all(p.iteration_offset == 0 for p in dag.phases)
    assert tuple(
        (e.source, e.target, e.min_delay, e.name) for e in dag.dependencies
    ) == (
        ("zload", "acompute", 0.0, "source_issue"),
        ("acompute", "load-tail", None, "reuse"),
        ("load-tail", "compute-tail", None, "ready"),
        ("compute-tail", "release", None, "drain"),
    )
    assert dag.phases[0].resources[1].offset == 2.0


@pytest.mark.parametrize("endpoint, expected", [("start", 9.0), ("done", 12.0)])
def test_candidate_calls_official_without_ii_and_preserves_overlap(
    official,
    monkeypatch,
    endpoint,
    expected,
):
    projection, timings = finite_fixture(official)
    projection = replace(
        projection,
        edges=(
            replace(projection.edges[0], source_endpoint=endpoint),
            *projection.edges[1:],
        ),
    )
    dag = assemble_finite_source_pipeline_dag(official, projection, timings)
    native = official.modules["tilesight.tilesight_new_api.native_executor"]
    original = native._finite_periodic_boundary
    calls = []

    def checked(dag, iterations, witness, anchor):
        assert vars(witness).keys() == {"resource_orders"}
        assert iterations == 1
        calls.append((dag, anchor))
        return original(dag, iterations, witness, anchor)

    monkeypatch.setattr(native, "_finite_periodic_boundary", checked)
    result = schedule_finite_source_order_candidate(
        official,
        dag,
        (("first_completion", ("acompute",)),),
    )
    assert result.makespan_s == expected
    assert dict(result.anchor_times_s) == {
        "first_completion": 3.0 if endpoint == "start" else 7.0
    }
    assert dict(result.resource_orders) == {
        "memory": ("zload", "load-tail"),
        "l2": ("zload",),
        "compute": ("acompute", "compute-tail"),
    }
    assert (
        result.scope
        == "finite source-order candidate; II not provided; search_complete=false"
    )
    assert result.inserted_boundary_resource_users == ()
    assert result.event_count == 6
    assert tuple(calls[0][0].dependencies[: len(dag.dependencies)]) == dag.dependencies
    assert len(calls) == 2


def test_source_topological_candidate_covers_all_users_and_stable_ties(official):
    s = official.modules["tilesight.fused_op_pipeline_wave.periodic_schedule"]
    dag = s.PeriodicDAG(
        tuple(s.Phase(n, 1.0, (s.ResourceUse("r", 1.0),)) for n in ("z", "a", "b")),
        (s.Dependency("b", "a"),),
    )
    orders, ties = finite_source_resource_orders(dag)
    assert dict(orders) == {"r": ("z", "b", "a")}
    assert ties == (("z", "b"),)
    assert schedule_finite_source_order_candidate(official, dag).makespan_s == 3.0


def test_source_cycles_rejected_before_official_call(official, monkeypatch):
    s = official.modules["tilesight.fused_op_pipeline_wave.periodic_schedule"]
    native = official.modules["tilesight.tilesight_new_api.native_executor"]

    def unexpected(*args):
        pytest.fail("cyclic source graph must be rejected before scheduling")

    monkeypatch.setattr(native, "_finite_periodic_boundary", unexpected)
    dag = s.PeriodicDAG(
        (s.Phase("a", 1.0), s.Phase("b", 1.0)),
        (s.Dependency("a", "b", min_delay=0.0), s.Dependency("b", "a", min_delay=0.0)),
    )
    with pytest.raises(ValueError, match="no acyclic resource candidate"):
        schedule_finite_source_order_candidate(official, dag)


def test_actual_finite_instances_reject_periodic_recurrence_and_offsets(official):
    s = official.modules["tilesight.fused_op_pipeline_wave.periodic_schedule"]
    with pytest.raises(ValueError, match="distance-zero"):
        finite_source_resource_orders(
            s.PeriodicDAG(
                (s.Phase("a", 1.0),),
                (s.Dependency("a", "a", 1),),
            )
        )
    with pytest.raises(ValueError, match="periodic tokens or offsets"):
        finite_source_resource_orders(s.PeriodicDAG((s.Phase("a", 1.0, (), 1),)))


@pytest.mark.parametrize("kind", ["missing", "extra", "sync"])
def test_finite_assembly_requires_exact_work_owner_timings(official, kind):
    projection, timings = finite_fixture(official)
    if kind == "missing":
        timings.pop("acompute")
    else:
        timings["release" if kind == "sync" else "unknown"] = timings["acompute"]
    with pytest.raises(
        ValueError, match="Timing keys must equal all workload instances"
    ):
        assemble_finite_source_pipeline_dag(official, projection, timings)


def test_periodic_bridge_reuses_finite_assembly_and_keeps_existing_result(official):
    projection, timings = finite_fixture(official)
    periodic = SimpleNamespace(
        projection_digest=content_digest(projection),
        nodes=tuple(
            SimpleNamespace(id=n.id, representative_instance_id=n.id)
            for n in projection.instances
        ),
        edges=tuple(
            SimpleNamespace(
                source_id=e.source_id,
                target_id=e.target_id,
                source_endpoint=e.source_endpoint,
                reason=e.reason,
                iteration_distance=0,
            )
            for e in projection.edges
        ),
        instance_mapping=tuple((n.id, n.id, 0) for n in projection.instances),
    )
    finite, template = assemble_source_pipeline_dags(
        official, projection, periodic, timings
    )
    assert finite == assemble_finite_source_pipeline_dag(official, projection, timings)
    assert finite == template
    s = official.modules["tilesight.fused_op_pipeline_wave.periodic_schedule"]
    witness = s.schedule_periodic_dag(template).best
    result = schedule_finite_source_pipeline(
        official, finite, template, periodic, witness
    )
    assert (
        result.scope == "constructive finite extension of a searched periodic witness"
    )
    assert result.makespan_s == 9.0
    assert result.resource_orders == finite_source_resource_orders(finite)[0]


def test_finite_candidate_requires_pinned_revision(official):
    projection, timings = finite_fixture(official)
    dag = assemble_finite_source_pipeline_dag(official, projection, timings)
    with pytest.raises(ValueError, match="pinned TileSight"):
        schedule_finite_source_order_candidate(
            replace(official, revision="untrusted"), dag
        )
