"""Pipeline access and finite-order contracts independent of GQA spelling."""

import os
from dataclasses import replace
from types import SimpleNamespace

import pytest

from tests.test_vnext_phase0_contracts import _valid_bundle
from tests.test_workload_values import fixture
from tilesight_for_tilelang.contracts import content_digest
from tilesight_for_tilelang.source_pipeline import (
    PipelineInstance,
    PipelineInstanceEdge,
    SourceEventPhaseProjection,
)
from tilesight_for_tilelang.source_pipeline_data import prove_source_pipeline_data
from tilesight_for_tilelang.source_synchronization import (
    ActorThreadDomain,
    SourceSynchronizationPlan,
)
from tilesight_for_tilelang.vnext_schema import SemanticAxisFact


def data_fixture(
    indices, *, axis_kind="thread_binding", scope="dynamic_shared", widths=None
):
    f = fixture()
    f.buffers[0] = replace(f.buffers[0], scope=scope, role="workspace", shape=(16,))
    f.axes.append(
        SemanticAxisFact(
            "axis",
            "axis",
            replace(f.source, details={"axis_min": 0}),
            f.occurrence,
            "renamable",
            4,
            axis_kind,
            binding_tag="threadIdx.x" if axis_kind == "thread_binding" else None,
        )
    )
    f.expr("i", "var:renamable", details={"bound_axis_fact_id": "axis"})
    f.expr("zero", "literal", literal=0)
    f.expr("one", "literal", literal=1)
    f.expr("two", "literal", literal=2)
    f.expr("stride", "mul", ("i", "two"))
    instances = []
    for k, index in enumerate(indices):
        name = str(k)
        f.memory(
            name, f.region(name), "read" if k == len(indices) - 1 else "write", index
        )
        if widths is not None:
            f.accesses[-1] = replace(f.accesses[-1], region_shape=(widths[k],))
        instances.append(
            PipelineInstance(name, name, "op:" + name, "actor", "work", (), (), True)
        )
    source = SimpleNamespace(
        bundle=SimpleNamespace(semantic=f.semantic()),
        graph=replace(_valid_bundle().resolved_schedule, dependencies=()),
    )
    domains = (
        (ActorThreadDomain("actor", ("axis",), ((0,), (1,), (2,), (3,)), ()),)
        if axis_kind == "thread_binding"
        else ()
    )
    sync = SourceSynchronizationPlan(
        content_digest(source.bundle.semantic),
        content_digest(source.graph),
        (),
        True,
        (),
        domains,
        (),
        (),
        (),
        (),
        (),
        (),
        (),
        "complete",
    )
    projection = SourceEventPhaseProjection(
        content_digest(source.bundle.semantic),
        content_digest(source.graph),
        content_digest(sync),
        tuple(instances),
        tuple(
            PipelineInstanceEdge(str(i), "done", str(i + 1), "source_order", ())
            for i in range(len(instances) - 1)
        ),
        (),
    )
    return f, source, sync, projection


@pytest.mark.parametrize("axis_kind", ["thread_binding", "parallel"])
def test_stride_holes_are_not_a_covering_write(axis_kind):
    _, source, sync, projection = data_fixture(("stride", "i"), axis_kind=axis_kind)
    proof = prove_source_pipeline_data(source, sync, projection, ())
    assert proof.status == "incomplete"
    assert any("read_version_unresolved" in u for u in proof.unresolved)


def test_all_actor_lanes_are_in_the_access_image():
    _, source, sync, projection = data_fixture(("i", "i"))
    proof = prove_source_pipeline_data(source, sync, projection, ())
    assert proof.status == "complete", proof.unresolved
    assert all(a.intervals == ((0, 4),) for a in proof.accesses)


def test_private_lane_address_is_not_collective_storage():
    _, source, sync, projection = data_fixture(("i", "zero"), scope="local")
    proof = prove_source_pipeline_data(source, sync, projection, ())
    assert proof.status == "incomplete"
    assert any(
        "per_thread_private_address_versions_required" in u for u in proof.unresolved
    )


def test_diagonal_write_is_not_a_dense_rectangle():
    f, source, sync, projection = data_fixture(("i", "i"), axis_kind="parallel")
    f.accesses[:] = [
        replace(a, index_root_ids=("i", "i"), region_shape=(1, 1)) for a in f.accesses
    ]
    source.bundle.semantic = f.semantic()
    sync = replace(sync, semantic_digest=content_digest(source.bundle.semantic))
    projection = replace(
        projection, semantic_digest=content_digest(source.bundle.semantic),
        synchronization_digest=content_digest(sync)
    )
    proof = prove_source_pipeline_data(source, sync, projection, ())
    assert proof.status == "incomplete"
    assert any("correlated_multidimensional" in u for u in proof.unresolved)


def test_partial_overwrite_retains_both_data_sources():
    _, source, sync, projection = data_fixture(
        ("zero", "one", "zero"), widths=(4, 1, 4)
    )
    proof = prove_source_pipeline_data(source, sync, projection, ())
    assert proof.status == "complete", proof.unresolved
    assert proof.read_versions[-1][2] == ("0", "1")


def test_issue_order_does_not_prove_read_after_completion():
    _, source, sync, projection = data_fixture(("zero", "zero"))
    projection = replace(
        projection, edges=(replace(projection.edges[0], source_endpoint="start"),)
    )
    proof = prove_source_pipeline_data(source, sync, projection, ())
    assert proof.status == "incomplete"
    assert any("unordered_access_conflict" in u for u in proof.unresolved)


@pytest.mark.parametrize("slot_count", [2, 3])
def test_actual_slot_reuse_requires_consumer_completion(slot_count):
    """A third slot is legal; reusing any slot before its read finishes is not."""
    slots = ("zero", "one", "two")[:slot_count]
    f, source, sync, projection = data_fixture((*slots, "zero", "zero"))
    read_id, reuse_id = str(slot_count), str(slot_count + 1)
    f.accesses[:] = [replace(a, access_kind="read" if i == slot_count else "write")
                     for i, a in enumerate(f.accesses)]
    source.bundle.semantic = f.semantic()
    sync = replace(sync, semantic_digest=content_digest(source.bundle.semantic))
    # Independent slot loads can overlap. Only the actual old reader releases
    # slot zero: an earlier write completing does not release that reader.
    release = PipelineInstanceEdge(read_id, "done", reuse_id, "slot_release", ())
    projection = replace(
        projection, semantic_digest=content_digest(source.bundle.semantic),
        synchronization_digest=content_digest(sync),
        edges=(PipelineInstanceEdge("0", "done", read_id, "ready", ()),
               PipelineInstanceEdge("0", "done", reuse_id, "write_order", ()),
               release),
    )
    proof = prove_source_pipeline_data(source, sync, projection, ())
    assert proof.status == "complete", proof.unresolved
    assert proof.read_versions == ((read_id, f.accesses[slot_count].id, ("0",)),)
    broken = prove_source_pipeline_data(
        source, sync, replace(projection, edges=projection.edges[:-1]), ())
    assert broken.status == "incomplete"
    assert any("unordered_access_conflict" in item for item in broken.unresolved)


def test_reading_an_unwritten_third_slot_is_not_a_valid_version():
    _, source, sync, projection = data_fixture(("zero", "one", "two"))
    proof = prove_source_pipeline_data(source, sync, projection, ())
    assert proof.status == "incomplete"
    assert any("read_version_unresolved" in item for item in proof.unresolved)


@pytest.fixture(scope="module")
def official():
    if not os.environ.get("TILESIGHT_SOURCE_ROOT"):
        pytest.skip("requires pinned official TileSight source checkout")
    from tilesight_for_tilelang.backends.tilesight_h200.capabilities import (
        load_official_tilesight,
    )

    return load_official_tilesight()


def test_official_finite_helper_preserves_boundary_overlap_and_anchor(official):
    from tilesight_for_tilelang.backends.tilesight_h200.source_pipeline import (
        schedule_finite_source_pipeline,
    )

    s = official.modules["tilesight.fused_op_pipeline_wave.periodic_schedule"]
    finite = s.PeriodicDAG(
        (
            s.Phase("a", 4.0, (s.ResourceUse("memory", 4.0),)),
            s.Phase("b", 3.0, (s.ResourceUse("compute", 3.0),)),
            s.Phase("c", 2.0, (s.ResourceUse("memory", 2.0),)),
        ),
        (s.Dependency("a", "b", min_delay=0.0), s.Dependency("b", "c")),
    )
    template = s.PeriodicDAG((s.Phase("body", 3.0, (s.ResourceUse("compute", 3.0),)),))
    witness = s.schedule_periodic_dag(template).best
    periodic = SimpleNamespace(instance_mapping=(("b", "body", 0),))
    result = schedule_finite_source_pipeline(
        official, finite, template, periodic, witness, (("first_completion", ("b",)),)
    )
    assert result.makespan_s == 6.0  # not the 4+3+2 serial sum
    assert dict(result.anchor_times_s)["first_completion"] == 3.0
    assert dict(result.resource_orders)["memory"] == ("a", "c")


def test_offset_crop_reconnects_surviving_resource_users(official):
    from tilesight_for_tilelang.backends.tilesight_h200.source_pipeline import (
        extend_periodic_resource_orders,
    )

    s = official.modules["tilesight.fused_op_pipeline_wave.periodic_schedule"]
    template = s.PeriodicDAG(
        (
            s.Phase("a", 1.0, (s.ResourceUse("r", 1.0),), 1),
            s.Phase("b", 1.0, (s.ResourceUse("r", 1.0),)),
        )
    )
    names = ("a0", "b0", "a1", "a2", "b2")  # b1 not in this finite domain
    finite = s.PeriodicDAG(
        tuple(s.Phase(n, 1.0, (s.ResourceUse("r", 1.0),)) for n in names)
    )
    periodic = SimpleNamespace(
        instance_mapping=tuple((n, n[0], int(n[1])) for n in names)
    )
    witness = SimpleNamespace(resource_orders={"r": ("a", "b")})
    orders, _, _ = extend_periodic_resource_orders(finite, template, periodic, witness)
    assert dict(orders)["r"] == ("a0", "a1", "b0", "a2", "b2")


def test_conflicting_finite_extension_is_not_silently_serialized(official):
    from tilesight_for_tilelang.backends.tilesight_h200.source_pipeline import (
        extend_periodic_resource_orders,
    )

    s = official.modules["tilesight.fused_op_pipeline_wave.periodic_schedule"]
    phases = tuple(s.Phase(n, 1.0, (s.ResourceUse("r", 1.0),)) for n in ("a", "b"))
    finite = s.PeriodicDAG(phases, (s.Dependency("b", "a"),))
    template = s.PeriodicDAG(phases)
    periodic = SimpleNamespace(instance_mapping=(("a", "a", 0), ("b", "b", 0)))
    with pytest.raises(ValueError, match="no acyclic finite resource extension"):
        extend_periodic_resource_orders(
            finite,
            template,
            periodic,
            SimpleNamespace(resource_orders={"r": ("a", "b")}),
        )
