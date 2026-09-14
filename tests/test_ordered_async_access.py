"""Registered accumulator order is access-specific, never host completion HB."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from tests.test_source_pipeline_contracts import data_fixture
from tests.test_source_pipeline_finite_candidate import official as official_fixture
from tilesight_for_tilelang.contracts import content_digest
from tilesight_for_tilelang.contracts.schema.semantic import (
    PrimitiveArgument,
    PrimitiveCallOccurrence,
    PrimitiveCallPayload,
    SemanticLaunchFact,
)
from tilesight_for_tilelang.contracts.source.synchronization import SyncAction
from tilesight_for_tilelang.model.backends.tilesight.source_pipeline import (
    assemble_finite_source_pipeline_dag,
    schedule_finite_source_order_candidate,
    validate_ordered_async_resource_orders,
)
from tilesight_for_tilelang.model.graph.access_frontier import EndpointReachability
from tilesight_for_tilelang.model.graph.ordered_async import OrderedAsyncAccessIndex
from tilesight_for_tilelang.model.graph.pipeline_data import (
    _prove_dense_access_pairs,
    prove_source_pipeline_data,
)
from tilesight_for_tilelang.source_pipeline import PipelineInstanceEdge

official = official_fixture


def async_fixture(*, dynamic_clear=False):
    f, source, sync, projection = data_fixture(("zero", "zero"), scope="fragment")
    f.axes[0] = replace(f.axes[0], extent=128)
    f.accesses[1] = replace(f.accesses[1], access_kind="read_write")
    args = tuple(
        PrimitiveArgument(n, "literal", literal=v)
        for n, v in (("m", 64), ("n", 8), ("k", 16), ("mma_variant", "wgmma"))
    )
    clear = PrimitiveArgument("clear_accum", "literal", literal=False)
    if dynamic_clear:
        f.axes.append(
            replace(
                f.axes[0],
                id="kk",
                stable_id="kk",
                extent=3,
                kind="serial",
                binding_tag=None,
                name="iteration",
            )
        )
        f.expr("iteration", "var:iteration", details={"bound_axis_fact_id": "kk"})
        f.expr("clear", "eq", ("iteration", "zero"))
        clear = PrimitiveArgument("clear_accum", "value", value_expr_ids=("clear",))
    identity = "tl.tileop.wgmma_gemm"
    f.operations[1] = replace(
        f.operations[1],
        kind="contraction",
        primitive_identity=identity,
        call_occurrence_id="call:acc",
        primitive_payload=PrimitiveCallPayload(
            "tilelang.call/" + identity + "/v1",
            identity,
            (
                *args,
                PrimitiveArgument(
                    "accumulator", "read_write", semantic_fact_ids=("1",)
                ),
                clear,
            ),
        ),
    )
    call = PrimitiveCallOccurrence(
        "call:acc",
        "call:acc",
        f.source,
        f.occurrence,
        "TL.CALL.TILEOP_WGMMA_GEMM.V1",
        identity,
        identity,
        effect_set=("memory_read", "memory_write"),
        resolution="exact",
    )
    source.bundle.semantic = replace(
        f.semantic(),
        calls=(call,),
        launch=SemanticLaunchFact(
            "launch", "launch", f.source, f.occurrence, (1, 1, 1), (128, 1, 1)
        ),
    )
    init, acc = projection.instances
    nodes = (
        init,
        *(
            replace(
                acc,
                id=f"acc{k}",
                iteration_coordinates=(("kk", k),) if dynamic_clear else (),
            )
            for k in range(3)
        ),
    )
    actions = tuple(
        SyncAction(
            n.id,
            n.source_fact_id,
            n.source_phase_id,
            n.actor_id,
            f.operations[1].region_id,
            "wgmma_submit_group",
            None,
            None,
            None,
            0,
            None,
            None,
            n.iteration_coordinates,
            (),
        )
        for n in nodes[1:]
    )
    sync = replace(
        sync,
        semantic_digest=content_digest(source.bundle.semantic),
        actions=actions,
        actor_domains=(
            replace(
                sync.actor_domains[0],
                participating_coordinates=tuple((i,) for i in range(128)),
            ),
        ),
    )
    edges = (
        PipelineInstanceEdge(init.id, "done", "acc0", "init", ()),
        PipelineInstanceEdge("acc0", "start", "acc1", "issue", ()),
        PipelineInstanceEdge("acc1", "start", "acc2", "issue", ()),
    )
    projection = replace(
        projection,
        semantic_digest=sync.semantic_digest,
        synchronization_digest=content_digest(sync),
        instances=nodes,
        edges=edges,
    )
    return source, sync, projection


def reidentify(source, sync, projection):
    sync = replace(sync, semantic_digest=content_digest(source.bundle.semantic))
    return sync, replace(
        projection,
        semantic_digest=sync.semantic_digest,
        synchronization_digest=content_digest(sync),
    )


def test_access_order_retains_read_versions_without_done_to_issue():
    source, sync, projection = async_fixture()
    before = content_digest(projection)
    proof = prove_source_pipeline_data(source, sync, projection, ())
    assert proof.status == "complete", proof.unresolved
    assert len(proof.ordered_async_relations) == 2
    assert proof.read_versions == (
        ("acc0", "1", ("0",)),
        ("acc1", "1", ("acc0",)),
        ("acc2", "1", ("acc1",)),
    )
    reach = EndpointReachability(projection)
    assert reach.issue_precedes("acc0", "acc2")
    assert not reach.precedes("acc0", "acc1")
    assert content_digest(projection) == before
    index = OrderedAsyncAccessIndex(proof.ordered_async_relations)
    accesses = {a.instance_id: a for a in proof.accesses}
    assert index.precedes(accesses["acc0"], accesses["acc2"])
    assert not index.precedes(accesses["acc2"], accesses["acc0"])
    assert not index.precedes(
        replace(accesses["acc0"], access_id="other"), accesses["acc2"]
    )
    dense_reads, errors = _prove_dense_access_pairs(
        proof.accesses,
        {b.id: b for b in source.bundle.semantic.buffers},
        lambda a, b: (
            reach.precedes(a.instance_id, b.instance_id) or index.precedes(a, b)
        ),
    )
    assert dense_reads == proof.read_versions
    assert not errors


def test_dynamic_clear_selects_first_write_then_real_accumulator_reads():
    source, sync, projection = async_fixture(dynamic_clear=True)
    proof = prove_source_pipeline_data(source, sync, projection, ())
    assert proof.status == "complete", proof.unresolved
    assert [a.access_kind for a in proof.accesses] == [
        "write",
        "write",
        "read_write",
        "read_write",
    ]
    assert proof.read_versions == (("acc1", "1", ("acc0",)), ("acc2", "1", ("acc1",)))


def test_unknown_dynamic_clear_is_unresolved_not_silently_read_write():
    source, sync, projection = async_fixture(dynamic_clear=True)
    projection = replace(
        projection,
        instances=tuple(
            replace(n, iteration_coordinates=()) for n in projection.instances
        ),
    )
    sync = replace(
        sync, actions=tuple(replace(a, iteration_coordinates=()) for a in sync.actions)
    )
    sync, projection = reidentify(source, sync, projection)
    proof = prove_source_pipeline_data(source, sync, projection, ())
    assert proof.status == "incomplete"
    assert any("accumulator_clear_unresolved" in u for u in proof.unresolved)
    assert not proof.ordered_async_relations


def test_different_accumulator_interval_is_not_the_same_ordered_chain():
    source, sync, projection = async_fixture(dynamic_clear=True)
    semantic = source.bundle.semantic
    source.bundle.semantic = replace(
        semantic,
        accesses=(
            semantic.accesses[0],
            replace(semantic.accesses[1], index_root_ids=("iteration",)),
        ),
    )
    sync, projection = reidentify(source, sync, projection)
    proof = prove_source_pipeline_data(source, sync, projection, ())
    assert not proof.ordered_async_relations
    assert proof.status == "incomplete"
    assert any("read_version_unresolved" in u for u in proof.unresolved)


def test_relation_index_rejects_nonchain_or_unknown_protocol():
    source, sync, projection = async_fixture()
    relations = prove_source_pipeline_data(
        source, sync, projection, ()
    ).ordered_async_relations
    with pytest.raises(ValueError, match="unique chain"):
        OrderedAsyncAccessIndex((*relations, relations[0]))
    with pytest.raises(ValueError, match="cycle"):
        OrderedAsyncAccessIndex(
            (
                *relations,
                replace(
                    relations[0], source_instance_id="acc2", target_instance_id="acc0"
                ),
            )
        )
    with pytest.raises(ValueError, match="unsupported"):
        OrderedAsyncAccessIndex((replace(relations[0], protocol="generic_async"),))


@pytest.mark.parametrize(
    "boundary",
    [
        "partial_actor",
        "unaligned_actor",
        "unknown_shape",
        "different_op",
        "unregistered",
        "no_issue_order",
    ],
)
def test_uncertain_or_different_contract_cannot_discharge_conflicts(boundary):
    source, sync, projection = async_fixture()
    semantic = source.bundle.semantic
    if boundary in {"partial_actor", "unaligned_actor"}:
        domain = sync.actor_domains[0]
        coords = (
            domain.participating_coordinates[:-1]
            if boundary == "partial_actor"
            else tuple((i + 1,) for i in range(128))
        )
        sync = replace(
            sync, actor_domains=(replace(domain, participating_coordinates=coords),)
        )
    elif boundary == "unknown_shape":
        op = semantic.operations[1]
        payload = replace(
            op.primitive_payload,
            arguments=tuple(
                replace(a, literal=None) if a.name == "m" else a
                for a in op.primitive_payload.arguments
            ),
        )
        source.bundle.semantic = replace(
            semantic,
            operations=(semantic.operations[0], replace(op, primitive_payload=payload)),
        )
    elif boundary == "different_op":
        other = replace(semantic.operations[1], id="other_op")
        source.bundle.semantic = replace(
            semantic, operations=(*semantic.operations, other)
        )
        projection = replace(
            projection,
            instances=tuple(
                replace(n, source_fact_id=other.id) if n.id == "acc1" else n
                for n in projection.instances
            ),
        )
        sync = replace(
            sync,
            actions=tuple(
                replace(a, source_fact_id=other.id) if a.id == "acc1" else a
                for a in sync.actions
            ),
        )
    elif boundary == "unregistered":
        source.bundle.semantic = replace(
            semantic,
            calls=(
                replace(
                    semantic.calls[0],
                    resolution="opaque",
                    effect_set=("opaque",),
                    call_surface_id=None,
                ),
            ),
        )
    else:
        projection = replace(projection, edges=projection.edges[:1])
    sync, projection = reidentify(source, sync, projection)
    proof = prove_source_pipeline_data(source, sync, projection, ())
    assert proof.status == "incomplete"
    assert any("unordered_access_conflict" in u for u in proof.unresolved)


def test_ordinary_access_to_accumulator_still_requires_completion():
    source, sync, projection = async_fixture()
    semantic = source.bundle.semantic
    ordinary = replace(semantic.accesses[1], id="ordinary", access_kind="read")
    operation = replace(
        semantic.operations[0], id="ordinary_op", access_ids=(ordinary.id,)
    )
    source.bundle.semantic = replace(
        semantic,
        accesses=(*semantic.accesses, ordinary),
        operations=(*semantic.operations, operation),
    )
    projection = replace(
        projection,
        instances=(
            *projection.instances,
            replace(projection.instances[-1], id="reader", source_fact_id=operation.id),
        ),
        edges=(
            *projection.edges,
            PipelineInstanceEdge("acc2", "start", "reader", "issue", ()),
        ),
    )
    sync, projection = reidentify(source, sync, projection)
    proof = prove_source_pipeline_data(source, sync, projection, ())
    assert len(proof.ordered_async_relations) == 2
    assert proof.status == "incomplete"
    assert any(
        "ordinary" in u and "unordered_access_conflict" in u for u in proof.unresolved
    )


def test_final_tensor_order_consumes_obligations_and_keeps_other_groups_free():
    source, sync, projection = async_fixture()
    relations = prove_source_pipeline_data(
        source, sync, projection, ()
    ).ordered_async_relations
    resource = SimpleNamespace(resource="tensor", service_time=1.0)
    dag = SimpleNamespace(
        phases=tuple(
            SimpleNamespace(name=n, iteration_offset=0, resources=(resource,))
            for n in ("acc0", "acc1", "acc2", "other_group")
        )
    )
    orders = (("tensor", ("acc0", "other_group", "acc1", "acc2")),)
    consumed = validate_ordered_async_resource_orders(dag, orders, relations)
    assert consumed["checked_count"] == 2
    assert consumed["relations_digest"] == content_digest(relations)
    assert consumed["resource_orders_digest"] == content_digest(orders)
    with pytest.raises(ValueError, match="reverses"):
        validate_ordered_async_resource_orders(
            dag, (("tensor", ("acc1", "other_group", "acc0", "acc2")),), relations
        )
    with pytest.raises(ValueError, match="complete Tensor"):
        validate_ordered_async_resource_orders(
            dag, (("tensor", ("acc0", "acc1", "acc2")),), relations
        )
    assert validate_ordered_async_resource_orders(dag, orders, ()) is None


def test_official_finite_candidate_consumes_access_order_without_ii(official):
    source, sync, projection = async_fixture()
    proof = prove_source_pipeline_data(source, sync, projection, ())
    ir = official.modules["tilesight.tilesight_new_api.ir"]
    timings = {
        n.id: ir.Timing(2.0, (ir.ResourceTiming("tensor", 2.0),))
        for n in projection.instances
    }
    dag = assemble_finite_source_pipeline_dag(official, projection, timings)
    assert all(e.min_delay == 0.0 for e in dag.dependencies[1:])
    result = schedule_finite_source_order_candidate(
        official, dag, ordered_async_relations=proof.ordered_async_relations
    )
    assert result.ordered_async_consumption["checked_count"] == 2
    assert result.ordered_async_consumption["status"] == "consumed"
    assert "II not provided" in result.scope
