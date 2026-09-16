"""Explicit non-managed tile copies, local waits and CTA publication."""

import pytest


def async_source(
    *,
    wait=0,
    barrier=True,
    copies=1,
    early_compute=True,
    repeats=1,
    divergent=False,
    copy_annotations=None,
):
    pytest.importorskip("tilelang")
    import tilelang.language as T

    from tilesight_for_tilelang.model.analysis import build_source_dag

    @T.prim_func
    def kernel(X: T.Tensor((32,), "float32"), Y: T.Tensor((32,), "float32")):
        with T.Kernel(1, threads=32):
            A = T.alloc_shared((32,), "float32")
            B = T.alloc_shared((32,), "float32")
            scratch = T.alloc_fragment((32,), "float32")
            for step in T.serial(repeats):
                T.async_copy(X, A, annotations=copy_annotations)
                if copies == 2:
                    T.async_copy(X, B)
                if early_compute:
                    T.fill(scratch, 1)
                if wait >= 0:
                    T.ptx_wait_group(wait)
                if barrier:
                    T.sync_threads()
                if divergent:
                    if T.get_thread_binding() < 16:
                        T.copy(A, Y)
                else:
                    T.copy(A, Y)

    return build_source_dag(kernel, kernel_id="explicit_async_copy")


def sync_for(source):
    from tilesight_for_tilelang.model.graph.synchronization import (
        build_source_synchronization_plan,
    )

    return build_source_synchronization_plan(source)


@pytest.mark.parametrize("copies,repeats", [(1, 1), (2, 1), (1, 3)])
def test_copy_wait_and_cta_barrier_are_distinct(copies, repeats):
    from tilesight_for_tilelang.model.graph.pipeline import project_source_event_phases

    source = async_source(copies=copies, repeats=repeats)
    assert source.bundle.semantic.coverage_state == "complete"
    sync = sync_for(source)
    assert sync.synchronization_status == "complete", sync.unresolved
    submits = [a for a in sync.actions if a.kind == "cp_async_submit_group"]
    waits = [a for a in sync.actions if a.kind == "cp_async_wait_group"]
    assert len(submits) == copies * repeats
    assert len(waits) == repeats
    assert len(sync.generations) == repeats
    assert all(g.expected_arrivals == 32 for g in sync.generations)
    for op in source.bundle.semantic.operations:
        if op.call_identity == "tl.tileop.async_copy":
            assert all(
                a.requested_transport == "cp_async"
                for a in source.bundle.semantic.accesses
                if a.id in op.access_ids
            )
    projection = project_source_event_phases(source, sync)
    assert (
        sum(
            n.workload_owner and n.source_fact_id in {a.source_fact_id for a in submits}
            for n in projection.instances
        )
        == copies * repeats
    )
    edges = {(e.source_event_id, e.target_event_id) for e in sync.constraints}
    assert all(
        (a.id + ".completion", waits[i // copies].id + ".release") in edges
        for i, a in enumerate(submits)
    )
    # Launch progression after a submit uses issue, not completion: independent
    # compute can execute before this copy finishes and before wait releases.
    fill_op = next(o for o in source.bundle.semantic.operations if o.kind == "fill")
    fill_action = next(a for a in sync.actions if a.source_fact_id == fill_op.id)
    assert (submits[copies - 1].id + ".issue", fill_action.id + ".issue") in edges
    assert (
        submits[copies - 1].id + ".completion",
        fill_action.id + ".issue",
    ) not in edges


@pytest.mark.parametrize(
    "options,reason",
    [
        ({"wait": 1}, "unsupported_cp_async_wait_scope_or_limit"),
        ({"wait": -1}, "cp_async_cta_barrier_without_wait"),
        ({"barrier": False}, "cp_async_shared_access_before_cta_barrier"),
        ({"divergent": True}, "unsupported_partial_actor_action"),
    ],
)
def test_unsupported_cp_async_synchronization_is_not_silently_serialized(
    options, reason
):
    sync = sync_for(async_source(**options))
    assert sync.synchronization_status == "incomplete"
    assert any(reason in issue for issue in sync.unresolved)


def test_explicit_copy_finite_graph_binds_official_cost_once_per_occurrence():
    import os

    root = os.environ.get("TILESIGHT_SOURCE_ROOT")
    if not root:
        pytest.skip("pinned official TileSight required")
    from tilesight_for_tilelang.model.backends.tilesight.operation_costs import (
        load_official_tilesight,
    )
    from tilesight_for_tilelang.model.backends.tilesight.source_pipeline_costs import (
        bind_official_pipeline_costs,
    )

    source = async_source(repeats=3)
    costs = bind_official_pipeline_costs(source, load_official_tilesight(root))
    assert costs.periodic is None
    copy_ids = {
        o.id
        for o in source.bundle.semantic.operations
        if o.call_identity == "tl.tileop.async_copy"
    }
    nodes = [
        n
        for n in costs.projection.instances
        if n.source_fact_id in copy_ids and n.workload_owner
    ]
    assert len(nodes) == 3
    assert all(costs._timings[n.id].latency > 0 for n in nodes)
    work = [
        o
        for o in costs.source_work.interpreted_operations
        if o.operation_id in copy_ids
    ]
    assert len(work) == 1
    assert work[0].access.value.read_bytes == 128
    assert work[0].access.value.write_bytes == 128


def test_copy_without_implicit_commit_is_opaque_before_access_projection():
    source = async_source(copy_annotations={"no_implicit_async_commit_wait": 1})
    assert source.bundle.semantic.coverage_state != "complete"
    assert any(
        o.kind == "opaque" and o.call_identity == "tl.tileop.async_copy"
        for o in source.bundle.semantic.operations
    )
    assert any(
        "no implicit commit contract" in d.message
        for d in source.bundle.semantic.diagnostics
    )


def test_copy_explicitly_retaining_implicit_commit_supported():
    source = async_source(copy_annotations={"no_implicit_async_commit_wait": 0})
    assert sync_for(source).synchronization_status == "complete"


def test_pipeline_managed_copy_requires_a_separate_commit_contract():
    pytest.importorskip("tilelang")
    import tilelang.language as T

    from tilesight_for_tilelang.model.analysis import build_source_dag

    @T.prim_func
    def kernel(X: T.Tensor((32,), "float32"), Y: T.Tensor((32,), "float32")):
        with T.Kernel(1, threads=32):
            tile = T.alloc_shared((32,), "float32")
            for step in T.Pipelined(3, num_stages=2):
                T.async_copy(X, tile)
                T.ptx_wait_group(0)
                T.sync_threads()
                T.copy(tile, Y)

    sync = sync_for(build_source_dag(kernel, kernel_id="managed_async_copy"))
    assert sync.synchronization_status == "incomplete"
    assert "cp_async_pipeline_managed_commit_unsupported" in sync.unresolved
