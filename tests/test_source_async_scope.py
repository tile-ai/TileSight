"""Source async attributes and noinc completion, without GPU compilation."""
import pytest


def scoped_source(*, notify=True, arithmetic=False, arrival_count=32, scope_value=1, nested=False):
    pytest.importorskip("tilelang")
    import tilelang.language as T
    from tilesight_for_tilelang.model.analysis import build_source_dag

    @T.prim_func
    def kernel(X: T.Tensor((64,), "float32"), Y: T.Tensor((64,), "float32")):
        with T.Kernel(1, threads=32):
            tx = T.get_thread_binding()
            A = T.alloc_shared((32,), "float32")
            B = T.alloc_shared((32,), "float32")
            ready = T.alloc_barrier([arrival_count, arrival_count])
            T.fill(A, 0)
            with T.attr("default", "async_scope", scope_value):
                if nested:
                    with T.attr("default", "async_scope", 1):
                        A[tx] = X[tx]
                elif arithmetic:
                    A[tx] = X[tx] + 1
                else:
                    A[tx] = X[tx]
            if notify:
                T.cp_async_barrier_noinc(ready[0])
            T.fill(B, 0)
            with T.attr("default", "async_scope", 1):
                B[tx] = X[tx + 32]
            if notify:
                T.cp_async_barrier_noinc(ready[1])
                T.barrier_wait(ready[1], 0)
            T.copy(A, Y[0:32])
            T.copy(B, Y[32:64])

    return build_source_dag(kernel, kernel_id="scoped_copy")


def test_async_scope_is_exact_and_shared_across_consumers():
    from tilesight_for_tilelang.model.semantics.async_scope import async_scope_operations
    from tilesight_for_tilelang.model.graph.synchronization import (
        build_source_synchronization_plan, asynchronous_source_requirements,
    )
    from tilesight_for_tilelang.model.graph.pipeline import project_source_event_phases
    source = scoped_source()
    scoped, unsupported = async_scope_operations(source.bundle.semantic)
    assert len(scoped) == 2 and not unsupported
    action_map = {oid: a for a in source.bundle.candidate_actions for oid in a.operation_ids}
    assert all(action_map[oid].requested_completion_semantics == "issue" for oid in scoped)
    assert scoped <= {oid for oid, _ in asynchronous_source_requirements(source)}
    sync = build_source_synchronization_plan(source)
    assert sync.synchronization_status == "complete", sync.unresolved
    copies = [a for a in sync.actions if a.kind == "cp_async_submit_mbarrier"]
    assert {a.source_fact_id for a in copies} == scoped
    joins = sorted(sync.generations, key=lambda g: g.slot)
    assert len(joins[0].async_completion_event_ids) == 1
    assert len(joins[1].async_completion_event_ids) == 2
    assert set(joins[0].async_completion_event_ids) < set(joins[1].async_completion_event_ids)
    assert all(g.expected_arrivals == 32 for g in joins)
    from dataclasses import replace
    from tilesight_for_tilelang.contracts.source.synchronization import SourceSynchronizationPlan
    bad = replace(sync, actions=tuple(replace(a, contribution_count=0)
                      if a.kind == "cp_async_mbarrier_arrive" else a for a in sync.actions))
    with pytest.raises(ValueError, match="arrival contribution mismatch"):
        SourceSynchronizationPlan.from_payload(bad.payload())
    projection = project_source_event_phases(source, sync)
    assert all(next(n for n in projection.instances if n.id == a.id).workload_owner for a in copies)


def test_missing_scope_notification_stays_incomplete():
    from tilesight_for_tilelang.model.graph.synchronization import build_source_synchronization_plan
    sync = build_source_synchronization_plan(scoped_source(notify=False))
    assert any("unnotified_async_scope_copies" in r for r in sync.unresolved)


def test_noinc_arrival_count_is_not_implicitly_adjusted():
    from tilesight_for_tilelang.model.graph.synchronization import build_source_synchronization_plan
    sync = build_source_synchronization_plan(scoped_source(arrival_count=64))
    assert any("arrivals=32/64" in r for r in sync.unresolved)


def test_arithmetic_store_is_not_silently_promoted_to_async_copy():
    from tilesight_for_tilelang.model.semantics.async_scope import async_scope_operations
    from tilesight_for_tilelang.model.graph.synchronization import build_source_synchronization_plan
    source = scoped_source(arithmetic=True)
    scoped, unsupported = async_scope_operations(source.bundle.semantic)
    assert len(scoped) == 2 and len(unsupported) == 1
    sync = build_source_synchronization_plan(source)
    assert any("unsupported_async_scope_operation" in r for r in sync.unresolved)


@pytest.mark.parametrize("options", [{"scope_value": 0}, {"nested": True}])
def test_unsupported_scope_contract_is_not_invented(options):
    from tilesight_for_tilelang.model.semantics.async_scope import async_scope_operations
    from tilesight_for_tilelang.model.graph.synchronization import build_source_synchronization_plan
    source = scoped_source(**options)
    _, unsupported = async_scope_operations(source.bundle.semantic)
    assert unsupported
    sync = build_source_synchronization_plan(source)
    assert any("unsupported_async_scope_operation" in r for r in sync.unresolved)
