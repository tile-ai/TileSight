"""Empty group commits are actor-local control, not completion or publication."""

import pytest

from tests.test_source_synchronization import ready_fixture
from tilesight_for_tilelang.model.graph.synchronization import build_source_synchronization_plan


def test_empty_commits_in_distinct_actors_preserve_existing_barrier_graph():
    fixture = ready_fixture()
    before = build_source_synchronization_plan(fixture.source_dag())
    fixture.append(0, "empty0", "tirx.ptx_commit_group")
    fixture.append(1, "empty1", "tirx.ptx_commit_group")
    after = build_source_synchronization_plan(fixture.source_dag())
    assert after.synchronization_status == "complete", after.unresolved
    commits = [a for a in after.actions if a.kind == "cp_async_commit_group"]
    assert len(commits) == 2 and len({a.actor_id for a in commits}) == 2
    assert after.generations == before.generations
    assert not any("cp_async" in edge.reason for edge in after.constraints)
    assert len(after.events) == len(before.events) + 4


def test_partition_commit_arguments_remain_invalid():
    fixture = ready_fixture()
    fixture.append(0, "bad", "tirx.ptx_commit_group", (fixture.literal(0),))
    plan = build_source_synchronization_plan(fixture.source_dag())
    assert plan.synchronization_status == "incomplete"
    assert "cp_async_commit_requires_no_arguments" in plan.unresolved


def test_partition_wait_is_not_enabled_by_empty_commit():
    fixture = ready_fixture()
    fixture.append(0, "empty", "tirx.ptx_commit_group")
    fixture.append(0, "wait_empty", "tirx.ptx_wait_group", (fixture.literal(0),))
    plan = build_source_synchronization_plan(fixture.source_dag())
    assert plan.synchronization_status == "incomplete"
    assert any("unsupported_cp_async_wait_scope_or_limit" in r for r in plan.unresolved)


def test_partition_managed_issue_remains_outside_empty_commit_contract():
    from dataclasses import replace
    from tests.test_transfer_modeling import tma_fixture
    from tilesight_for_tilelang.contracts.schema import PrimitiveArgument, PrimitiveCallPayload
    fixture = tma_fixture()
    fixture.ops = [replace(op, call_identity="tl.tileop.copy", primitive_payload=PrimitiveCallPayload(
        "test", "tl.tileop.copy", (PrimitiveArgument("no_implicit_async_commit_wait",
                                                     "synchronization_attribute", literal=1),)))
        if op.id == "copy0" else op for op in fixture.ops]
    fixture.accesses = [replace(a, requested_transport="cp_async")
                        if a.id.startswith("copy0:") else a for a in fixture.accesses]
    plan = build_source_synchronization_plan(fixture.source_dag())
    assert plan.synchronization_status == "incomplete"
    assert "cp_async_partitioned_thread_domain_unsupported" in plan.unresolved


def test_real_tir_partial_actor_issue_remains_rejected():
    pytest.importorskip("tilelang")
    import tilelang.language as T
    from tilesight_for_tilelang.model.analysis import build_source_dag

    @T.prim_func
    def kernel(X: T.Tensor((32,), "float32"), Y: T.Tensor((32,), "float32")):
        with T.Kernel(1, threads=64):
            tx = T.get_thread_binding()
            A = T.alloc_shared((32,), "float32")
            if tx < 32:
                T.copy(X, A, annotations={"no_implicit_async_commit_wait": 1})
                T.ptx_commit_group()
            else:
                T.copy(X, Y)

    plan = build_source_synchronization_plan(build_source_dag(kernel, kernel_id="partition-copy"))
    assert plan.synchronization_status == "incomplete"
    # This small conditional is not a WS partition: it selects only half the
    # generic actor. The earlier participation check must still reject it.
    assert "unsupported_partial_actor_action:operation:0000:cp_async_issue" in plan.unresolved
