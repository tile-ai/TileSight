"""Explicit IR commit groups do not imply completion or CTA publication."""

import os

import pytest

from tilesight_for_tilelang.model.graph.copy_groups import CopyGroups


def rect(slot):
    return ("shared", ((slot, slot + 1), (0, 32)))


def test_group_counts_not_copy_counts_and_publication_is_separate():
    groups = CopyGroups()
    groups.issue("a.done", (rect(0),))
    groups.issue("b.done", (rect(1),))
    groups.commit()
    groups.issue("c.done", (rect(2),))
    groups.commit()
    assert groups.wait(1) == ("a.done", "b.done")
    with pytest.raises(ValueError, match="publication"):
        groups.check_accesses((rect(0),))
    groups.publish()
    groups.check_accesses((rect(0), rect(1)))
    with pytest.raises(ValueError, match="publication"):
        groups.check_accesses((rect(2),))
    assert groups.wait(0) == ("c.done",)
    groups.publish()
    assert not groups.unfinished


def test_wait_does_not_commit_and_barrier_does_not_wait():
    groups = CopyGroups()
    groups.issue("a.done", (rect(0),))
    assert groups.wait(0) == ()
    groups.publish()
    assert groups.unfinished
    with pytest.raises(ValueError, match="publication"):
        groups.check_accesses((rect(0),))


def test_empty_commit_has_an_ordinal():
    groups = CopyGroups()
    groups.issue("a.done", (rect(0),))
    groups.commit()
    groups.commit()
    assert groups.wait(1) == ("a.done",)


def test_slots_can_overlap_in_flight_but_not_alias():
    groups = CopyGroups()
    groups.issue("a.done", (rect(0),))
    groups.commit()
    groups.issue("b.done", (rect(1),))
    with pytest.raises(ValueError, match="publication"):
        groups.issue("overwrite.done", (rect(0),))


@pytest.mark.parametrize("limit", [-1, True, 0.5])
def test_invalid_wait_limit(limit):
    with pytest.raises(ValueError):
        CopyGroups().wait(limit)


@pytest.mark.parametrize("limit", [8, 9, 16, 1000000])
def test_large_wait_count_keeps_recent_groups_pending(limit):
    groups = CopyGroups()
    groups.issue("first", (rect(0),))
    groups.commit()
    # Fewer and exactly N groups: neither wait nor publication completes first.
    assert groups.wait(limit) == ()
    for _ in range(min(limit - 1, 16)):
        groups.commit()
    assert groups.wait(limit) == ()
    groups.publish()
    with pytest.raises(ValueError, match="publication"):
        groups.check_accesses((rect(0),))
    if limit <= 16:
        groups.commit()  # N+1 groups; even empty commits retain their ordinal.
        assert groups.wait(limit) == ("first",)
        assert groups.wait(limit) == ()
        groups.publish()
        groups.check_accesses((rect(0),))
    groups.issue("not_committed", (rect(1),))
    groups.wait(0)
    groups.publish()
    with pytest.raises(ValueError, match="publication"):
        groups.check_accesses((rect(1),))


@pytest.mark.parametrize("limit", [8, 9, 16])
def test_large_wait_retains_exactly_recent_nonempty_groups(limit):
    groups = CopyGroups()
    for i in range(limit + 2):
        groups.issue(str(i), (rect(i),))
        groups.commit()
    assert groups.wait(limit) == ("0", "1")
    groups.publish()
    groups.check_accesses((rect(0), rect(1)))
    with pytest.raises(ValueError, match="publication"):
        groups.check_accesses((rect(2),))
    assert groups.wait(0) == tuple(str(i) for i in range(2, limit + 2))
    groups.publish()
    assert not groups.unfinished


@pytest.mark.parametrize("limit", [8, 9, 16])
def test_real_explicit_wait_accepts_large_group_count(limit):
    pytest.importorskip("tilelang")
    import tilelang.language as T
    from tilesight_for_tilelang.model.analysis import build_source_dag
    from tilesight_for_tilelang.model.graph.synchronization import build_source_synchronization_plan

    @T.prim_func
    def kernel(X: T.Tensor((32,), "float32"), Y: T.Tensor((32,), "float32")):
        with T.Kernel(1, threads=32):
            A = T.alloc_shared((32,), "float32")
            T.copy(X, A, annotations={"no_implicit_async_commit_wait": 1})
            T.ptx_commit_group()
            for _ in T.unroll(limit):
                T.ptx_commit_group()
            T.ptx_wait_group(limit)
            T.sync_threads()
            T.copy(A, Y)

    sync = build_source_synchronization_plan(build_source_dag(kernel, kernel_id="large-wait"))
    assert sync.synchronization_status == "complete", sync.unresolved


def managed_source(*, separate_groups=False, wait=0, barrier=True, commit=True):
    pytest.importorskip("tilelang")
    import tilelang.language as T
    from tilesight_for_tilelang.model.analysis import build_source_dag

    @T.prim_func
    def kernel(X: T.Tensor((32,), "float32"), Y: T.Tensor((32,), "float32")):
        with T.Kernel(1, threads=32):
            A = T.alloc_shared((32,), "float32")
            B = T.alloc_shared((32,), "float32")
            T.copy(X, A, annotations={"no_implicit_async_commit_wait": 1})
            if separate_groups and commit:
                T.ptx_commit_group()
            T.copy(X, B, annotations={"no_implicit_async_commit_wait": 1})
            if commit:
                T.ptx_commit_group()
            T.ptx_wait_group(wait)
            if barrier:
                T.sync_threads()
            T.copy(A, Y)
            T.ptx_wait_group(0)
            T.sync_threads()
            T.copy(B, Y)

    return build_source_dag(kernel, kernel_id="managed-copy")


@pytest.mark.parametrize("separate,limit", [(False, 0), (True, 1)])
def test_managed_intent_preserves_work_and_creates_explicit_group_events(separate, limit):
    from tilesight_for_tilelang.model.graph.synchronization import (
        build_source_synchronization_plan,
    )
    from tilesight_for_tilelang.model.graph.pipeline import project_source_event_phases

    source = managed_source(separate_groups=separate, wait=limit)
    assert source.assessment.status == "complete", source.assessment
    sync = build_source_synchronization_plan(source)
    assert sync.synchronization_status == "complete", sync.unresolved
    copies = [a for a in sync.actions if a.kind == "cp_async_issue"]
    assert len(copies) == 2
    assert sync.transfer_modeling is not None
    assert all(s.basis == "middle_ir_assumption" for s in sync.transfer_modeling.active)
    from tilesight_for_tilelang.model.semantics.catalog.async_copy import is_managed_async_copy
    from tilesight_for_tilelang.model.work.source import project_source_work
    ids = {op.id for op in source.bundle.semantic.operations if is_managed_async_copy(op)}
    assert len(ids) == 2
    work = project_source_work(source)
    owners = [op for op in work.interpreted_operations if op.operation_id in ids]
    assert len(owners) == 2
    assert all(op.access.value.read_bytes == op.access.value.write_bytes == 128 for op in owners)
    projection = project_source_event_phases(source, sync)
    assert sum(n.workload_owner and n.source_fact_id in ids for n in projection.instances) == 2
    assert len([e for e in sync.constraints if e.reason == "cp_async_committed_group_wait"]) == 2


@pytest.mark.parametrize(
    "options", [{"barrier": False}, {"commit": False}, {"wait": 1}]
)
def test_missing_protocol_step_is_not_silently_completed(options):
    from tilesight_for_tilelang.model.graph.synchronization import (
        build_source_synchronization_plan,
    )

    sync = build_source_synchronization_plan(managed_source(**options))
    assert sync.synchronization_status == "incomplete"
    assert any("cp_async_access_before_completion_and_publication" in reason for reason in sync.unresolved)


def test_managed_intent_enters_official_finite_cost_with_same_selection(monkeypatch):
    root = os.environ.get("TILESIGHT_SOURCE_ROOT")
    if not root:
        pytest.skip("pinned TileSight required")
    from tilesight_for_tilelang.model.backends.tilesight.operation_costs import (
        load_official_tilesight,
    )
    from tilesight_for_tilelang.model.backends.tilesight.source_pipeline_costs import (
        bind_official_pipeline_costs,
    )

    source, loaded = managed_source(), load_official_tilesight(root)
    costs = bind_official_pipeline_costs(source, loaded)
    assert costs.synchronization.transfer_modeling is not None
    assert costs.data_proof.status == "complete"
    records = costs.transfer_cost_consumption
    assert len(records) == 2
    assert all(r['transport'] == 'cp_async' and r['workload_instance_ids'] for r in records)
    assert all(r['selection_digest'] == costs.synchronization.transfer_modeling.digest() for r in records)
    from tests.test_source_report_rendering import payload
    from tilesight_for_tilelang.contracts.results.source import validate_source_report_payload
    import json
    data = payload()
    plan = costs.synchronization.transfer_modeling.payload()
    data['report_facts'] = {'transfer_modeling': plan}
    data['tilesight_periodic']['transfer_modeling'] = plan
    data['tilesight_periodic']['source_pipeline'] = {'costs': costs.payload()}
    data = json.loads(json.dumps(data))
    validate_source_report_payload(data)
    data['tilesight_periodic']['source_pipeline']['costs']['transfer_cost_consumption'][0]['transport'] = 'tma'
    with pytest.raises(ValueError, match='transfer cost consumption mismatch'):
        validate_source_report_payload(data)

    # Change the actual cache cost evidence, not the selector/entry decoration.
    from dataclasses import replace
    from tilesight_for_tilelang.model.backends.tilesight import source_pipeline_costs as module
    original = module.bind_source_memory_costs
    def changed_memory(*args, **kwargs):
        memory = original(*args, **kwargs)
        return replace(memory, phases=tuple(replace(p, cache_accesses=tuple(
            replace(a, transport='generic') if a.transport == 'cp_async' else a for a in p.cache_accesses))
            for p in memory.phases))
    monkeypatch.setattr(module, 'bind_source_memory_costs', changed_memory)
    with pytest.raises(ValueError, match='transfer_cost_transport_mismatch'):
        bind_official_pipeline_costs(source, loaded)


def test_rotating_slot_request_uses_middle_intent_without_claiming_actual_transport():
    pytest.importorskip("tilelang")
    import tilelang.language as T
    from tilesight_for_tilelang.model.analysis import build_source_dag
    from tilesight_for_tilelang.model.graph.synchronization import (
        build_source_synchronization_plan,
    )

    @T.prim_func
    def kernel(X: T.Tensor((32,), "float32"), Y: T.Tensor((32,), "float32")):
        with T.Kernel(1, threads=32):
            S = T.alloc_shared((2, 32), "float32")
            T.copy(X, S[0, :], annotations={"no_implicit_async_commit_wait": 1})
            T.ptx_commit_group()
            for i in T.Pipelined(3, num_stages=2):
                T.copy(
                    X,
                    S[(i + 1) % 2, :],
                    annotations={"no_implicit_async_commit_wait": 1},
                )
                T.ptx_commit_group()
                T.ptx_wait_group(1)
                T.sync_threads()
                T.copy(S[i % 2, :], Y)
            T.ptx_wait_group(0)
            T.sync_threads()
            T.copy(S[1, :], Y)

    source = build_source_dag(kernel, kernel_id="rotating-copy-groups")
    sync = build_source_synchronization_plan(source)
    assert sync.synchronization_status == "complete", sync.unresolved
    assert len([a for a in sync.actions if a.kind == "cp_async_issue"]) == 4
    assert all(s.device_evidence_status == "not_adopted" for s in sync.transfer_modeling.active)
