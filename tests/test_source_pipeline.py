"""Generic event endpoint lowering; not a kernel model or a cost fixture."""

from dataclasses import replace
from graphlib import TopologicalSorter

import pytest

from tests.test_source_synchronization import ready_fixture
from tilesight_for_tilelang.source_pipeline import project_source_event_phases
from tilesight_for_tilelang.source_synchronization import (
    build_source_synchronization_plan,
)


def test_async_work_is_owned_once_and_issue_order_is_not_completion_order():
    f = ready_fixture()
    source = f.source_dag()
    sync = build_source_synchronization_plan(source)
    p = project_source_event_phases(source, sync)
    copies = [n for n in p.instances if n.source_fact_id in {"copy0", "copy1"}]
    assert len(copies) == 2 and all(n.workload_owner for n in copies)
    edge = next(
        e
        for e in p.edges
        if e.source_id == copies[0].id and e.target_id == copies[1].id
    )
    assert edge.source_endpoint == "start"
    assert p.data_version_status == p.periodic_status == "pending"


def test_named_arrive_and_wait_are_not_contracted_into_a_self_cycle():
    f = ready_fixture()
    f.append(1, "arrive", "tl.named_barrier_arrive", (f.literal(1), f.literal(256)))
    f.append(
        2,
        "sync",
        "tirx.tvm_storage_sync",
        (f.literal("shared"), f.literal(1), f.literal(256)),
    )
    source = f.source_dag()
    sync = build_source_synchronization_plan(source)
    p = project_source_event_phases(source, sync)
    wait_nodes = [
        n
        for n in p.instances
        if n.source_fact_id == "sync" and n.actor_id != "cta.join"
    ]
    assert {n.kind for n in wait_nodes} == {"wait_entry", "release"}
    adjacency = {n.id: set() for n in p.instances}
    for edge in p.edges:
        adjacency[edge.target_id].add(edge.source_id)
    assert len(tuple(TopologicalSorter(adjacency).static_order())) == len(p.instances)


def test_changed_source_cannot_reuse_event_proof():
    f = ready_fixture()
    source = f.source_dag()
    sync = build_source_synchronization_plan(source)
    with pytest.raises(ValueError, match="identity mismatch"):
        project_source_event_phases(source, replace(sync, semantic_digest="different"))
