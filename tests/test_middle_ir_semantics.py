"""Compiler-normalized thread fragments and bundled TMA arrivals, not families."""

from dataclasses import replace
import json

import pytest

from tests.test_source_synchronization import ProtocolFixture, ready_fixture
from tests.test_sibling_thread_partitions import sibling_fixture
from tilesight_for_tilelang.model.graph.partition import (
    infer_warp_specialized_partitions,
    ordered_actor_fragments,
)
from tilesight_for_tilelang.model.graph.synchronization import (
    build_source_synchronization_plan,
)
from tilesight_for_tilelang.contracts.source.synchronization import (
    SourceSynchronizationPlan,
    validate_synchronization_plan,
)
from tilesight_for_tilelang.model.semantics.catalog.tma import tma_arrival_arguments
from tilesight_for_tilelang.vnext_schema import PrimitiveArgument


def test_equal_domains_share_actor_without_flattening_regions():
    tree = sibling_fixture(((256, 288), (256, 288), (0, 128), (128, 256)))
    original = repr(tree)
    parts = infer_warp_specialized_partitions(tree)
    groups = ordered_actor_fragments(tree, parts)
    assert [tuple(p.region_id for p in group) for group in groups] == [
        ("side0", "side1"),
        ("side2",),
        ("side3",),
    ]
    assert len({p.actor_key for p in parts}) == 3
    assert repr(tree) == original  # Grouping is a view, not a tree rewrite.


def test_split_producer_retains_pending_transactions_and_issue_order():
    f = ready_fixture()
    original = build_source_synchronization_plan(f.source_dag())
    control = next(c for c in f.controls if c.id == "control:0")
    branch = next(r for r in f.regions if r.id == control.region_id)
    side = next(r for r in f.regions if r.id == control.true_region_id)
    moved = ("r:copy1", "r:ready")
    f.controls.append(
        replace(
            control,
            id="control:3",
            stable_id="control:3",
            region_id="if3",
            true_region_id="side3",
        )
    )
    f.regions = [
        replace(r, child_ids=tuple(x for x in r.child_ids if x not in moved))
        if r.id == side.id
        else replace(r, child_ids=(*r.child_ids, "if3"))
        if r.id == branch.parent_id
        else replace(r, parent_id="side3")
        if r.id in moved
        else r
        for r in f.regions
    ]
    f.regions.extend(
        (
            replace(
                branch,
                id="if3",
                stable_id="if3",
                child_ids=("side3",),
                control_id="control:3",
            ),
            replace(
                side, id="side3", stable_id="side3", parent_id="if3", child_ids=moved
            ),
        )
    )
    source = f.source_dag()
    source.graph = replace(
        source.graph,
        phases=tuple(
            replace(p, actor_id="source.thread_partition.control:0.true")
            if p.actor_id == "source.thread_partition.control:3.true"
            else p
            for p in source.graph.phases
        ),
    )
    plan = build_source_synchronization_plan(source)
    assert plan.synchronization_status == "complete", plan.unresolved
    assert len(plan.actor_domains) == len(original.actor_domains) == 3
    (group,) = plan.generations
    assert len(group.async_completion_event_ids) == 2
    assert group.expected_arrivals == 32
    actions = {a.source_fact_id: a for a in plan.actions}
    assert any(
        e.source_event_id == actions["copy0"].id + ".issue"
        and e.target_event_id == actions["copy1"].id + ".issue"
        for e in plan.constraints
    )


def elected_fixture(emit=True, count=1):
    f = ProtocolFixture()
    f.barrier(count)
    f.append(0, "copy0", "tl.tileop.tma_copy", operation=True)
    f.append(0, "copy1", "tl.tileop.tma_copy", operation=True)
    if emit:
        f.ops = [
            replace(
                o,
                primitive_payload=replace(
                    o.primitive_payload,
                    arguments=(
                        *o.primitive_payload.arguments,
                        PrimitiveArgument(
                            "emit_arrive", "synchronization_attribute", literal=1
                        ),
                    ),
                ),
            )
            if o.id == "copy1"
            else o
            for o in f.ops
        ]
    for actor in (1, 2):
        f.append(
            actor,
            "wait" + str(actor),
            "tl.mbarrier_wait_parity",
            ("handle", f.literal(0)),
        )
    return f


def test_tma_bundled_arrival_without_copy_work_is_not_invented():
    plan = build_source_synchronization_plan(elected_fixture().source_dag())
    assert plan.synchronization_status == "incomplete"
    assert any("transfer_intent_requires_global_to_shared" in r for r in plan.unresolved)
    assert not any(a.arrival_participating_coordinates for a in plan.actions)
    assert not any(a.source_fact_id == "copy1" for a in plan.actions)
    assert (
        SourceSynchronizationPlan.from_payload(json.loads(json.dumps(plan.payload())))
        == plan
    )
    # Explicit arrival AND-join validation remains in test_source_synchronization.


def test_missing_or_unsupported_tma_arrival_is_not_invented():
    assert (
        build_source_synchronization_plan(
            elected_fixture(False).source_dag()
        ).synchronization_status
        == "incomplete"
    )
    plan = build_source_synchronization_plan(elected_fixture(count=32).source_dag())
    assert any("transfer_intent_requires_global_to_shared" in r for r in plan.unresolved)


@pytest.mark.parametrize("value", (None, 0, 1))
def test_tma_attribute_decoding(value):
    args = tma_arrival_arguments(
        {} if value is None else {"emit_arrive": value}, lambda x: x
    )
    assert args == (
        ()
        if value is None
        else (
            PrimitiveArgument(
                "emit_arrive", "synchronization_attribute", literal=value
            ),
        )
    )


@pytest.mark.parametrize("value", (2, -1, "1"))
def test_tma_attribute_rejects_unproved_values(value):
    with pytest.raises(ValueError, match="boolean_literal"):
        tma_arrival_arguments({"emit_arrive": value}, lambda x: x)
