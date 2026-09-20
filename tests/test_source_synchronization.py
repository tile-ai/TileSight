"""Small source protocol graphs, independent of a kernel name or GPU."""

import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from tests.test_sibling_thread_partitions import sibling_fixture
from tilesight_for_tilelang.source_synchronization import (
    SourceSynchronizationPlan,
    build_source_synchronization_plan,
    validate_synchronization_plan,
)
from tilesight_for_tilelang.vnext_schema import (
    BufferAccessFact,
    ControlFact,
    PrimitiveArgument,
    PrimitiveCallPayload,
    SemanticAnnotationFact,
    SemanticRegionFact,
    ValueExpressionFact,
)


class ProtocolFixture:
    def __init__(self):
        self.semantic = sibling_fixture()
        self.source = self.semantic.buffers[0].source
        self.occ = self.semantic.buffers[0].occurrence_ids
        self.regions = list(self.semantic.regions)
        self.ops = [replace(o, call_identity=None) for o in self.semantic.operations]
        self.controls = list(self.semantic.controls)
        self.exprs = list(self.semantic.expressions)
        self.accesses = list(self.semantic.accesses)
        self.annotations = []
        self.regions = [
            replace(
                r,
                operation_id=next(
                    (o.id for o in self.ops if o.region_id == r.id), None
                ),
                control_id=next(
                    (c.id for c in self.controls if c.region_id == r.id), None
                ),
            )
            for r in self.regions
        ]

    def literal(self, value):
        eid = f"literal:{len(self.exprs)}"
        self.exprs.append(
            ValueExpressionFact(
                eid,
                eid,
                self.source,
                self.occ,
                "value",
                "literal",
                "int32",
                "literal",
                literal=value,
            )
        )
        return eid

    def barrier(self, count=32):
        self.annotations.append(
            SemanticAnnotationFact(
                "init",
                "init",
                self.source,
                self.occ,
                "tilelang.barrier_init.v1",
                ("buf",),
                (self.literal(count),),
            )
        )
        self.accesses.append(
            BufferAccessFact(
                "handle_access",
                "handle_access",
                self.source,
                self.occ,
                "buf",
                "read",
                (self.literal(0),),
                region_shape=(1,),
            )
        )
        self.exprs.append(
            ValueExpressionFact(
                "handle",
                "handle",
                self.source,
                self.occ,
                "value",
                "buffer.load",
                "uint64",
                "load",
                access_leaf_id="handle_access",
            )
        )

    def append(self, actor, name, callee, tokens=(), *, operation=False):
        parent = "side" + str(actor)
        region = "r:" + name
        self.regions = [
            replace(r, child_ids=(*r.child_ids, region)) if r.id == parent else r
            for r in self.regions
        ]
        self.regions.append(
            SemanticRegionFact(
                region,
                region,
                self.source,
                self.occ,
                "operation",
                parent,
                operation_id=name if operation else None,
                control_id=None if operation else name,
            )
        )
        if operation:
            args = (
                ()
                if callee != "tl.tileop.tma_copy"
                else (
                    PrimitiveArgument(
                        "completion_barrier",
                        "synchronization",
                        (self.literal(0),),
                        ("buf",),
                    ),
                )
            )
            self.ops.append(
                replace(
                    self.ops[0],
                    id=name,
                    region_id=region,
                    call_identity=callee,
                    access_ids=(),
                    primitive_payload=PrimitiveCallPayload("test", callee, args),
                )
            )
        else:
            self.controls.append(
                ControlFact(
                    name,
                    name,
                    self.source,
                    self.occ,
                    "sync",
                    region,
                    token_expr_ids=tuple(tokens),
                    control_identity=callee,
                )
            )

    def source_dag(self):
        semantic = replace(
            self.semantic,
            regions=tuple(self.regions),
            operations=tuple(self.ops),
            controls=tuple(self.controls),
            expressions=tuple(self.exprs),
            accesses=tuple(self.accesses),
            annotations=tuple(self.annotations),
        )
        phases = []
        by_id = {r.id: r for r in self.regions}
        for fact in (*self.ops, *self.controls):
            if fact.kind == "conditional_branch":
                continue
            r = by_id[fact.region_id]
            while r.parent_id and not r.id.startswith("side"):
                r = by_id[r.parent_id]
            if r.id.startswith("side"):
                actor = "source.thread_partition.control:" + r.id[-1] + ".true"
                phases.append(
                    SimpleNamespace(
                        id="phase:" + fact.id,
                        actor_id=actor,
                        semantic_region_ids=(fact.region_id,),
                    )
                )
        # digest requires regular dataclasses, not SimpleNamespace.
        from tilesight_for_tilelang.vnext_schema import ResolvedPhase

        phases = tuple(
            ResolvedPhase(
                p.id,
                p.actor_id,
                p.semantic_region_ids,
                candidate_action_ids=("action:" + p.id,),
            )
            for p in phases
        )
        from tests.test_vnext_phase0_contracts import _valid_bundle

        graph = replace(_valid_bundle().resolved_schedule, phases=phases)
        return SimpleNamespace(bundle=SimpleNamespace(semantic=semantic), graph=graph)


def ready_fixture():
    f = ProtocolFixture()
    f.barrier()
    f.append(0, "copy0", "tl.tileop.tma_copy", operation=True)
    f.append(0, "copy1", "tl.tileop.tma_copy", operation=True)
    f.append(0, "ready", "tirx.ptx_arrive_barrier", ("handle",))
    for actor in (1, 2):
        f.append(
            actor,
            "wait" + str(actor),
            "tl.mbarrier_wait_parity",
            ("handle", f.literal(0)),
        )
    return f


def test_two_transactions_are_an_and_join_and_roundtrip():
    p = build_source_synchronization_plan(ready_fixture().source_dag())
    assert p.synchronization_status == "complete", p.unresolved
    (g,) = p.generations
    assert len(g.async_completion_event_ids) == 2
    assert len(g.waiting_event_ids) == 2
    assert g.expected_arrivals == 32
    assert p.backend_projection_status == "pending"
    assert (
        SourceSynchronizationPlan.from_payload(json.loads(json.dumps(p.payload()))) == p
    )
    missing = replace(
        p,
        constraints=tuple(
            e
            for e in p.constraints
            if (e.source_event_id, e.target_event_id)
            != (g.async_completion_event_ids[0], g.release_event_id)
        ),
    )
    with pytest.raises(ValueError, match="AND join"):
        validate_synchronization_plan(missing)
    no_wait_release = replace(
        p,
        constraints=tuple(
            e for e in p.constraints if e.reason != "barrier_wait_release"
        ),
    )
    with pytest.raises(ValueError, match="wait-release"):
        SourceSynchronizationPlan.from_payload(no_wait_release.payload())
    numeric_digest = p.payload()
    numeric_digest["semantic_digest"] = 42
    with pytest.raises(TypeError, match="semantic_digest"):
        SourceSynchronizationPlan.from_payload(numeric_digest)
    bool_count = p.payload()
    bool_count["contracts"][0]["expected_arrivals_by_slot"] = [True]
    with pytest.raises(TypeError, match="expected_arrivals"):
        SourceSynchronizationPlan.from_payload(bool_count)
    release = next(e for e in p.events if e.endpoint == "release" and e.actor_id != "cta.join")
    duplicate = replace(p, events=(*p.events, replace(release, event_id="extra_release")))
    with pytest.raises(ValueError, match="multiple release"):
        SourceSynchronizationPlan.from_payload(duplicate.payload())


def test_wait_one_keeps_latest_group_and_wait_zero_finishes_it():
    f = ready_fixture()
    f.append(1, "mma0", "tl.tileop.wgmma_gemm", operation=True)
    f.append(1, "mma1", "tl.tileop.wgmma_gemm", operation=True)
    f.append(1, "one", "tl.wait_wgmma", (f.literal(1),))
    f.append(1, "zero", "tl.wait_wgmma", (f.literal(0),))
    p = build_source_synchronization_plan(f.source_dag())
    assert p.synchronization_status == "complete", p.unresolved
    events = {e.event_id: e for e in p.events}
    waits = [
        (
            events[e.source_event_id].source_fact_id,
            events[e.target_event_id].source_fact_id,
        )
        for e in p.constraints
        if e.reason == "wgmma_group_wait"
    ]
    assert waits == [("mma0", "one"), ("mma1", "zero")]
    progress = next(
        e
        for e in p.constraints
        if e.reason == "actor_local_advance"
        and events[e.target_event_id].source_fact_id == "mma1"
    )
    assert events[progress.source_event_id].endpoint == "issue"


def test_missing_arrive_or_wrong_count_is_not_a_completed_generation():
    for count in (64,):
        f = ready_fixture()
        f.annotations[0] = replace(f.annotations[0], value_expr_ids=(f.literal(count),))
        p = build_source_synchronization_plan(f.source_dag())
        assert p.synchronization_status == "incomplete"
        assert p.generations[0].release_event_id is None
    f = ready_fixture()
    f.annotations.clear()
    p = build_source_synchronization_plan(f.source_dag())
    assert any("missing_barrier_contract" in x for x in p.unresolved)


def test_unused_final_named_arrival_is_not_fabricated_release():
    f = ready_fixture()
    f.append(1, "notify", "tl.named_barrier_arrive", (f.literal(1), f.literal(256)))
    p = build_source_synchronization_plan(f.source_dag())
    g = next(g for g in p.generations if g.barrier_identity == "named:1")
    assert p.synchronization_status == "complete", p.unresolved
    assert g.status == "unused_partial" and g.release_event_id is None


def test_named_cycle_is_not_complete_even_with_full_arrival_counts():
    f = ready_fixture()
    for actor, own, peer in ((1, 1, 2), (2, 2, 1)):
        f.append(
            actor,
            f"sync{actor}",
            "tirx.tvm_storage_sync",
            (f.literal("shared"), f.literal(own), f.literal(256)),
        )
        f.append(
            actor,
            f"notify{actor}",
            "tl.named_barrier_arrive",
            (f.literal(peer), f.literal(256)),
        )
    p = build_source_synchronization_plan(f.source_dag())
    assert "named_barrier_protocol_blocked" in p.unresolved
    assert p.synchronization_status == "incomplete"


@pytest.mark.parametrize("bootstrap_actor", [1, 2])
def test_named_barrier_same_or_peer_bootstrap_has_unique_event_generations(bootstrap_actor):
    f = ready_fixture()
    f.append(bootstrap_actor, "bootstrap", "tl.named_barrier_arrive", (f.literal(1), f.literal(256)))
    for actor, own, peer in ((1, 1, 2), (2, 2, 1)):
        for iteration in range(2):
            f.append(actor, f"sync{actor}_{iteration}", "tirx.tvm_storage_sync",
                     (f.literal("shared"), f.literal(own), f.literal(256)))
            f.append(actor, f"notify{actor}_{iteration}", "tl.named_barrier_arrive",
                     (f.literal(peer), f.literal(256)))
    p = build_source_synchronization_plan(f.source_dag())
    assert p.synchronization_status == "complete", p.unresolved
    for identity in ("named:1", "named:2"):
        assert len([g for g in p.generations if g.barrier_identity == identity and g.status == "complete"]) == 2
    final = next(g for g in p.generations if g.barrier_identity == "named:1" and g.status == "unused_partial")
    assert final.generation_number == 2 and final.release_event_id is None
    actions = {a.id: a for a in p.actions}
    first = next(g for g in p.generations if g.barrier_identity == "named:1" and g.generation_number == 0)
    assert {actions[e.rsplit(".", 1)[0]].source_fact_id for e in first.arrival_event_ids} == {"bootstrap", "sync1_0"}


def test_nonuniform_nested_actor_condition_is_not_one_lane_sample():
    f = ready_fixture()
    # A source subgroup changes participation; don't count the full actor.
    cond = "subgroup"
    f.exprs.append(
        ValueExpressionFact(
            cond,
            cond,
            f.source,
            f.occ,
            "value",
            "lt",
            "bool",
            "compute",
            ("lane", f.literal(64)),
        )
    )
    r = "nested"
    f.regions = [
        replace(x, child_ids=(*tuple(c for c in x.child_ids if c != "r:wait1"), r))
        if x.id == "side1"
        else replace(x, parent_id=r)
        if x.id == "r:wait1"
        else x
        for x in f.regions
    ]
    f.regions.append(
        SemanticRegionFact(
            r,
            r,
            f.source,
            f.occ,
            "branch",
            "side1",
            control_id="nested_control",
            child_ids=("r:wait1",),
        )
    )
    f.controls.append(
        ControlFact(
            "nested_control",
            "nested_control",
            f.source,
            f.occ,
            "conditional_branch",
            r,
            condition_expr_id=cond,
            true_region_id="r:wait1",
        )
    )
    p = build_source_synchronization_plan(f.source_dag())
    assert any("unsupported_partial_actor_action" in x for x in p.unresolved)


def subset_notice_fixture(*, split=False, mixed_generation=False):
    f = ProtocolFixture()
    f.barrier(256 if split or mixed_generation else 8)
    for actor in (1, 2):
        zero, width = f.literal(0), f.literal(32)
        mod = f"lane_mod_{actor}"
        cond = f"lane_zero_{actor}"
        f.exprs.extend((
            ValueExpressionFact(mod, mod, f.source, f.occ, "value", "floormod", "int32", "compute", ("lane", width)),
            ValueExpressionFact(cond, cond, f.source, f.occ, "value", "eq", "bool", "compute", (mod, zero)),
        ))
        branch = f"lane_branch_{actor}"
        yes, no = f"arrive_yes_{actor}", f"arrive_no_{actor}"
        f.append(actor, yes, "tirx.ptx_arrive_barrier", ("handle",))
        if split:
            f.append(actor, no, "tirx.ptx_arrive_barrier", ("handle",))
        moved = {"r:" + yes, *(('r:' + no,) if split else ())}
        f.regions = [replace(r, child_ids=tuple(x for x in r.child_ids if x not in moved) + (branch,))
                     if r.id == f"side{actor}" else replace(r, parent_id=branch)
                     if r.id in moved else r for r in f.regions]
        f.regions.append(SemanticRegionFact(branch, branch, f.source, f.occ, "branch", f"side{actor}",
                           control_id=branch, child_ids=tuple(sorted(moved))))
        f.controls.append(ControlFact(branch, branch, f.source, f.occ, "conditional_branch", branch,
                           condition_expr_id=cond, true_region_id="r:" + yes,
                           false_region_id="r:" + no if split else None))
        if mixed_generation:
            f.append(actor, f"arrive_all_{actor}", "tirx.ptx_arrive_barrier", ("handle",))
        f.append(actor, f"after_{actor}", None, operation=True)
    f.append(0, "wait_subset", "tl.mbarrier_wait_parity", ("handle", f.literal(0)))
    return f


@pytest.mark.parametrize("split", [False, True])
def test_action_participation_counts_and_mutually_exclusive_arrivals(split):
    p = build_source_synchronization_plan(subset_notice_fixture(split=split).source_dag())
    assert p.synchronization_status == "complete", p.unresolved
    assert len(p.generations) == 1
    arrivals = [a for a in p.actions if a.kind == "mbarrier_arrive"]
    assert sorted(a.contribution_count for a in arrivals) == ([4, 4, 124, 124] if split else [4, 4])
    assert p.generations[0].expected_arrivals == (256 if split else 8)
    assert SourceSynchronizationPlan.from_payload(json.loads(json.dumps(p.payload()))) == p
    events = {e.event_id: e for e in p.events}
    edges = [(events[e.source_event_id].source_fact_id, events[e.target_event_id].source_fact_id)
             for e in p.constraints if e.reason == "actor_local_advance"]
    assert ("arrive_yes_1", "after_1") in edges
    if split:
        assert ("arrive_no_1", "after_1") in edges
        assert ("arrive_yes_1", "arrive_no_1") not in edges
        assert ("arrive_no_1", "arrive_yes_1") not in edges
    malformed = replace(p, actions=tuple(replace(a, contribution_count=128)
                        if a is arrivals[0] else a for a in p.actions))
    with pytest.raises(ValueError, match="contribution"):
        validate_synchronization_plan(malformed)


def test_action_with_mixed_generation_is_not_assigned_by_representative_lane():
    p = build_source_synchronization_plan(subset_notice_fixture(mixed_generation=True).source_dag())
    assert any("nonuniform_barrier_generation" in x for x in p.unresolved)


def test_legacy_synchronization_payload_without_action_subset_still_decodes():
    p = build_source_synchronization_plan(ready_fixture().source_dag())
    payload = p.payload()
    for action in payload["actions"]:
        action.pop("participating_coordinates")
    restored = SourceSynchronizationPlan.from_payload(payload)
    assert restored.synchronization_status == "complete"


def test_partial_work_cannot_enter_via_serialized_contract():
    p = build_source_synchronization_plan(subset_notice_fixture().source_dag())
    malformed = replace(p, actions=tuple(replace(a, participating_coordinates=a.participating_coordinates[:1])
                                        if a.source_fact_id == "after_1" else a for a in p.actions))
    with pytest.raises(ValueError, match="partial actor action"):
        SourceSynchronizationPlan.from_payload(malformed.payload())


def test_one_notification_cannot_choose_lane_dependent_barrier_slot():
    f = ready_fixture()
    f.append(1, "varying_named_barrier", "tl.named_barrier_arrive", ("lane", f.literal(256)))
    p = build_source_synchronization_plan(f.source_dag())
    assert any("nonuniform_sync_arguments" in x for x in p.unresolved)


def test_lane_zero_named_arrival_is_not_counted_like_scalar_mbarrier():
    f = subset_notice_fixture()
    count, number = f.literal(256), f.literal(1)
    f.controls = [replace(c, control_identity="tl.named_barrier_arrive", token_expr_ids=(number, count))
                  if c.id.startswith("arrive_yes") else c for c in f.controls]
    p = build_source_synchronization_plan(f.source_dag())
    assert any("unsupported_partial_actor_action" in x for x in p.unresolved)


def test_event_limit_does_not_claim_unused_tail_is_safe():
    p = build_source_synchronization_plan(ready_fixture().source_dag(), max_events=4)
    assert p.synchronization_status == "incomplete"
    assert "finite_synchronization_event_limit" in p.unresolved


@pytest.mark.parametrize("missing_consumer", [False, True])
def test_free_slot_bootstrap_repeated_parity_and_two_releasing_consumers(
    missing_consumer,
):
    f = ProtocolFixture()
    f.barrier(256)
    for i, parity in enumerate((1, 0, 1, 0)):
        f.append(
            0, f"free_wait{i}", "tl.mbarrier_wait_parity", ("handle", f.literal(parity))
        )
    for actor in (1,) if missing_consumer else (1, 2):
        for i in range(3):
            f.append(
                actor, f"free_arrive{actor}_{i}", "tirx.ptx_arrive_barrier", ("handle",)
            )
    p = build_source_synchronization_plan(f.source_dag())
    assert [g.generation_number for g in p.generations] == [-1, 0, 1, 2]
    assert p.generations[0].bootstrap_source_ids == ("init",)
    assert len({g.generation_id for g in p.generations if g.parity == 0}) == 2
    if missing_consumer:
        assert p.synchronization_status == "incomplete"
        assert all(g.release_event_id is None for g in p.generations[1:])
    else:
        assert p.synchronization_status == "complete", p.unresolved
        assert all(len(g.contributor_domain_ids) == 2 for g in p.generations[1:])


def test_async_without_approved_periodic_coverage_is_rejected_by_formal_entry(
    monkeypatch,
):
    from tilesight_for_tilelang.backends.tilesight_h200 import native

    source = ready_fixture().source_dag()
    monkeypatch.setattr(
        native, "load_official_tilesight", lambda *_: SimpleNamespace(revision="test")
    )
    monkeypatch.setattr(
        native,
        "_model_serial_official_bound",
        lambda *_a, **_kw: pytest.fail("must not use serial fallback"),
    )
    from tilesight_for_tilelang.backends.tilesight_h200.periodic import TileSightPeriodicProjection

    # The new formal entry may attempt source-pipeline lowering. This gate
    # specifically supplies a failed projection and still forbids serial fallback.
    failed = TileSightPeriodicProjection("test", "test", "unsupported", "none", "none", ())
    result = native.model_source_native_latency(source, periodic_projection=failed)
    assert result.status == "unsupported"
    assert "async_projection_pending" in result.reason


def test_serial_policy_owner_rejects_async_for_all_callers(monkeypatch):
    from tilesight_for_tilelang.backends.tilesight_h200 import native

    monkeypatch.setattr(
        native,
        "project_source_work",
        lambda *_a, **_kw: pytest.fail("serial Work must not be requested"),
    )
    result = native._model_serial_official_bound(
        ready_fixture().source_dag(),
        SimpleNamespace(revision="test"),
        parameter_bindings=None,
        buffer_shape_overrides=None,
        scalar_buffer_values=None,
        selection_reason="nested or persistent serial",
        periodic_projection=None,
        execution_region_plan=None,
    )
    assert result.status == "unsupported"
    assert "async_projection_pending" in result.reason
