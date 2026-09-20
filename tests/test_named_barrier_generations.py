"""Named occurrence identity, search completeness, and real reset prerequisites."""
from dataclasses import replace
import json

import pytest

from tests.test_source_synchronization import ready_fixture
from tilesight_for_tilelang.contracts.source.synchronization import (
    CompletionConstraint, PipelineEvent, SourceSynchronizationPlan, SyncAction,
    is_named_barrier_action, validate_synchronization_plan,
)
from tilesight_for_tilelang.model.graph.named_barriers import resolve_named_barriers
from tilesight_for_tilelang.model.graph.synchronization import build_source_synchronization_plan


class Events:
    """Small event input with explicit source issue/wait order; no GPU fixture."""
    def __init__(self):
        self.actions, self.events, self.edges = [], [], []
        self.frontier = {}

    def add(self, name, actor, *, count=2, contribution=1, barrier="named:1", wait=False,
            kind=None):
        kind = kind or ("storage_sync" if wait else "named_arrive")
        action = SyncAction(name, name, name, actor, "root", kind, barrier, 0,
            None, contribution, count, None, (), (name,))
        start = name + (".wait_entry" if wait else ".issue")
        done = name + (".release" if wait else ".completion")
        self.actions.append(action)
        self.events.extend(PipelineEvent(event, name, name, actor, endpoint, (), (name,))
            for event, endpoint in ((start, "wait_entry" if wait else "issue"),
                                    (done, "release" if wait else "completion")))
        self.edges.append(CompletionConstraint(start, done, "action_lifecycle", (name,)))
        if actor in self.frontier:
            self.edges.append(CompletionConstraint(self.frontier[actor], start, "actor_local_advance", (name,)))
        self.frontier[actor] = done if wait else start

    def solve(self, *, reverse=False, **kwargs):
        order = lambda values: tuple(reversed(values)) if reverse else tuple(values)
        return resolve_named_barriers(actions=order(self.actions), events=order(self.events),
            constraints=order(self.edges), generations=(), cta_scope_id="root",
            finite_expansion_complete=True, **kwargs)


def handshake(n=2):
    f = Events()
    f.add("bootstrap", "a")
    for actor, own, peer in (("a", 1, 2), ("b", 2, 1)):
        for i in range(n):
            f.add(f"{actor}.sync.{i}", actor, barrier=f"named:{own}", wait=True)
            f.add(f"{actor}.arrive.{i}", actor, barrier=f"named:{peer}")
    return f


def test_unique_mapping_is_independent_of_actor_and_event_storage_order():
    f = handshake()
    forward, reverse = f.solve(), f.solve(reverse=True)
    assert forward.reason is None
    assert reverse.reason is None
    assert forward.generations == reverse.generations
    assert forward.constraints == reverse.constraints
    assert forward.stats.explored_states > 1
    assert forward.stats.terminal_states == 1
    assert forward.generations[-1].status == "complete"  # sorted by barrier, generation
    assert len([g for g in forward.generations if g.status == "unused_partial"]) == 1
    assert all(e.reason in {"barrier_generation_and_join", "barrier_wait_release"}
               for e in forward.constraints)


def test_join_source_representative_is_independent_of_dynamic_id_hash_order():
    representatives = []
    for left, right in (("aaa", "zzz"), ("zzz", "aaa")):
        f = Events()
        f.add(left, "a")
        f.add(right, "b")
        f.actions = [replace(a, source_fact_id="static:" + a.actor_id,
                            phase_id="phase:" + a.actor_id) for a in f.actions]
        f.events = [replace(e, source_fact_id="static:" + e.actor_id,
                           source_phase_id="phase:" + e.actor_id) for e in f.events]
        result = f.solve()
        assert result.reason is None
        join = result.events[0]
        representatives.append((join.source_fact_id, join.source_phase_id))
        owner = {a.id: a.actor_id for a in f.actions}
        assert [owner[event.rsplit(".", 1)[0]] for event in result.generations[0].arrival_event_ids] == ["a", "b"]
    assert representatives == [("static:a", "phase:a")] * 2


def test_independent_four_groups_have_ambiguous_pairings():
    f = Events()
    for i in range(4):
        f.add(str(i), str(i), count=64, contribution=32)
    result = f.solve()
    assert result.reason == "named_barrier_generation_ambiguous"
    assert not result.generations


def test_ready_batch_cannot_hide_a1_a2_versus_b1_interleaving():
    f = Events()
    f.add("a1", "a")
    f.add("a2", "a")
    f.add("b1", "b")
    assert f.solve().reason == "named_barrier_generation_ambiguous"


@pytest.mark.parametrize("next_expected", [64, 128])
def test_unique_but_unordered_reset_is_rejected_including_partial(next_expected):
    f = Events()
    f.add("arrive", "a", count=64, contribution=64)
    f.add("next", "a", count=next_expected, contribution=64,
          wait=next_expected == 64)
    result = f.solve()
    assert result.reason == "named_barrier_reset_order_unproved:named:1:0:1"
    assert not result.events


def test_uncompleted_non_named_wait_is_a_closed_gate():
    f = Events()
    f.add("mwait", "a", barrier="allocated_buffer", kind="mbarrier_wait", wait=True)
    f.add("after_wait", "a")
    f.add("independent", "b")
    assert f.solve().reason == "named_barrier_protocol_blocked"


def test_budget_exhaustion_never_returns_a_chosen_mapping():
    result = handshake().solve(max_states=1)
    assert result.reason == "named_barrier_state_budget_exhausted"
    assert result.stats.max_states == 1 and result.stats.explored_states == 1
    assert not result.generations


def test_over_arrival_is_not_ignored_as_one_bad_schedule():
    f = Events()
    f.add("too_many", "a", count=32, contribution=64)
    assert f.solve().reason == "named_barrier_generation_over_arrival"


def test_mixed_expected_counts_in_a_generation_are_rejected():
    f = Events()
    f.add("a", "a", count=64, contribution=16)
    f.add("b", "b", count=128, contribution=16)
    assert f.solve().reason == "named_barrier_generation_count_conflict"


def test_protocol_identity_needs_kind_and_canonical_barrier():
    f = Events()
    f.add("named", "a")
    action = f.actions[0]
    assert is_named_barrier_action(action)
    assert not is_named_barrier_action(replace(action, kind="mbarrier_arrive"))
    assert not is_named_barrier_action(replace(action, kind="storage_sync", barrier_identity="cta:shared"))
    assert not is_named_barrier_action(replace(action, barrier_identity="named:01"))


def source_handshake():
    f = ready_fixture()
    f.append(1, "bootstrap", "tl.named_barrier_arrive", (f.literal(1), f.literal(256)))
    for actor, own, peer in ((1, 1, 2), (2, 2, 1)):
        for i in range(2):
            f.append(actor, f"wait{actor}_{i}", "tirx.tvm_storage_sync",
                     (f.literal("shared"), f.literal(own), f.literal(256)))
            f.append(actor, f"arrive{actor}_{i}", "tl.named_barrier_arrive",
                     (f.literal(peer), f.literal(256)))
    return f.source_dag()


def test_contract_roundtrip_and_duplicate_occurrence_rejection():
    plan = build_source_synchronization_plan(source_handshake())
    assert plan.synchronization_status == "complete"
    assert SourceSynchronizationPlan.from_payload(json.loads(json.dumps(plan.payload()))) == plan
    generation = next(g for g in plan.generations if g.barrier_identity == "named:1" and g.generation_number == 0)
    duplicate = replace(generation, arrival_event_ids=(*generation.arrival_event_ids, generation.arrival_event_ids[0]),
                        contributor_domain_ids=(*generation.contributor_domain_ids, generation.contributor_domain_ids[0]))
    with pytest.raises(ValueError, match="duplicate"):
        validate_synchronization_plan(replace(plan,
            generations=tuple(duplicate if g is generation else g for g in plan.generations)))
    with pytest.raises(ValueError, match="reset_order_unproved"):
        validate_synchronization_plan(replace(plan, constraints=tuple(
            e for e in plan.constraints if e.reason != "actor_local_advance")))


def test_public_budget_is_a_reported_incomplete_result():
    plan = build_source_synchronization_plan(source_handshake(), max_named_states=1)
    assert plan.synchronization_status == "incomplete"
    assert "named_barrier_state_budget_exhausted" in plan.unresolved
    assert plan.named_barrier_search.max_states == 1


def test_json_cannot_hide_missing_join_by_downgrading_named_generation():
    plan = build_source_synchronization_plan(source_handshake())
    generation = next(g for g in plan.generations
                      if g.barrier_identity == "named:1" and g.generation_number == 0)
    mutant = replace(plan,
        generations=tuple(replace(g, status="incomplete") if g is generation else g
                          for g in plan.generations),
        constraints=tuple(e for e in plan.constraints if e.target_event_id != generation.release_event_id))
    with pytest.raises(ValueError, match="incomplete named generation"):
        SourceSynchronizationPlan.from_payload(json.loads(json.dumps(mutant.payload())))


def test_complete_non_named_proof_keeps_old_optional_payload_shape():
    plan = build_source_synchronization_plan(ready_fixture().source_dag())
    assert plan.synchronization_status == "complete"
    assert plan.named_barrier_search is None
    assert "named_barrier_search" not in plan.payload()
