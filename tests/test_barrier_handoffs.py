"""Pure contraction tests: no TileLang, scheduler or GPU is required."""
from dataclasses import replace

import pytest

from tilesight_for_tilelang.semantics.contracts import (
    BarrierHandoff, BarrierHandoffContext, BarrierHandoffLeg, RelationEndpoint,
    SourceRef, SyncIdentity,
)
from tilesight_for_tilelang.semantics.dependencies.barrier_handoffs import contract_handoff


def context():
    return BarrierHandoffContext("main", (("pipeline", "k"),),
                                 object(), object())


def leg(ctx, name, distance=0, event="done", source=None):
    return BarrierHandoffLeg(RelationEndpoint(name, event), distance, ctx,
                             (SourceRef((source or name,)),))


def handoff(ctx, incoming, outgoing, **changes):
    return BarrierHandoff(SyncIdentity(0, SourceRef(("kernel",)), "memory",
                                      allocation=object()),
                          0, (), "g", ctx, tuple(incoming), tuple(outgoing),
                          **changes)


def test_ready_joins_both_copies_for_each_non_consuming_wait():
    ctx = context()
    h = handoff(ctx, (leg(ctx, "A"), leg(ctx, "B")),
                (leg(ctx, "mma0", event="start"), leg(ctx, "mma1", event="start")))
    result = contract_handoff(h)
    assert not result.gaps
    assert {(r.source.operation, r.target.operation) for r in result.relations} == {
        ("A", "mma0"), ("A", "mma1"), ("B", "mma0"), ("B", "mma1")}
    assert all(r.source.event == "done" and r.target.event == "start"
               and r.distance == 0 and r.lag_s == 0 for r in result.relations)
    assert result.handoff is h
    assert result.handoff.context.applicability is ctx.applicability


def test_free_requires_both_consumers_before_both_next_slot_writes():
    ctx = context()
    result = contract_handoff(handoff(ctx, (leg(ctx, "mma0"), leg(ctx, "mma1")),
        (leg(ctx, "A", 3, "start"), leg(ctx, "B", 3, "start"))))
    assert not result.gaps
    assert len(result.relations) == 4
    assert {r.distance for r in result.relations} == {3}
    assert {r.source.operation for r in result.relations} == {"mma0", "mma1"}


def test_named_issue_handoff_does_not_become_completion_order():
    ctx = context()
    result = contract_handoff(handoff(ctx, (leg(ctx, "qk", -1, "start"),),
                                    (leg(ctx, "next_qk", 2, "start"),)))
    assert not result.gaps
    r, = result.relations
    assert r.source.event == "start"
    assert r.distance == 1


def test_finite_conditional_applicability_is_retained_not_evaluated():
    class Condition:
        def __bool__(self):
            raise AssertionError("contraction must not evaluate source conditions")
    domain = Condition()
    ctx = replace(context(), applicability=domain)
    result = contract_handoff(handoff(ctx, (leg(ctx, "source"),),
                                    (leg(ctx, "target", event="start"),)))
    assert not result.gaps
    assert result.handoff.context.applicability is domain
    assert result.handoff.context.coordinate is ctx.coordinate


def test_empty_initial_wait_has_no_fictitious_producer():
    ctx = context()
    result = contract_handoff(handoff(ctx, (), (leg(ctx, "copy", event="start"),),
                                    initially_satisfied=True))
    assert not result.gaps and not result.relations
    assert result.handoff.initially_satisfied


def test_empty_unresolved_wait_is_not_an_initial_token():
    ctx = context()
    result = contract_handoff(handoff(ctx, (), (leg(ctx, "copy", event="start"),)))
    assert result.gaps == ("barrier_handoff_predecessors_not_resolved",)
    assert not result.relations


def test_preloop_priming_is_a_real_predecessor_not_declaration_state():
    ctx = context()
    h = handoff(ctx, (leg(ctx, "prime", event="start"),),
                (leg(ctx, "qk", event="start"),))
    assert len(contract_handoff(h).relations) == 1
    result = contract_handoff(replace(h, initially_satisfied=True))
    assert result.gaps == ("barrier_handoff_initial_state_has_predecessors",)
    assert not result.relations


def test_unresolved_contributor_never_leaves_a_partial_conjunction():
    ctx = context()
    result = contract_handoff(handoff(ctx, (leg(ctx, "one_consumer"),),
        (leg(ctx, "overwrite", 2, "start"),), gaps=("other_consumer_uninterpreted",)))
    assert result.gaps == ("other_consumer_uninterpreted",)
    assert not result.relations


@pytest.mark.parametrize("difference", ["launch", "scope", "coordinate", "applicability", "equal"])
def test_foreign_context_cannot_be_composed_even_if_equal_looking(difference):
    ctx = context()
    changes = {"launch": "other"} if difference == "launch" else (
        {"scope": (("pipeline", "other"),)} if difference == "scope" else (
        {difference: object()} if difference in ("coordinate", "applicability") else {}))
    alien = replace(ctx, **changes)
    result = contract_handoff(handoff(ctx, (leg(ctx, "source"),),
                                    (leg(alien, "target", event="start"),)))
    assert result.gaps == ("barrier_handoff_leg_context_mismatch",)
    assert not result.relations


@pytest.mark.parametrize("missing", ["coordinate", "applicability"])
def test_unresolved_context_is_local_diagnostic(missing):
    ctx = replace(context(), **{missing: None})
    result = contract_handoff(handoff(ctx, (leg(ctx, "source"),),
                                    (leg(ctx, "target", event="start"),)))
    assert result.gaps == ("barrier_handoff_context_not_resolved",)
    assert not result.relations


@pytest.mark.parametrize("distance", [True, 1.5, "k+1", None])
def test_no_distance_coercion_or_symbolic_solver(distance):
    ctx = context()
    result = contract_handoff(handoff(ctx, (leg(ctx, "source", distance),),
                                    (leg(ctx, "target", event="start"),)))
    assert result.gaps == ("barrier_handoff_leg_distance_not_resolved",)
    assert not result.relations


def test_signed_composed_distances_preserve_all_contributors():
    ctx = context()
    result = contract_handoff(handoff(ctx, (leg(ctx, "source"), leg(ctx, "shifted", -2)),
        (leg(ctx, "later", 1, "start"), leg(ctx, "earlier", -1, "start"))))
    assert not result.gaps
    assert {(r.source.operation, r.target.operation, r.distance)
            for r in result.relations} == {
        ("source", "later", 1), ("source", "earlier", -1),
        ("shifted", "later", -1), ("shifted", "earlier", -3)}


def test_duplicate_paths_merge_provenance_not_count_source_effects():
    ctx = context()
    h = handoff(ctx, (leg(ctx, "source", source="arrival"),
                     leg(ctx, "source", source="transaction_completion")),
                (leg(ctx, "target", event="start"),))
    result = contract_handoff(h)
    r, = result.relations
    assert r.sources == (SourceRef(("arrival",)), SourceRef(("target",)),
                         SourceRef(("transaction_completion",)))
    assert len(h.incoming) == 2  # upstream accounting has not been edited


@pytest.mark.parametrize("field,value", [
    ("slot", 1), ("generation", "g+2"), ("epoch", (object(),)),
    ("identity", SyncIdentity(1, SourceRef(("kernel",)), "memory", allocation=object())),
])
def test_equal_edges_do_not_merge_distinct_handoffs(field, value):
    ctx = context()
    original = handoff(ctx, (leg(ctx, "source"),), (leg(ctx, "target", event="start"),))
    other = replace(original, **{field: value})
    a, b = contract_handoff(original), contract_handoff(other)
    assert a.handoff is original and b.handoff is other
    assert a.handoff is not b.handoff
    assert a.relations == b.relations  # identity/domain remain in their envelopes
    assert a != b and len({a, b}) == 2


def test_equal_edges_with_different_applicability_keep_distinct_envelopes():
    contexts = (context(), context())
    results = [contract_handoff(handoff(c, (leg(c, "source"),),
                                       (leg(c, "target", event="start"),)))
               for c in contexts]
    assert results[0].relations == results[1].relations
    assert results[0] != results[1] and len(set(results)) == 2


def test_unused_completed_barrier_does_not_create_work():
    ctx = context()
    result = contract_handoff(handoff(ctx, (leg(ctx, "copy"),), ()))
    assert not result.gaps and not result.relations
