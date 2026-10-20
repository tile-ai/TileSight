"""Source-family assembly preserves the existing recursive facts verbatim."""
from dataclasses import replace

import pytest
pytest.importorskip("tilelang")

from conftest import example_request
from tilesight_for_tilelang.entry import resolve
from tilesight_for_tilelang.capture import capture
from tilesight_for_tilelang.translate import translate
from tilesight_for_tilelang.semantics.contracts import BarrierInterpretation
from tilesight_for_tilelang.semantics.dependencies.barrier_input import (
    interpret_barriers, memory_handoff_families,
)
from test_transaction_obligations import seed
from test_transaction_generations import eval_at
from tilesight_for_tilelang.semantics.dependencies.transaction_obligations import collect_transaction_obligations
from tilesight_for_tilelang.semantics.dependencies.barrier_occurrences import arrival_conjunctions
from tilesight_for_tilelang.semantics.dependencies.sync_occurrences import _Index, _Unknown, _tir, _int


@pytest.fixture(scope="module", params=["gemm", "gqa"])
def example(request):
    req = example_request(request.param)
    src = resolve(req)
    captured = capture(src.prim_func, target_arch=req.target_arch,
                       pass_configs=dict(src.pass_configs))
    program = translate(captured, req.bindings)
    return request.param, program, interpret_barriers(program.queue_interpretation)


def test_real_examples_share_exact_original_inventory_and_owners(example):
    name, program, data = example
    queue = program.queue_interpretation
    source = queue.requirements.completions.streams
    assert data.queue is queue
    assert data.transactions.generations.facts.inventory is source.inventory
    assert data.transactions.generations.facts.participants is source.participants
    assert data.memory.candidates.streams.inventory is source.inventory
    assert data.memory.candidates.streams.participants is source.participants
    assert not data.memory.gaps and not data.memory.unassociated
    assert not data.transactions.gaps
    assert len(data.transactions.generations.facts.copies) == (2 if name == "gemm" else 4)
    assert len(data.memory.assignments) == (6 if name == "gemm" else 18)


def test_real_families_retain_all_cases_without_adding_transactions(example):
    name, _, data = example
    families = memory_handoff_families(data)
    assert len(families) == (6 if name == "gemm" else 9)
    assert {id(a) for f in families for a in f.waits} == {
        id(a) for a in data.memory.assignments}
    assert {(id(a), id(c)) for f in families for a, c in f.transaction_cases} == {
        (id(a), id(c)) for a in data.transactions.associations for c in a.cases}
    assert all(a.cohort is f.cohort for f in families for a in f.waits)
    assert all(c.cohort is f.cohort for f in families for _, c in f.transaction_cases)
    # A source transaction may have several slot/boundary cases. No new byte
    # rows are created by producing the family table.
    assert len(data.transactions.obligations) == (4 if name == "gemm" else 8)
    if name == "gqa":
        # Q: two waits. K/V ready: six each (prologue/body or body/drain).
        # K/V free: one producer wait per slot, four in total.
        assert sorted(len(f.waits) for f in families) == [1, 1, 1, 1, 2, 2, 2, 4, 4]
        frees = [f for f in families if f.cohort.target == 256]
        assert len(frees) == 4
        assert all([c.weight for c in f.cohort.contributions] == [128, 128]
                   for f in frees)
        assert sum(c.identity.kind == "named" for c in data.memory.candidates.cohorts) == 2


def small_ledger():
    ledger = collect_transaction_obligations(seed(copies=2, explicit=True))
    # The family-view helper does not inspect or reconstruct queue bindings.
    return BarrierInterpretation(object(), ledger)


def test_explicit_expectation_and_two_copies_remain_three_original_additions():
    data = small_ledger()
    before = data.transactions.obligations
    families = memory_handoff_families(data)
    assert len(families) == 1
    assert data.transactions.obligations is before
    expected = [o for o in before if o.kind == "expected_byte_addition"]
    assert len(expected) == 3
    assert sorted(int(o.amount.aggregate_bytes) for o in expected) == [32, 32, 1024]
    assert all(any(o.association is a for a in data.transactions.associations) for o in before)


def test_unresolved_association_not_hidden_by_empty_family_cases():
    data = small_ledger()
    old = data.transactions.associations[0]
    unresolved = replace(old, cases=(), residual="unresolved-domain", gaps=("local_unknown",))
    ledger = replace(data.transactions, associations=(
        unresolved, *data.transactions.associations[1:]))
    changed = replace(data, transactions=ledger)
    families = memory_handoff_families(changed)
    assert not any(a is unresolved for f in families for a, _ in f.transaction_cases)
    assert changed.transactions.associations[0] is unresolved
    assert changed.transactions.associations[0].residual == "unresolved-domain"
    assert changed.transactions.associations[0].gaps == ("local_unknown",)


def test_cohort_matching_uses_identity_not_equal_fields():
    data = small_ledger()
    association = data.transactions.associations[0]
    case = association.cases[0]
    alien = replace(case.cohort)
    altered = replace(association, cases=(replace(case, cohort=alien),))
    changed = replace(data, transactions=replace(data.transactions, associations=(altered,)))
    assert not any(f.transaction_cases for f in memory_handoff_families(changed))
    assert changed.transactions.associations[0].cases[0].cohort is alien


def test_unassociated_wait_and_source_diagnostics_remain_on_ledger():
    data = small_ledger()
    memory = data.memory
    wait = memory.assignments[0].family
    changed_memory = replace(memory, assignments=(), unassociated=(wait,))
    changed = replace(data, transactions=replace(data.transactions,
        generations=replace(data.transactions.generations, memory=changed_memory)))
    assert not any(f.waits for f in memory_handoff_families(changed))
    assert changed.memory.unassociated == (wait,)
    assert changed.queue is data.queue


def test_case_predicates_and_generations_are_not_evaluated_or_rewritten():
    data = small_ledger()
    original_cases = [c for a in data.transactions.associations for c in a.cases]
    viewed = [c for f in memory_handoff_families(data) for _, c in f.transaction_cases]
    assert {id(c) for c in viewed} == {id(c) for c in original_cases}
    assert all(eval_at(c.generation) == 0 for c in viewed)


def wait_frame(index, family):
    summary = next(s for s in index.streams.summaries if any(f is family for f in s.families))
    return index.frame(summary, family)


def at_ordinal(query, expression, ordinal):
    _, t = _tir()
    value = query.context.analyzer.simplify(t.stmt_functor.substitute(
        expression, {query.q: _int(ordinal)}))
    if str(value.dtype) == "bool":
        # Grid/epoch parameters remain symbolic and retain their source ranges.
        assert query.proves(value) or query.proves(t.Not(value))
        return int(query.proves(value))
    return int(value)


def test_real_wait_generations_join_every_original_contributor(example):
    name, _, data = example
    index = _Index(data.memory.candidates)
    _, t = _tir()
    originals = data.transactions.obligations
    joins = 0
    for family in memory_handoff_families(data):
        for assignment in family.waits:
            query = wait_frame(index, assignment.family)
            generation = query.expr(assignment.generation)
            pieces = arrival_conjunctions(index, query, family.cohort, generation, generation >= 0)
            # Repeated/non-consuming observers do not mutate source counters.
            again = arrival_conjunctions(index, query, family.cohort,
                                         generation, generation >= 0)
            assert len(pieces) == len(again)
            for guard, members in pieces:
                assert len(members) == len(family.cohort.contributions)
                assert all(c is original for (c, _), original in zip(members, family.cohort.contributions))
                assert all(any(piece[0].family is f for f in c.families) for c, piece in members)
                if name == "gqa" and family.cohort.target == 256:
                    assert [c.weight for c, _ in members] == [128, 128]
                    joins += 1
            # Enumeration is a finite test oracle only, never the algorithm.
            for ordinal in range(query.view.bounds[0], query.view.bounds[1]+1):
                expected = at_ordinal(query, generation, ordinal) >= 0
                assert sum(at_ordinal(query, guard, ordinal) for guard, _ in pieces) == int(expected)
    assert data.transactions.obligations is originals
    if name == "gqa":
        assert joins > 4  # fixed/retained alternatives, not four flat arrivals


def split_contributors(*, missing_tail=False, missing_actor=False):
    from test_sync_cohorts import candidates
    from test_sync_facts import barrier, block
    from test_sync_streams import arrive
    from test_sync_cursors import wait
    from test_recursive_kernel_context import binding
    from test_recursive_scalar_state import loop
    _, t = _tir()
    b = barrier("shared_free", 1)
    tx = t.Var("tx", "int32")
    # Same printed variable name is deliberately not source-axis identity.
    a, c, w = (t.Var("k", "int32") for _ in range(3))
    first = t.SeqStmt([arrive(b), loop(a, 3, arrive(b))])
    second = t.SeqStmt([loop(c, 2, arrive(b)), arrive(b)] +
                      ([] if missing_tail else [arrive(b)]))
    if missing_actor:
        second = t.Evaluate(0)
    waiter = loop(w, 4, wait(b, phase=w % 2))
    body = t.IfThenElse(tx < 32, first, t.IfThenElse(tx < 64, second, waiter))
    source = candidates(block([b], binding(tx, "threadIdx.x", 96, body), {b.data: [64]}))
    index = _Index(source)
    cohort, = source.cohorts
    summary, family = next((s, f) for s in index.streams.summaries for f in s.families
                           if f.effect.kind == "wait")
    return index, cohort, index.frame(summary, family)


def test_different_source_splits_form_conjunctions_not_extra_arrivals():
    index, cohort, query = split_contributors()
    _, t = _tir()
    joined = arrival_conjunctions(index, query, cohort, query.q, t.const(True, "bool"))
    assert len(joined) == 4
    for ordinal in range(4):
        active, = [members for guard, members in joined if at_ordinal(query, guard, ordinal)]
        assert len(active) == 2 and sum(c.weight for c, _ in active) == 64
        assert active[0][1][0].family.participants is not active[1][1][0].family.participants


@pytest.mark.parametrize("change", ["missing_tail", "missing_actor"])
def test_required_domain_is_not_shrunk_to_hide_missing_contributions(change):
    index, cohort, query = split_contributors(**{change: True})
    _, t = _tir()
    with pytest.raises(_Unknown, match="barrier_arrival_count_not_satisfied"):
        arrival_conjunctions(index, query, cohort, query.q, t.const(True, "bool"))


def test_overlapping_source_alternatives_are_not_more_contributions():
    index, cohort, query = split_contributors()
    _, t = _tir()
    summary = index.summary(cohort.contributions[0])
    key = (id(summary), id(cohort.identity), cohort.slot, "arrival")
    index.channels[key].append(index.channels[key][0])
    with pytest.raises(_Unknown, match="memory_occurrence_not_unique"):
        arrival_conjunctions(index, query, cohort, query.q, t.const(True, "bool"))
