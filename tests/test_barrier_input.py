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
