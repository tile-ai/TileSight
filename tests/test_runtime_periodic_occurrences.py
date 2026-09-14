"""Whole-kernel counter allocation uses temporal owners exactly once."""

from dataclasses import replace
from types import SimpleNamespace as NS

import pytest

from tests.test_workload_values import fixture
from tests.test_runtime_source_access_integration import Source
from tilesight_for_tilelang.contracts.model_observation import ObservedExecution, ObservedModelInputs, ObservedTraffic
from tilesight_for_tilelang.model.backends.tilesight.observed_occurrences import periodic_occurrences
from tilesight_for_tilelang.model.backends.tilesight import observed_inputs
from tilesight_for_tilelang.model.graph import synchronization
from tilesight_for_tilelang.vnext_schema import SemanticLoopFact, SemanticAxisFact


def case():
    f = fixture()
    f.expr("zero", "literal", literal=0)
    f.region("loop", kind="loop")
    f.axes.append(SemanticAxisFact("axis", "axis", replace(f.source, details={"axis_min": 0}),
                                  f.occurrence, "i", 128, "serial"))
    f.memory("inner", f.region("inside", "loop"), "read", "zero")
    f.memory("outer", f.region("outside"), "read", "zero")
    semantic = replace(f.semantic(), loops=(SemanticLoopFact("loop", "loop", f.source, f.occurrence,
        "loop", "axis", "pipelined", 128),))
    records = [NS(phase_id="p:" + name, semantic_access_ids=(name,), transport="coalesced_ldst",
                  request_count=4096, l2_bytes_per_phase_occurrence=10) for name in ("inner", "outer")]
    bindings = [NS(phase_id=r.phase_id, semantic_access_ids=r.semantic_access_ids, repetitions=1,
        cache_events_per_phase_occurrence=1, cache_access_name=r.semantic_access_ids[0],
        inner_expansion_factor_for_kernel_report=factor, semantic_placement=placement,
        modeled_occurrence_scope=scope) for r, factor, placement, scope in (
            (records[0], 128, "inner", "once_per_inner_iteration"),
            (records[1], 1, "post_loop", "once_per_outer_tile"))]
    ledger = NS(entries=[NS(axis_fact_id="axis", applied_multiplier_owner="periodic_iteration")])
    return semantic, records, bindings, ledger


def test_inner_and_epilogue_have_different_full_kernel_occurrences():
    semantic, records, bindings, ledger = case()
    counts, proofs, error = periodic_occurrences(semantic, records, bindings, ledger, (4096, 1, 1))
    assert error is None and counts == [524288, 4096]
    assert records[0].request_count == 4096  # Immutable cache slice evidence.
    assert proofs[0]["temporal_factor"] == 128
    assert proofs[1]["source_proofs"][0]["loops"] == []


def test_work_owned_loop_not_multiplied_again():
    semantic, records, bindings, ledger = case()
    ledger.entries[0].applied_multiplier_owner = "work"
    bindings[0].inner_expansion_factor_for_kernel_report = 1
    counts, _, error = periodic_occurrences(semantic, records, bindings, ledger, (4096, 1, 1))
    assert error is None and counts == [4096, 4096]


@pytest.mark.parametrize("predicate", ["zero", "value:inner"])
def test_false_or_data_dependent_access_predicate_is_not_allocated(predicate):
    semantic, records, bindings, ledger = case()
    semantic = replace(semantic, accesses=tuple(replace(a, predicate_expr_id=predicate)
        if a.id == "inner" else a for a in semantic.accesses))
    counts, _, reason = periodic_occurrences(semantic, records, bindings, ledger, (4096, 1, 1))
    assert counts is None and reason == "access_predicate_occurrences_unproved"


@pytest.mark.parametrize("change,reason", [
    ("factor", "cache_and_source_occurrence_factor_mismatch"),
    ("request", "cache_slice_is_not_one_request_per_cta"),
    ("binding", "periodic_cache_binding_missing_or_ambiguous"),
    ("phase", "phase_access_occurrence_domains_differ"),
])
def test_mismatched_proofs_do_not_allocate(change, reason):
    semantic, records, bindings, ledger = case()
    if change == "factor":
        bindings[0].inner_expansion_factor_for_kernel_report = 127
    elif change == "request":
        records[0].request_count *= 2
    elif change == "binding":
        bindings.pop()
    else:
        records[1].phase_id = bindings[1].phase_id = records[0].phase_id
    counts, _, error = periodic_occurrences(semantic, records, bindings, ledger, (4096, 1, 1))
    assert counts is None and error == reason


def test_both_weights_and_normalization_use_full_occurrences(monkeypatch):
    semantic, records, bindings, ledger = case()
    execution = ObservedExecution(grid=(4096, 1, 1), block=(128, 1, 1), cluster=(1, 1, 1),
                                  sm_count=132, capacity_limits=(("blocks", 1),))
    measured = 20 * 4096 * 129
    inputs = ObservedModelInputs("source", "context", "observation", execution=execution,
        traffic=(ObservedTraffic("counter", "l2", "read", "all", measured, "counter", measured, "byte"),))
    source = Source(NS(semantic=semantic), inputs)
    monkeypatch.setattr(observed_inputs, "validate_source", lambda s: s.observed_inputs)
    monkeypatch.setattr(synchronization, "periodic_source_context_digest", lambda *a: "context")
    delta, evidence = observed_inputs.select_memory_demands(source, records, NS(multiplicity=ledger), {}, {}, {},
                                                          cache_bindings=bindings)
    assert delta == {("p:inner", "l2"): 10, ("p:outer", "l2"): 10}
    members = evidence[0]["members"]
    assert members[0]["weight_fraction"] == pytest.approx(128 / 129)
    assert members[1]["weight_fraction"] == pytest.approx(1 / 129)
    assert sum(m["adopted_per_occurrence_bytes"] * m["occurrences"] for m in members) == measured
    assert evidence[0]["source_total_bytes"] == 10 * 4096 * 129
