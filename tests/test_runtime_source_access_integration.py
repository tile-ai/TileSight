"""Runtime demand allocation includes source-only address reads exactly once."""

from dataclasses import dataclass, replace
from types import SimpleNamespace as NS

import pytest

from tests.test_source_dependency_closure import indirect
from tilesight_for_tilelang.contracts.model_observation import (
    ObservedCacheCounts,
    ObservedExecution,
    ObservedModelInputs,
    ObservedTraffic,
)
from tilesight_for_tilelang.model.backends.tilesight import memory_costs, observed_inputs
from tilesight_for_tilelang.model.graph import synchronization


@dataclass(frozen=True)
class Source:
    bundle: object
    observed_inputs: object


def setup_case(monkeypatch, *, derived=False, disposition="work"):
    facts = indirect()
    # The address read remains outside the operation's explicit operands.
    facts.accesses[:] = [replace(a, requested_transport="scalar_ldst") for a in facts.accesses]
    semantic = facts.semantic()
    assert semantic.operations[0].access_ids == ("data",)
    execution = ObservedExecution(grid=(8, 1, 1), block=(128, 1, 1),
                                  cluster=(1, 1, 1), sm_count=132,
                                  capacity_limits=(("blocks", 1),))
    inputs = ObservedModelInputs(
        "source", "context", "observation", execution=execution,
        traffic=() if derived else (ObservedTraffic("read", "l2", "read", "all", 512, "counter", 512, "byte"),),
        cache_counts=(ObservedCacheCounts("counts", 4, 20, "hit", "total"),) if derived else (),
    )
    source = Source(NS(semantic=semantic), inputs)
    work = NS(accounting_dispositions=(NS(semantic_operation_id="op:data", phase_id="phase", disposition=disposition),),
              domain_ownership=None, interpreted_operations=(), multiplicity=NS(entries=[]))
    monkeypatch.setattr(memory_costs.PhaseFactIndex, "build", lambda _: NS(direct_phase_ids_for_semantic_fact=lambda _: ("phase",)))
    monkeypatch.setattr(memory_costs, "project_source_access_footprint",
                        lambda *a, **k: NS(access_footprints=(("read", "global", "int32", 4),)))
    projections = memory_costs._standalone_access_projections(
        source, work, parameter_bindings=None, buffer_shape_overrides=None, scalar_buffer_values=None)
    extra = memory_costs._standalone_global_cache_accesses(source, projections)
    # Main access has a separate cache owner in the very same phase.
    main = NS(semantic_access_ids=("data",), phase_id="phase", transport="coalesced_ldst",
              request_count=8, l2_bytes_per_phase_occurrence=12)
    monkeypatch.setattr(observed_inputs, "validate_source", lambda s: s.observed_inputs)
    monkeypatch.setattr(synchronization, "periodic_source_context_digest", lambda *a: "context")
    return source, work, extra, main


@pytest.mark.parametrize("derived", [False, True])
def test_address_read_and_main_access_share_phase_not_cost_owner(monkeypatch, derived):
    source, work, extra, main = setup_case(monkeypatch, derived=derived)
    assert len(extra) == 1 and extra[0].semantic_access_ids == ("address",)
    delta, evidence = observed_inputs.select_memory_demands(source, (*extra, main), work, {}, {}, {})
    group = evidence[0]
    assert group["status"] == "applied"
    members = {tuple(m["access_ids"]): m for m in group["members"]}
    assert set(members) == {("address",), ("data",)}
    assert members[("address",)]["occurrences"] == members[("data",)]["occurrences"] == 8
    assert members[("address",)]["adopted_kernel_bytes"] == 128
    assert members[("data",)]["adopted_kernel_bytes"] == 384
    assert group["allocated_total_bytes"] == 512
    # Original per-CTA 4+12, observed per-CTA 16+48: one summed phase delta.
    assert delta == {("phase", "l2"): 48}
    assert extra[0].l2_bytes_per_phase_occurrence == 4 and main.l2_bytes_per_phase_occurrence == 12


def test_missing_or_duplicate_address_owner_is_explicitly_rejected(monkeypatch):
    source, work, extra, main = setup_case(monkeypatch)
    for records, reason in (((main,), "global_access_scope_not_complete"),
                            ((*extra, *extra, main), "cache_access_has_multiple_owners")):
        delta, evidence = observed_inputs.select_memory_demands(source, records, work, {}, {}, {})
        assert not delta and evidence[0]["reason"] == reason


def test_disabled_address_read_is_not_resurrected_by_feedback(monkeypatch):
    source, work, extra, main = setup_case(monkeypatch, disposition="predicate_disabled")
    assert not extra
    delta, evidence = observed_inputs.select_memory_demands(source, (main,), work, {}, {}, {})
    assert not delta and evidence[0]["reason"] == "global_access_scope_not_complete"


def test_unknown_address_transport_keeps_derived_counter_report_only(monkeypatch):
    source, work, extra, main = setup_case(monkeypatch, derived=True)
    semantic = source.bundle.semantic
    semantic = replace(semantic, accesses=tuple(replace(a, requested_transport=None) if a.id == "address" else a for a in semantic.accesses))
    source = replace(source, bundle=NS(semantic=semantic))
    delta, evidence = observed_inputs.select_memory_demands(source, (*extra, main), work, {}, {}, {})
    assert not delta and evidence[0]["reason"] == "unclassified_global_read_counter_contributor"


def test_external_iteration_without_count_proof_is_not_allocated(monkeypatch):
    source, work, extra, main = setup_case(monkeypatch)
    work.multiplicity.entries = [NS(applied_multiplier_owner="finite_region")]
    delta, evidence = observed_inputs.select_memory_demands(source, (*extra, main), work, {}, {}, {})
    assert not delta and evidence[0]["reason"] == "cache_request_count_excludes_external_occurrences"


def test_no_observation_leaves_pure_model_untouched(monkeypatch):
    source, work, extra, main = setup_case(monkeypatch)
    source = replace(source, observed_inputs=None)
    assert observed_inputs.select_memory_demands(source, (*extra, main), work, {}, {}, {}) == ({}, ())
