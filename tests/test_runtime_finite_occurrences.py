"""Finite workload owners normalize observed bytes once, with proof identities."""
from dataclasses import dataclass, replace

import pytest

from tests.test_runtime_periodic_occurrences import case
from tests.test_vnext_phase0_contracts import _valid_bundle
from tilesight_for_tilelang.contracts import content_digest
from tilesight_for_tilelang.contracts.model_observation import (
    ObservedExecution,
    ObservedModelInputs,
    ObservedTraffic,
)
from tilesight_for_tilelang.contracts.schema.bundle import AnalysisPlanBundle
from tilesight_for_tilelang.contracts.schema.graph import ResolvedPhase
from tilesight_for_tilelang.contracts.source.access import (
    PipelineAccessInstance,
    SourcePipelineDataProof,
)
from tilesight_for_tilelang.contracts.source.pipeline import (
    PipelineInstance,
    SourceEventPhaseProjection,
    SourcePhaseCoverage,
)
from tilesight_for_tilelang.contracts.source.synchronization import (
    SourceSynchronizationPlan,
)
from tilesight_for_tilelang.contracts.source.work import (
    SourceWorkPhase,
    SourceWorkProjection,
)
from tilesight_for_tilelang.contracts.work.facts import (
    AccessProjectionSet,
    InterpretedWork,
    LogicalWorkSpec,
    WorkDomainOwnership,
    WorkEvidence,
    WorkFacet,
)
from tilesight_for_tilelang.contracts.work.topology import (
    MultiplicityLedger,
    MultiplicityLedgerEntry,
)
from tilesight_for_tilelang.model.backends.tilesight import observed_inputs
from tilesight_for_tilelang.model.backends.tilesight import source_occurrences as module
from tilesight_for_tilelang.model.backends.tilesight.observed_occurrences import (
    finite_occurrences,
)


@dataclass(frozen=True)
class Source:
    bundle: object
    observed_inputs: object = None
    quantity_context: object = None

    @property
    def graph(self):
        return self.bundle.resolved_schedule


def setup(monkeypatch):
    semantic, records, bindings, _ = case()
    for item in (*records, *bindings):
        item.payload_bytes_per_request = 16
    semantic = replace(semantic, launch=replace(semantic.launch, grid=(4096, 1, 1)))
    graph = replace(_valid_bundle().resolved_schedule, phases=tuple(
        ResolvedPhase("p:" + name, "actor", (region,), candidate_action_ids=("action:" + name,))
        for name, region in (("inner", "inside"), ("outer", "outside"))))
    source = Source(AnalysisPlanBundle(semantic, resolved_schedule=graph))
    # This fixture tests proof consumption, not extraction/bundle postconditions.
    monkeypatch.setattr(module, "encode_analysis_plan_bundle", lambda b: {"semantic": b.semantic, "graph": b.resolved_schedule})
    ledger = MultiplicityLedger((MultiplicityLedgerEntry("time", "axis", {"kind": "whole_axis"},
        128, "persistent_assignment", (), ("axis",)),))
    operations = []
    for name in ("inner", "outer"):
        op_id = "op:" + name
        evidence = (WorkEvidence("evidence:" + name, (op_id,), (op_id, name),
                                 "source global footprint", "bytes_per_phase_occurrence", "exact"),)
        operations.append(InterpretedWork(op_id,
            WorkFacet("compute", "complete", LogicalWorkSpec("tl.work/v1", "transfer", 0, 16, (), (op_id,)), evidence),
            WorkFacet("access", "complete", AccessProjectionSet(("global",), 16, 0,
                (("read", "global", "float32", 16),)), evidence)))
    work = SourceWorkProjection(WorkDomainOwnership(()), ledger, tuple(operations), tuple(
        SourceWorkPhase("p:" + name, (op.operation_id,), (op,))
        for name, op in zip(("inner", "outer"), operations)), ())
    sync = SourceSynchronizationPlan(content_digest(semantic), content_digest(graph), (), True,
        (), (), (), (), (), (), (), (), (), "complete")
    nodes = tuple(PipelineInstance(f"{name}:{i}", "p:" + name, "op:" + name, "actor", "work",
        (("axis", i),) if name == "inner" else (), (), True)
        for name, count in (("inner", 128), ("outer", 1)) for i in range(count))
    synthetic = PipelineInstance("synthetic", "p:inner", "none", "cta.join", "generation", (), (), False)
    projection = SourceEventPhaseProjection(content_digest(semantic), content_digest(graph), content_digest(sync),
                                           (*nodes, synthetic), (), ())
    coverage = tuple(SourcePhaseCoverage("p:" + name, "event_instances", tuple(n.id for n in nodes if n.source_phase_id == "p:" + name), ())
                     for name in ("inner", "outer"))
    accesses = tuple(PipelineAccessInstance(n.id, n.source_phase_id, n.source_fact_id.removeprefix("op:"), "buf", "actor", "read", ((0, 1),), True) for n in nodes)
    data = SourcePipelineDataProof(accesses, (), (), (), "complete", content_digest(projection))
    result = module.build_source_occurrence_projection(source, work, sync, projection, coverage, data, grid=(4096, 1, 1))
    return source, work, sync, projection, coverage, data, result, records, bindings


def test_actual_finite_instances_supply_full_counts_without_cache_factor_twice(monkeypatch):
    _, work, _, _, _, _, result, records, bindings = setup(monkeypatch)
    counts, proof, reason = finite_occurrences(records, bindings, work, result, result.grid,
        source_digest=result.source_digest, context_digest=result.context_digest)
    assert reason is None and counts == [128 * 4096, 4096]
    assert len(result.accesses) == 2  # Synthetic synchronization is not work.
    assert proof[0]["factor_application"].endswith("not multiplied again")
    assert records[0].request_count == 4096


@pytest.mark.parametrize("change,reason", [
    ("data", "proof_incomplete"), ("identity", "identity_mismatch"),
    ("coverage", "phase_coverage_incomplete"), ("access", "global_access_coverage_incomplete"),
    ("work", "axis_already_owned_by_work"),
])
def test_unproved_or_duplicate_accounting_cannot_authorize_counts(monkeypatch, change, reason):
    source, work, sync, projection, coverage, data, *_ = setup(monkeypatch)
    if change == "data": data = replace(data, status="incomplete")
    if change == "identity": data = replace(data, projection_digest="other")
    if change == "coverage": coverage = coverage[:1]
    if change == "access": data = replace(data, accesses=data.accesses[1:])
    if change == "work": work = replace(work, multiplicity=MultiplicityLedger((replace(work.multiplicity.entries[0], applied_multiplier_owner="work"),)))
    with pytest.raises(ValueError, match=reason):
        module.build_source_occurrence_projection(source, work, sync, projection, coverage, data, grid=(4096, 1, 1))


@pytest.mark.parametrize("change,reason", [
    ("context", "finite_occurrence_context_mismatch"),
    ("grid", "finite_occurrence_grid_mismatch"),
    ("request", "cache_slice_is_not_one_request_per_cta"),
    ("repetitions", "cache_slice_is_not_one_request_per_cta"),
    ("events", "cache_slice_is_not_one_request_per_cta"),
    ("factor", "cache_occurrence_scope_mismatch"),
    ("record_payload", "finite_cache_payload_work_mismatch"),
    ("binding_payload", "finite_cache_payload_work_mismatch"),
    ("binding", "finite_cache_binding_missing_or_ambiguous"),
    ("scope", "cache_occurrence_scope_mismatch"),
])
def test_finite_contract_retains_cache_slice_and_context_guards(monkeypatch, change, reason):
    _, work, _, _, _, _, result, records, bindings = setup(monkeypatch)
    grid, context = result.grid, result.context_digest
    if change == "context": context = "different"
    if change == "grid": grid = (8, 1, 1)
    if change == "request": records[0].request_count *= 128
    if change == "repetitions": bindings[0].repetitions = 2
    if change == "events": bindings[0].cache_events_per_phase_occurrence = 2
    if change == "factor": bindings[0].inner_expansion_factor_for_kernel_report = 0
    if change == "record_payload": records[0].payload_bytes_per_request *= 128
    if change == "binding_payload": bindings[0].payload_bytes_per_request *= 128
    if change == "binding": bindings = []
    if change == "scope": bindings[0].modeled_occurrence_scope = "once_per_outer_tile"
    counts, _, error = finite_occurrences(records, bindings, work, result, grid,
        source_digest=result.source_digest, context_digest=context)
    assert counts is None and error == reason


@pytest.mark.parametrize("factor", [1, 64, 127, 128])
@pytest.mark.parametrize("finite_count", [64, 128])
def test_cache_report_factor_is_not_the_finite_temporal_owner(monkeypatch, factor, finite_count):
    _, work, _, _, _, _, result, records, bindings = setup(monkeypatch)
    result = replace(result, accesses=tuple(
        replace(a, class_counts=(("uniform", finite_count),), kernel_count=finite_count * 4096)
        if a.access_id == "inner" else a for a in result.accesses))
    bindings[0].inner_expansion_factor_for_kernel_report = factor
    counts, proof, reason = finite_occurrences(records, bindings, work, result, result.grid,
        source_digest=result.source_digest, context_digest=result.context_digest)
    assert reason is None and counts == [finite_count * 4096, 4096]
    assert proof[0]["cache_report_expansion_factor"] == factor
    payload_proof = proof[0]["slice_payload_proof"]
    assert payload_proof["payload_bytes_per_request"] == 16
    assert payload_proof["access_id"] == "inner"
    assert payload_proof["phase_work_digest"] == content_digest(work.phases[0])
    assert payload_proof["access_work_digest"] == content_digest(work.phases[0].operations[0].access)
    # Cache service bytes are deliberately different from source payload bytes.
    assert records[0].l2_bytes_per_phase_occurrence == 10


@pytest.mark.parametrize("change", ["missing", "evidence", "multi_footprint", "multi_operation", "multi_access", "unknown"])
def test_nonunique_or_unknown_work_payload_cannot_authorize_feedback(monkeypatch, change):
    _, work, _, _, _, _, result, records, bindings = setup(monkeypatch)
    phase = work.phases[0]
    op = phase.operations[0]
    if change == "missing":
        phase = replace(phase, operations=())
    elif change == "evidence":
        op = replace(op, access=replace(op.access, evidence=(replace(op.access.evidence[0], semantic_fact_ids=(op.operation_id,)),)))
        phase = replace(phase, operations=(op,))
    elif change == "multi_footprint":
        op = replace(op, access=replace(op.access, value=AccessProjectionSet(("global",), 32, 0,
            (("read", "global", "float32", 16),) * 2)))
        phase = replace(phase, operations=(op,))
    elif change == "multi_operation":
        phase = replace(phase, operations=(op, op))
    elif change == "multi_access":
        records[0].semantic_access_ids = bindings[0].semantic_access_ids = ("inner", "other")
        result = replace(result, accesses=(*result.accesses, replace(result.accesses[0], access_id="other")))
    elif change == "unknown":
        from tilesight_for_tilelang.contracts.core import Diagnostic
        op = replace(op, access=WorkFacet("access", "symbolic",
            AccessProjectionSet(("global",), None, None, unproved_access_ids=("inner",)),
            (replace(op.access.evidence[0], proof_kind="symbolic"),),
            (Diagnostic("unknown", "warning", "unknown shape"),)))
        phase = replace(phase, operations=(op,))
    work = replace(work, phases=(phase, work.phases[1]))
    result = replace(result, source_work_digest=content_digest(work), accesses=tuple(
        replace(a, phase_work_digest=content_digest(phase)) if a.phase_id == phase.phase_id else a
        for a in result.accesses))
    assert finite_occurrences(records, bindings, work, result, result.grid,
        source_digest=result.source_digest, context_digest=result.context_digest)[2] == "finite_cache_payload_source_mapping_unproved"


@pytest.mark.parametrize("cache_factor", [1, 128])
def test_existing_persistent_assignment_label_can_use_proved_finite_counts(monkeypatch, cache_factor):
    source, work, _, _, _, _, result, records, bindings = setup(monkeypatch)
    bindings[0].inner_expansion_factor_for_kernel_report = cache_factor
    measured = 20 * 4096 * 129
    execution = ObservedExecution(result.grid, (128, 1, 1), (1, 1, 1), 132, (("blocks", 1),))
    inputs = ObservedModelInputs(result.source_digest, result.context_digest, "original-observation", execution,
        traffic=(ObservedTraffic("read", "l2", "read", "all", measured, "counter", measured, "byte"),))
    source = replace(source, observed_inputs=inputs)
    monkeypatch.setattr(observed_inputs, "validate_source", lambda s: s.observed_inputs)
    deltas, evidence = observed_inputs.select_memory_demands(source, records, work, {}, {}, {},
        cache_bindings=bindings, source_occurrences=result)
    assert deltas == {("p:inner", "l2"): 10, ("p:outer", "l2"): 10}
    assert evidence[0]["allocated_total_bytes"] == measured
    assert sum(m["adopted_per_occurrence_bytes"] * m["occurrences"] for m in evidence[0]["members"]) == measured
    rejected, why = observed_inputs.select_memory_demands(source, records, work, {}, {}, {}, cache_bindings=bindings)
    assert not rejected and why[0]["reason"] == "cache_request_count_excludes_external_occurrences"


def test_successful_periodic_proof_conflicting_with_finite_counts_is_rejected(monkeypatch):
    source, work, _, _, _, _, result, records, bindings = setup(monkeypatch)
    work = replace(work, multiplicity=MultiplicityLedger((replace(work.multiplicity.entries[0],
        applied_multiplier_owner="periodic_iteration"),)))
    result = replace(result, source_work_digest=content_digest(work),
        multiplicity_digest=content_digest(work.multiplicity), accesses=tuple(
            replace(a, class_counts=(("uniform", 64),), kernel_count=64 * 4096)
            if a.access_id == "inner" else a for a in result.accesses))
    from tilesight_for_tilelang.model.backends.tilesight.observed_occurrences import (
        periodic_occurrences,
    )
    counts, _, reason = periodic_occurrences(source.bundle.semantic, records, bindings, work.multiplicity, result.grid)
    assert reason is None and counts == [128 * 4096, 4096]
    execution = ObservedExecution(result.grid, (128, 1, 1), (1, 1, 1), 132, (("blocks", 1),))
    inputs = ObservedModelInputs(result.source_digest, result.context_digest, "observation", execution,
        traffic=(ObservedTraffic("read", "l2", "read", "all", 1000, "counter", 1000, "byte"),))
    source = replace(source, observed_inputs=inputs)
    monkeypatch.setattr(observed_inputs, "validate_source", lambda s: s.observed_inputs)
    deltas, evidence = observed_inputs.select_memory_demands(source, records, work, {}, {}, {},
        cache_bindings=bindings, source_occurrences=result)
    assert deltas == {} and evidence[0]["reason"] == "finite_periodic_occurrence_conflict"


def test_class_weighting_and_context_contract_cannot_claim_uniform_work(monkeypatch):
    _, work, _, _, _, _, result, records, bindings = setup(monkeypatch)
    classes = (replace(result.classes[0], class_id="a", multiplicity=16),
               replace(result.classes[0], class_id="b", multiplicity=116))
    entries = tuple(replace(a, class_counts=(("a", 125), ("b", 124)), kernel_count=16384,
                          instance_domain_digests=(("a", "domain-a"), ("b", "domain-b"))) for a in result.accesses)
    weighted = replace(result, grid=(132,), classes=classes, accesses=entries)
    for record in records: record.request_count = 132
    counts, _, reason = finite_occurrences(records, bindings, work, weighted, (132, 1, 1),
        source_digest=weighted.source_digest, context_digest=weighted.context_digest)
    assert reason is None and counts == [16384, 16384]
    with pytest.raises(ValueError, match="conservation"):
        replace(weighted, accesses=(replace(entries[0], kernel_count=132 * 125), entries[1]))
    incompatible = replace(weighted, accesses=(replace(entries[0], phase_work_digest="different-work"), entries[1]))
    assert finite_occurrences(records, bindings, work, incompatible, (132,),
        source_digest=weighted.source_digest, context_digest=weighted.context_digest)[2] == "finite_occurrence_phase_work_context_mismatch"
