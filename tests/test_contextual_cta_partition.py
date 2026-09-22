"""Reusable Work is proved independently of unequal finite CTA trip counts."""
from dataclasses import replace

import pytest

from tests.test_contextual_loop_execution import expression, wrap
from tests.test_source_synchronization import ProtocolFixture
from tilesight_for_tilelang.model.graph.cta_execution import (
    _Dependencies, check_contextual_work_preconditions, partition_source_cta_execution,
)
from tilesight_for_tilelang.model.graph.synchronization import build_source_synchronization_plan
from tilesight_for_tilelang.model.values.resolver import WorkloadValueResolver
from tilesight_for_tilelang.vnext_schema import (
    BufferAccessFact, PrimitiveArgument, PrimitiveCallPayload, SemanticAxisFact,
    ValueExpressionFact, VariableDefinitionFact, SemanticRegionFact, ResolvedPhase,
)


def fixture():
    f = ProtocolFixture()
    axis = SemanticAxisFact("cta", "cta", replace(f.source, details={"axis_min": 0}),
                            f.occ, "not_a_kernel_name", 2, "block_binding", binding_tag="blockIdx.x")
    f.semantic = replace(f.semantic, axes=(*f.semantic.axes, axis),
                         launch=replace(f.semantic.launch, grid=(2, 1, 1)))
    # ProtocolFixture is synchronization-only and its memory helper carries a
    # placeholder axis:i. Supply an actual unit spatial axis for Work tests.
    spatial = SemanticAxisFact("axis:i", "axis:i", replace(f.source, details={"axis_min": 0}),
                               f.occ, "element", 1, "spatial")
    f.semantic = replace(f.semantic, axes=(*f.semantic.axes, spatial))
    expression(f, "cta_value", "var:arbitrary", axis="cta")
    expression(f, "count", "add", ("cta_value", f.literal(1)))
    wrap(f, "side0", "time", 2, root="count")
    return f


def analyze(f):
    source = f.source_dag()
    plans = tuple(build_source_synchronization_plan(source, cta_coordinates={"cta": i}) for i in range(2))
    assert all(p.synchronization_status == "complete" for p in plans)
    return source, plans, partition_source_cta_execution(source, synchronization_plans=plans)


def test_unequal_time_counts_reuse_one_work_and_stay_singleton():
    f = fixture()
    source, plans, partition = analyze(f)
    assert check_contextual_work_preconditions(source) == ()
    assert partition.status == "complete", partition.work_context_unresolved
    assert partition.work_context_status == "context_invariant_per_occurrence_work"
    assert [g.member_count for g in partition.groups] == [1, 1]
    assert partition.externally_iterated_axis_ids == ("axis:time",)
    assert partition.constant_time_axis_bounds == ()
    assert [p.checked_occurrences for p in partition.phase_work_proofs
            if p.phase_id == "phase:" + f.ops[0].id] == [3]
    assert [g.representative_coordinates for g in partition.groups] == [p.cta_coordinates for p in plans]
    assert len(partition.execution_plan_digests) == 2


def test_missing_duplicate_and_stale_complete_plans_are_rejected():
    source, plans, _ = analyze(fixture())
    for supplied in (plans[:1], (plans[0], plans[0]),
                     (replace(plans[0], semantic_digest="stale"), plans[1])):
        partition = partition_source_cta_execution(source, synchronization_plans=supplied)
        assert partition.status == "incomplete"
        assert partition.unresolved


def test_supplied_complete_plans_are_consumed_without_rebuilding_sync(monkeypatch):
    source, plans, _ = analyze(fixture())
    def forbidden(*args, **kwargs):
        raise AssertionError("must reuse the supplied execution proof")
    monkeypatch.setattr(
        "tilesight_for_tilelang.model.graph.synchronization.build_source_synchronization_plan", forbidden)
    assert partition_source_cta_execution(source, synchronization_plans=plans).status == "complete"


@pytest.mark.parametrize("fixed", [False, True])
def test_quantity_context_identity_is_checked_and_fixed_none_stays_compatible(monkeypatch, fixed):
    from tests.test_vnext_phase0_contracts import _valid_bundle
    from tilesight_for_tilelang.contracts import content_digest
    from tilesight_for_tilelang.contracts.source.values import QuantityResolution, WorkloadValueAnalysis
    from tilesight_for_tilelang.model.codec import encode_analysis_plan_bundle

    f = fixture()
    if fixed:
        f.semantic = replace(f.semantic, loops=tuple(
            replace(loop, trip_count=2, trip_count_expr_id=None) for loop in f.semantic.loops))
    source = f.source_dag()
    source.bundle = replace(_valid_bundle(), semantic=source.bundle.semantic, resolved_schedule=source.graph)
    # The protocol fixture tests source contracts, not compiled-overlay validity;
    # keep real bundle encoding and context digest computation.
    monkeypatch.setattr("tilesight_for_tilelang.vnext_codec.require_valid_vnext_bundle", lambda b: None)
    records = () if fixed else (QuantityResolution(
        "axis:time", "extent", "time", "count", "count", 2, "maximum_workload", 1, 2),)
    source.quantity_context = WorkloadValueAnalysis("1", "original",
        content_digest(encode_analysis_plan_bundle(source.bundle)), (), records, ())
    plans = tuple(build_source_synchronization_plan(source, cta_coordinates={"cta": i}) for i in range(2))
    assert (plans[0].quantity_context_digest is None) == fixed
    assert partition_source_cta_execution(source, synchronization_plans=plans).status == "complete"
    for digest in (("tampered",) if fixed else (None, "tampered")):
        changed = (replace(plans[0], quantity_context_digest=digest), plans[1])
        result = partition_source_cta_execution(source, synchronization_plans=changed)
        assert result.status == "incomplete"
        assert "contextual_cta_quantity_context_digest_mismatch" in result.unresolved


def test_unknown_matrix_values_and_moving_address_are_not_quantity_roots():
    f = fixture()
    expression(f, "unknown_matrix_value", "var:not_an_input")
    f.ops[0] = replace(f.ops[0], value_root_ids=("unknown_matrix_value",))
    f.accesses = [replace(a, index_root_ids=("cta_value",)) if a.id == f.ops[0].access_ids[0] else a
                  for a in f.accesses]
    _, _, partition = analyze(f)
    assert partition.status == "complete", partition.work_context_unresolved


def test_actual_dynamic_shape_cannot_reuse_normalized_maximum():
    f = fixture()
    aid = f.ops[0].access_ids[0]
    f.accesses = [replace(a, region_shape=(2,),
                         source=replace(a.source, details={"region_shape_expr_ids": ("count",)}))
                  if a.id == aid else a for a in f.accesses]
    source = f.source_dag()
    assert check_contextual_work_preconditions(source) == ()  # Actual comparison is deferred.
    _, _, partition = analyze(f)
    assert partition.status == "incomplete"
    assert any("differs_from_static" in e for e in partition.work_context_unresolved)


def test_unknown_spatial_quantity_is_rejected_before_execution():
    f = fixture()
    f.accesses[0] = replace(f.accesses[0], region_shape=("unbound",))
    assert any("unresolved_work_quantity" in e for e in check_contextual_work_preconditions(f.source_dag()))


def test_definition_identity_is_followed_by_the_central_value_index():
    f = fixture()
    f.semantic = replace(f.semantic, variable_definitions=(VariableDefinitionFact(
        "D", "D", f.source, f.occ, "display", "bind", "count",
        f.ops[0].id, "op_region0", None),))
    expression(f, "reference", "var:display", ("count",))
    f.exprs[-1] = replace(f.exprs[-1], definition_id="D")
    semantic = f.source_dag().bundle.semantic
    assert "cta" in _Dependencies(semantic, WorkloadValueResolver(semantic)).get("reference")[0]
    f.exprs[-1] = replace(f.exprs[-1], operand_ids=())
    with pytest.raises(ValueError, match="definition reference mismatch"):
        source = f.source_dag()
        _Dependencies(source.bundle.semantic, WorkloadValueResolver(source.bundle.semantic)).get("reference")


def test_equal_thread_count_with_different_actual_members_cannot_share_work():
    source, plans, _ = analyze(fixture())
    actor = plans[1].actions[0].actor_id
    domains = tuple(replace(d, participating_coordinates=tuple((lane[0] + 1,) for lane in d.participating_coordinates))
                    if d.actor_id == actor else d for d in plans[1].actor_domains)
    changed = replace(plans[1], actor_domains=domains, actions=tuple(
        replace(a, participating_coordinates=()) if a.actor_id == actor else a for a in plans[1].actions))
    partition = partition_source_cta_execution(source, synchronization_plans=(plans[0], changed))
    assert partition.status == "incomplete"
    assert any("participants_vary" in e for e in partition.work_context_unresolved)


def test_zero_unentered_inner_axis_remains_externally_owned():
    f = fixture()
    wrap(f, "time", "zero", 0, root=f.literal(0))
    wrap(f, "zero", "unentered", 5)
    _, _, partition = analyze(f)
    assert partition.status == "complete", partition.work_context_unresolved
    assert partition.externally_iterated_axis_ids == ("axis:time", "axis:unentered", "axis:zero")
    assert not any(p.phase_id == "phase:" + f.ops[0].id for p in partition.phase_work_proofs)


def test_explicit_numeric_primitive_value_is_not_a_work_quantity():
    f = fixture()
    expression(f, "arbitrary_value", "var:unknown_data")
    f.ops[0] = replace(f.ops[0], primitive_payload=PrimitiveCallPayload(
        "test.numeric/v1", "test.numeric", (PrimitiveArgument("value", "value", ("arbitrary_value",)),)))
    # Numeric inputs are not evaluated merely to establish amount of work.
    assert check_contextual_work_preconditions(f.source_dag()) == ()


def test_state_quantity_uses_before_operation_not_final_actor_state():
    f = fixture()
    counter = replace(f.semantic.buffers[0], id="counter", stable_id="counter",
                      shape=(1,), scope="local", dtype="int32")
    f.semantic = replace(f.semantic, buffers=(*f.semantic.buffers, counter))
    zero, two, three = f.literal(0), f.literal(2), f.literal(3)
    f.accesses.append(BufferAccessFact("counter_read", "counter_read", f.source, f.occ,
        counter.id, "read", (zero,), region_shape=(1,)))
    f.exprs.append(ValueExpressionFact("quantity", "quantity", f.source, f.occ,
        "value", "buffer.load", "int32", "load", access_leaf_id="counter_read"))
    work_access = f.ops[0].access_ids[0]
    f.accesses = [replace(a, region_shape=(2,), source=replace(a.source,
        details={"region_shape_expr_ids": ("quantity",)})) if a.id == work_access else a for a in f.accesses]
    for name, value in (("init_count", two), ("final_count", three)):
        f.append(0, name, "scalar.store", operation=True)
        aid = "access:" + name
        f.accesses.append(BufferAccessFact(aid, aid, f.source, f.occ, counter.id,
            "write", (zero,), value_root_id=value, region_shape=(1,)))
        f.ops[-1] = replace(f.ops[-1], call_identity=None, primitive_payload=None, access_ids=(aid,))
    f.regions = [replace(r, child_ids=("r:init_count", "time", "r:final_count"))
                 if r.id == "side0" else r for r in f.regions]
    _, plans, result = analyze(f)
    assert result.status == "complete", result.work_context_unresolved
    assert all(p.state_writes[-1].value == 3 for p in plans)
    proof = next(p for p in result.phase_work_proofs if p.phase_id == "phase:" + f.ops[0].id)
    assert proof.proof_method == "exact_occurrence_values"


@pytest.mark.parametrize("dynamic", [False, True])
def test_source_entry_work_is_proved_or_rejected_without_inventing_actor_state(dynamic):
    f = fixture()
    root = f.semantic.root_region_id
    region = "entry_region"
    f.regions = [replace(r, child_ids=(region, *r.child_ids)) if r.id == root else r
                 for r in f.regions]
    f.regions.append(SemanticRegionFact(region, region, f.source, f.occ,
                                      "operation", root, operation_id="entry"))
    quantity = "count" if dynamic else f.literal(2)
    f.ops.append(replace(f.ops[0], id="entry", region_id=region, access_ids=(),
                        primitive_payload=PrimitiveCallPayload("test.entry", "test.entry", (
                            PrimitiveArgument("size", "extent", (quantity,), literal=2),))))
    source = f.source_dag()
    source.graph = replace(source.graph, phases=(ResolvedPhase("phase:entry", "actor:generic",
        (region,), candidate_action_ids=("action:entry",)), *source.graph.phases))
    plans = tuple(build_source_synchronization_plan(source, cta_coordinates={"cta": i}) for i in range(2))
    assert all(p.synchronization_status == "complete" for p in plans)
    result = partition_source_cta_execution(source, synchronization_plans=plans)
    if dynamic:
        assert result.status == "incomplete"
        assert "contextual_work_quantity_differs_from_static:entry.argument.size[0]" in result.work_context_unresolved
    else:
        assert result.status == "complete", result.work_context_unresolved
        proof = next(p for p in result.phase_work_proofs if p.phase_id == "phase:entry")
        assert proof.checked_occurrences == 2
        assert proof.proof_method == "structural_invariance"
