"""Scalar side effects count participants, not distinct operand addresses."""

from dataclasses import replace

import pytest

from tests.test_workload_values import fixture
from tilesight_for_tilelang.lowering.contracts import WorkDomainOwnership
from tilesight_for_tilelang.lowering.work import TileLangSemanticInterpreter
from tilesight_for_tilelang.source_work import _SemanticWorkFacts
from tilesight_for_tilelang.vnext_schema import (
    ControlFact, SemanticAxisFact, LogicalDomainFact, PrimitiveArgument,
    PrimitiveCallPayload, ValueExpressionFact, VariableDefinitionFact,
)
from tilesight_for_tilelang.workload_values import WorkloadValueResolver


def atomic_fixture(*, threads=128, predicate=None, false_side=False, tile=None, parallel=False):
    f = fixture()
    src, occ = f.source, f.occurrence
    tx_source = replace(src, details={"axis_min": 0})
    f.axes.append(SemanticAxisFact("tx", "tx", tx_source, occ, "renamable_lane", threads,
                                   "thread_binding", binding_tag="threadIdx.x"))
    f.region("thread", kind="loop")
    f.regions[-1] = replace(f.regions[-1], loop_axis_id="tx")
    f.expr("tx_value", "var:renamable_lane", details={"bound_axis_fact_id": "tx"})
    f.expr("zero", "literal", literal=0)
    f.expr("one", "literal", literal=1)
    parent = "thread"
    controls = ()
    if predicate:
        if predicate == "unknown":
            f.expr("cond", "var:unknown_data")
        else:
            f.expr("threshold", "literal", literal=predicate[1])
            f.expr("cond", predicate[0], ("tx_value", "threshold"))
        f.region("yes", parent, "branch")
        f.region("no", parent, "branch")
        controls = (ControlFact("guard", "guard", src, occ, "conditional_branch", parent,
                                condition_expr_id="cond", true_region_id="yes", false_region_id="no"),)
        parent = "no" if false_side else "yes"
    domains = ()
    if tile:
        f.axes.append(SemanticAxisFact("i", "i", tx_source, occ, "element", tile,
                                       "parallel" if parallel else "spatial"))
        if parallel:
            f.region("parallel", parent, "loop")
            f.regions[-1] = replace(f.regions[-1], loop_axis_id="i")
            parent = "parallel"
        domains = (LogicalDomainFact("domain", "domain", src, occ, ("i",), (tile,), "identity"),)
    where = f.region("atomic", parent)
    f.memory("a", where, "atomic", "zero", "one")
    f.operations[-1] = replace(f.operations[-1], kind="atomic", domain_id="domain" if tile else None,
                               primitive_identity=None, call_identity=None, side_effect_status="read_write")
    semantic = replace(f.semantic(), controls=controls, domains=domains)
    return semantic, f.operations[-1]


def interpret(semantic, operation):
    return TileLangSemanticInterpreter().interpret(operation=operation,
        facts=_SemanticWorkFacts(semantic, {}), domain_ownership=WorkDomainOwnership(()))


@pytest.mark.parametrize("threads", [1, 32, 128, 1024])
def test_uniform_address_and_uniform_increment_still_execute_per_lane(threads):
    result = interpret(*atomic_fixture(threads=threads))
    assert result.work.flops == threads
    assert dict(result.work.attrs)["tl.work.logical_elements"] == threads
    assert result.access.value.read_bytes == threads * 4
    assert result.access.value.write_bytes == threads * 4


@pytest.mark.parametrize("predicate,side,expected", [
    (("eq", 0), False, 1), (("eq", 0), True, 127),
    (("lt", 32), False, 32), (("lt", 32), True, 96),
    (("lt", 0), False, 0), (("lt", 128), False, 128),
])
def test_known_predicates_count_only_participating_threads(predicate, side, expected):
    result = interpret(*atomic_fixture(predicate=predicate, false_side=side))
    attrs = dict(result.work.attrs)
    assert attrs["tl.work.participating_threads"] == expected
    assert attrs["tl.work.participation_certainty"] == "exact"
    assert result.work.flops == expected
    assert result.access.value.write_bytes == expected * 4
    assert "guard" in result.compute.evidence[0].semantic_fact_ids


def test_unknown_predicate_is_an_explicit_per_operation_upper_bound():
    result = interpret(*atomic_fixture(predicate="unknown"))
    assert result.work.flops == 128
    attrs = dict(result.work.attrs)
    assert attrs["tl.work.participation_certainty"] == "upper_bound"
    assert attrs["tl.work.participation_policy"] == "unresolved_predicates_all_possible_lanes"
    assert attrs["tl.work.assumption"] == "ideal_atomic_without_contention"


def test_unknown_data_does_not_erase_a_known_lane_guard():
    semantic, operation = atomic_fixture(predicate=("eq", 0))
    src, occ = operation.source, operation.occurrence_ids
    unknown = ValueExpressionFact("data", "data", src, occ, "value", "var:data",
                                  "int32", "reference")
    conjunction = ValueExpressionFact("both", "both", src, occ, "predicate", "and",
                                      "bool", "compute", ("cond", "data"))
    semantic = replace(semantic, expressions=(*semantic.expressions, unknown, conjunction),
        controls=(replace(semantic.controls[0], condition_expr_id="both"),))
    result = interpret(semantic, operation)
    assert result.work.flops == 1
    assert dict(result.work.attrs)["tl.work.participation_certainty"] == "upper_bound"


@pytest.mark.parametrize("parallel", [False, True])
def test_tile_and_parallel_atomics_do_not_multiply_elements_by_threads(parallel):
    result = interpret(*atomic_fixture(tile=256, parallel=parallel))
    assert result.work.flops == 256
    assert dict(result.work.attrs)["tl.work.logical_elements"] == 256


def test_explicit_thread_axis_in_intrinsic_domain_is_not_counted_twice():
    semantic, operation = atomic_fixture(tile=128)
    semantic = replace(semantic, domains=(replace(semantic.domains[0], axis_ids=("tx",)),))
    assert interpret(semantic, operation).work.flops == 128


def test_axis_query_is_identity_bound_and_does_not_leak_to_other_lanes():
    semantic, _ = atomic_fixture(predicate=("eq", 0))
    resolver = WorkloadValueResolver(semantic)
    assert resolver.evaluate("cond", "thread").exact is None
    assert resolver.at_axis_values({"tx": 0}).evaluate("cond", "thread").exact == 1
    assert resolver.at_axis_values({"tx": 1}).evaluate("cond", "thread").exact == 0
    assert resolver.evaluate("cond", "thread").exact is None
    with pytest.raises(ValueError):
        resolver.at_axis_values({"renamable_lane": 0})
    with pytest.raises(ValueError):
        resolver.at_axis_values({"tx": 128})


def test_atomic_return_value_is_preserved_without_recounting_the_call():
    semantic, operation = atomic_fixture()
    src, occ = operation.source, operation.occurrence_ids
    call = ValueExpressionFact("returned", "returned", src, occ, "value",
        "tl.atomic_add_ret_elem_op", "int32", "compute", ("zero", "one"))
    definition = VariableDefinitionFact("saved", "saved", src, occ, "old",
        "bind", "returned", "save", operation.region_id, None)
    reference = ValueExpressionFact("use", "use", src, occ, "value", "var:old",
        "int32", "reference", ("returned",), definition_id="saved")
    operation = replace(operation, value_root_ids=("returned",), primitive_payload=PrimitiveCallPayload(
        "test.atomic/v1", "tl.atomic_add_ret_elem_op",
        (PrimitiveArgument("address", "scalar", ("zero",)), PrimitiveArgument("value", "scalar", ("one",))),
        ("returned",)))
    saved = replace(operation, id="save", kind="arithmetic", value_root_ids=("use",),
                    primitive_payload=None, access_ids=())
    semantic = replace(semantic, operations=(operation, saved),
        expressions=(*semantic.expressions, call, reference), variable_definitions=(definition,))
    index = _SemanticWorkFacts(semantic, {}).value_index
    assert "returned" in index.value_dependencies("use")
    result = interpret(semantic, operation)
    assert result.work.flops == 128
    assert operation.primitive_payload.result_expr_ids == ("returned",)


def test_two_dimensional_thread_domain_counts_joint_predicate():
    semantic, operation = atomic_fixture(threads=32, predicate=("eq", 0))
    src, occ = operation.source, operation.occurrence_ids
    # Preserve the x==0 guard: one participating x lane in each y group.
    y = SemanticAxisFact("ty", "ty", replace(src, details={"axis_min": 0}),
        occ, "other_lane", 8, "thread_binding", binding_tag="threadIdx.y")
    root, *rest = semantic.regions
    region = replace(rest[0], id="y_region", parent_id="root", loop_axis_id="ty",
                     child_ids=("thread",))
    semantic = replace(semantic, axes=(*semantic.axes, y), regions=(
        replace(root, child_ids=("y_region",)), region,
        *(replace(r, parent_id="y_region") if r.id == "thread" else r for r in rest)))
    result = interpret(semantic, operation)
    assert result.work.flops == 8
    assert dict(result.work.attrs)["tl.work.thread_domain_size"] == 256


def test_official_tilesight_consumes_corrected_atomic_count():
    import os
    from tilesight_for_tilelang.backends.tilesight_h200.capabilities import load_official_tilesight
    from tilesight_for_tilelang.backends.tilesight_h200.operation_costs import _bind_operation
    root = os.environ.get("TILESIGHT_SOURCE_ROOT")
    if not root:
        pytest.skip("pinned official TileSight checkout required")
    loaded = load_official_tilesight(root)
    arch = loaded.modules["tilesight.arch.h200_sxm"].H200_SXM().set_to_microbench()
    scalar = interpret(*atomic_fixture(threads=1))
    tiled = interpret(*atomic_fixture(threads=1024))
    first, _ = _bind_operation(scalar, loaded, arch)
    many, _ = _bind_operation(tiled, loaded, arch)
    assert first.status == many.status == "complete"
    a = next(x for x in first.bindings if x.op_class == "atomic_add_ideal")
    b = next(x for x in many.bindings if x.op_class == "atomic_add_ideal")
    assert a.count == 1 and b.count == 1024
    assert b.per_sm_service_s == pytest.approx(a.per_sm_service_s * 1024)
    assert dict(many.source_attrs)["tl.work.participating_threads"] == 1024
