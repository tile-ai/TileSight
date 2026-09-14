"""Dynamic accumulator clearing is a source expression, not a truthy string."""
from dataclasses import replace

import pytest

from tests.test_workload_values import fixture
from tilesight_for_tilelang.model.queries.access_effects import instance_access_kind
from tilesight_for_tilelang.model.values.resolver import WorkloadValueResolver
from tilesight_for_tilelang.vnext_schema import PrimitiveArgument, PrimitiveCallPayload, SemanticAxisFact


def clear_fixture(unknown=False):
    f = fixture()
    f.buffers[0] = replace(f.buffers[0], scope="fragment")
    f.axes.append(SemanticAxisFact("k", "k", replace(f.source, details={"axis_min": 0}),
                                   f.occurrence, "renamed_loop", 4, "serial"))
    f.region("loop", kind="loop")
    f.regions[-1] = replace(f.regions[-1], loop_axis_id="k")
    f.expr("zero", "literal", literal=0)
    f.expr("index", "var:label_does_not_matter", details={"bound_axis_fact_id": "k"})
    f.expr("clear", "var:unbound" if unknown else "eq", () if unknown else ("index", "zero"))
    f.memory("acc", f.region("mma", "loop"), "read_write", "zero")
    f.operations[0] = replace(f.operations[0], kind="contraction", primitive_payload=PrimitiveCallPayload(
        "test/v1", "tl.tileop.wgmma_gemm", (
            PrimitiveArgument("accumulator", "read_write", semantic_fact_ids=("acc",)),
            PrimitiveArgument("clear_accum", "control", value_expr_ids=("clear",)),
        ),
    ))
    return f.semantic()


def test_first_iteration_writes_later_iterations_accumulate():
    semantic = clear_fixture()
    query = WorkloadValueResolver(semantic)
    access, operation = semantic.accesses[0], semantic.operations[0]
    assert [instance_access_kind(access, operation, query.at_axis_values({"k": i}))
            for i in range(4)] == ["write", "read_write", "read_write", "read_write"]
    assert access.access_kind == "read_write"


def test_unknown_control_is_not_interpreted_as_true():
    semantic = clear_fixture(unknown=True)
    with pytest.raises(ValueError, match="accumulator_clear_unresolved"):
        instance_access_kind(semantic.accesses[0], semantic.operations[0], WorkloadValueResolver(semantic))


def test_other_operand_is_unaffected_and_constant_contract_is_preserved():
    semantic = clear_fixture()
    access, operation = semantic.accesses[0], semantic.operations[0]
    query = WorkloadValueResolver(semantic).at_axis_values({"k": 0})
    assert instance_access_kind(replace(access, id="lhs", access_kind="read"), operation, query) == "read"
    operation = replace(operation, primitive_payload=replace(operation.primitive_payload, arguments=(
        operation.primitive_payload.arguments[0], PrimitiveArgument("clear_accum", "control", literal=True))))
    assert instance_access_kind(replace(access, access_kind="write"), operation, query) == "write"
