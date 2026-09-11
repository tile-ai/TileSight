"""Pure expression sharing must preserve value and effect boundaries."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from tests.test_semantic_values import sample
from tilesight_for_tilelang.compute_expression_graph import (
    build_compute_expression_graph,
)
from tilesight_for_tilelang.lowering.work import _expression_histogram
from tilesight_for_tilelang.semantic_values import SemanticValueIndex
from tilesight_for_tilelang.vnext_schema import BufferAccessFact


def repeated():
    semantic = sample()
    a, one, add = semantic.expressions[:3]
    a = replace(a, source=replace(a.source, details={"bound_axis_fact_id": "axis:x"}))
    second = replace(add, id="add2", stable_id="add2")
    root = replace(
        add, id="root", stable_id="root", opcode="mul", operand_ids=(add.id, second.id)
    )
    op = replace(semantic.operations[1], id="op", value_root_ids=(root.id,))
    return replace(
        semantic,
        expressions=(a, one, add, second, root),
        operations=(op,),
        variable_definitions=(),
    )


def graph(semantic):
    values = SemanticValueIndex(semantic)
    op = semantic.operations[0]
    return build_compute_expression_graph(values, op.id, op.value_root_ids)


def test_repeated_pure_computation_cost_once_and_explanation():
    semantic = repeated()
    before = repr(semantic)
    g = graph(semantic)
    mapping = dict(g.occurrence_to_representative)
    assert mapping["add"] == mapping["add2"]
    evidence = {}
    facts = SimpleNamespace(
        semantic=semantic,
        expressions={e.id: e for e in semantic.expressions},
        accesses={},
    )
    assert _expression_histogram(
        semantic.operations[0], facts, reuse_evidence=evidence
    ) == (("arithmetic", "add", "int32", 1), ("arithmetic", "mul", "int32", 1))
    assert evidence["tl.work.expression_reuse_map"] == g.occurrence_to_representative
    assert repr(semantic) == before
    assert (
        graph(replace(semantic, expressions=tuple(reversed(semantic.expressions)))) == g
    )


@pytest.mark.parametrize("change", ["dtype", "operand_order", "constant", "axis"])
def test_different_values_not_shared(change):
    semantic = repeated()
    a, one, add, second, root = semantic.expressions
    extra = ()
    if change == "dtype":
        second = replace(second, dtype="float32")
    elif change == "operand_order":
        second = replace(second, operand_ids=tuple(reversed(second.operand_ids)))
    elif change == "constant":
        extra = (replace(one, id="two", stable_id="two", literal=2),)
        second = replace(second, operand_ids=("a", "two"))
    else:
        extra = (
            replace(
                a,
                id="axis2",
                stable_id="axis2",
                source=replace(a.source, details={"bound_axis_fact_id": "axis:y"}),
            ),
        )
        second = replace(second, operand_ids=("axis2", "one"))
    mapping = dict(
        graph(
            replace(semantic, expressions=(a, one, add, second, root) + extra)
        ).occurrence_to_representative
    )
    assert mapping["add"] != mapping["add2"]


@pytest.mark.parametrize("kind", ["atomic", "opaque"])
def test_effectful_operation_is_not_shared(kind):
    semantic = repeated()
    semantic = replace(
        semantic,
        operations=(
            replace(semantic.operations[0], kind=kind, call_identity="test.effect"),
        ),
    )
    assert all(a == b for a, b in graph(semantic).occurrence_to_representative)


def test_unknown_expression_disables_reuse():
    semantic = repeated()
    semantic = replace(
        semantic,
        expressions=tuple(
            replace(e, expression_class="unknown") if e.id == "a" else e
            for e in semantic.expressions
        ),
    )
    assert all(a == b for a, b in graph(semantic).occurrence_to_representative)


def test_no_cross_operation_sharing():
    semantic = repeated()
    first = replace(semantic.operations[0], value_root_ids=("add",))
    second = replace(first, id="op2", value_root_ids=("add2",))
    semantic = replace(semantic, operations=(first, second))
    values = SemanticValueIndex(semantic)
    assert (
        "add"
        in build_compute_expression_graph(
            values, first.id, first.value_root_ids
        ).representatives
    )
    assert (
        "add2"
        in build_compute_expression_graph(
            values, second.id, second.value_root_ids
        ).representatives
    )


@pytest.mark.parametrize(
    "difference", [None, "buffer", "index", "global", "shared", "unknown_call"]
)
def test_private_reads_only_share_with_identical_identity(difference):
    semantic = repeated()
    a, one, add, second, root = semantic.expressions
    template = semantic.buffers[0]
    buffer = replace(template, id="fragment", scope="fragment")
    other = replace(buffer, id="other")
    if difference in {"global", "shared"}:
        buffer = replace(buffer, scope=difference)
    access = BufferAccessFact(
        "r1",
        "r1",
        a.source,
        a.occurrence_ids,
        buffer.id,
        "read",
        ("a",),
        region_shape=(1,),
    )
    access2 = replace(
        access,
        id="r2",
        buffer_id="other" if difference == "buffer" else buffer.id,
        index_root_ids=("one",) if difference == "index" else ("a",),
    )
    load = replace(
        a,
        id="load1",
        opcode="buffer.load",
        expression_class="load",
        access_leaf_id="r1",
    )
    load2 = replace(load, id="load2", access_leaf_id="r2")
    add = replace(add, operand_ids=(load.id, "one"))
    second = replace(second, operand_ids=(load2.id, "one"))
    if difference == "unknown_call":
        one = replace(one, opcode="unknown", expression_class="unknown", literal=None)
    semantic = replace(
        semantic,
        buffers=(buffer, other),
        accesses=(access, access2),
        expressions=(a, one, load, load2, add, second, root),
    )
    mapping = dict(graph(semantic).occurrence_to_representative)
    assert (mapping["add"] == mapping["add2"]) == (difference is None)


def test_same_variable_name_different_definition_versions_not_shared():
    semantic = sample()
    definition = semantic.variable_definitions[0]
    second_def = replace(definition, id="def:t2", owner_operation_id="def_op2")
    second_owner = replace(semantic.operations[0], id="def_op2")
    expressions = tuple(
        replace(e, definition_id="def:t2") if e.id == "ref2" else e
        for e in semantic.expressions
    )
    left = replace(expressions[-2], opcode="add")
    right = replace(expressions[-1], opcode="add")
    root = replace(left, id="root", opcode="mul", operand_ids=(left.id, right.id))
    consumer = replace(semantic.operations[1], value_root_ids=(root.id,))
    semantic = replace(
        semantic,
        expressions=expressions[:-2] + (left, right, root),
        operations=(semantic.operations[0], second_owner, consumer),
        variable_definitions=(definition, second_def),
    )
    values = SemanticValueIndex(semantic)
    mapping = dict(
        build_compute_expression_graph(
            values, consumer.id, consumer.value_root_ids
        ).occurrence_to_representative
    )
    assert mapping[left.id] != mapping[right.id]


def test_registered_effectful_call_blocks_read_reuse():
    from tilesight_for_tilelang.vnext_schema import PrimitiveCallOccurrence

    semantic = repeated()
    expr = semantic.expressions[0]
    call = PrimitiveCallOccurrence(
        "effect",
        "effect",
        expr.source,
        expr.occurrence_ids,
        "test.effect",
        "test.random",
        "test.random",
        result_expr_ids=(expr.id,),
        effect_set=("atomic",),
        resolution="exact",
    )
    semantic = replace(semantic, calls=(call,))
    assert all(a == b for a, b in graph(semantic).occurrence_to_representative)


@pytest.mark.parametrize("position", ["index", "predicate", "indirect_index"])
@pytest.mark.parametrize("effect", ["opaque", "atomic"])
def test_access_evaluation_effect_disables_reuse_in_entire_operation(position, effect):
    """F[1]+1 repeated around F[effect()] cannot assume stable read values."""
    from tilesight_for_tilelang.vnext_schema import PrimitiveCallOccurrence

    semantic = repeated()
    a, one, add, second, root = semantic.expressions
    fragment = replace(semantic.buffers[0], id="fragment", scope="fragment")
    load = replace(
        a, id="l1", opcode="buffer.load", expression_class="load", access_leaf_id="r1"
    )
    load2 = replace(load, id="l2", access_leaf_id="r2")
    middle = replace(load, id="middle", access_leaf_id="r3")
    effect_expr = replace(
        a,
        id="effect",
        opcode="test.effect",
        expression_class="unknown" if effect == "opaque" else "compute",
    )
    call = PrimitiveCallOccurrence(
        "call",
        "call",
        a.source,
        a.occurrence_ids,
        None if effect == "opaque" else "test.atomic",
        "test.effect",
        "test.effect",
        result_expr_ids=("effect",),
        effect_set=(effect,),
        resolution="opaque" if effect == "opaque" else "exact",
    )
    access = BufferAccessFact(
        "r1",
        "r1",
        a.source,
        a.occurrence_ids,
        fragment.id,
        "read",
        ("one",),
        region_shape=(1,),
    )
    access2 = replace(access, id="r2")
    access3 = replace(access, id="r3", index_root_ids=("effect",))
    extras, extra_accesses = (), ()
    if position == "predicate":
        access3 = replace(access3, index_root_ids=("one",), predicate_expr_id="effect")
    elif position == "indirect_index":
        inner = replace(load, id="inner", access_leaf_id="inner_access")
        extras = (inner,)
        extra_accesses = (
            replace(access, id="inner_access", index_root_ids=("effect",)),
        )
        access3 = replace(access3, index_root_ids=("inner",))
    add = replace(add, operand_ids=("l1", "one"))
    second = replace(second, operand_ids=("l2", "one"))
    prefix = replace(add, id="prefix", operand_ids=(add.id, "middle"))
    root = replace(root, operand_ids=(prefix.id, second.id))
    semantic = replace(
        semantic,
        buffers=(fragment,),
        calls=(call,),
        accesses=(access, access2, access3) + extra_accesses,
        expressions=(one, load, load2, middle, effect_expr, add, second, prefix, root)
        + extras,
    )
    assert all(
        source == target
        for source, target in graph(semantic).occurrence_to_representative
    )
