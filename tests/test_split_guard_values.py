"""Split equivalent guards preserve values, not arbitrary textual order."""

from dataclasses import replace

import pytest

from tests.test_workload_values import fixture
from tilesight_for_tilelang.vnext_schema import ControlFact, SemanticAxisFact
from tilesight_for_tilelang.model.values.resolver import WorkloadValueResolver


def split_guard_fixture(
    *,
    opposite=False,
    other_axis=False,
    limit=8,
    mutable=False,
    outside_loop=False,
    intervening=False,
):
    f = fixture()
    f.expr("zero", "intimm", literal=0)
    f.expr("value", "intimm", literal=128)
    for name in ("pid", "other"):
        f.axes.append(
            SemanticAxisFact(
                name,
                name,
                replace(f.source, details={"axis_min": 0}),
                f.occurrence,
                name,
                132,
                "block_binding",
                binding_tag="blockIdx.x",
            )
        )
    controls = []
    if outside_loop:
        f.region("outer", kind="loop")
    for i in range(2):
        parent = "outer" if outside_loop and i == 0 else "root"
        f.region(f"branch{i}", parent, "branch")
        f.region(f"yes{i}", f"branch{i}", "branch")
        f.region(f"no{i}", f"branch{i}", "branch")
        f.expr(
            f"axis{i}",
            "var:same_printed_name",
            details={"bound_axis_fact_id": "other" if other_axis and i else "pid"},
        )
        bound = f.expr(f"bound{i}", "intimm", literal=limit if i else 8)
        operand = (
            f.expr(f"memory{i}", "buffer.load", access=f"unknown{i}")
            if mutable
            else f"axis{i}"
        )
        f.expr(f"condition{i}", "lt", (operand, bound))
        controls.append(
            ControlFact(
                f"control{i}",
                f"control{i}",
                f.source,
                f.occurrence,
                "conditional_branch",
                f"branch{i}",
                condition_expr_id=f"condition{i}",
                true_region_id=f"yes{i}",
                false_region_id=f"no{i}",
            )
        )
        if i == 0:
            f.memory("write", f.region("write", "yes0"), "write", "zero", "value")
            if intervening:
                f.memory("overwrite", f.region("overwrite"), "atomic", "zero", "value")
        else:
            read = f.memory(
                "read", f.region("read", "no1" if opposite else "yes1"), "read", "zero"
            )
    tree = replace(f.semantic(), controls=tuple(controls))
    return f, WorkloadValueResolver(tree), read


def test_same_guard_across_siblings_resolves_and_records_both_controls():
    _, resolver, read = split_guard_fixture()
    value = resolver.evaluate(read, "read")
    assert value.exact == 128
    assert {"control0", "control1", "write", "read"} <= set(value.facts)


@pytest.mark.parametrize(
    "options",
    [
        {"opposite": True},
        {"other_axis": True},
        {"limit": 9},
        {"outside_loop": True},
        {"intervening": True},
    ],
)
def test_guard_rule_does_not_hide_incompatible_context_or_state(options):
    _, resolver, read = split_guard_fixture(**options)
    assert resolver.evaluate(read, "read").exact is None


def test_mutable_guard_never_proves_equivalence():
    from tilesight_for_tilelang.model.values.guards import matching_guard_contexts

    _, resolver, _ = split_guard_fixture(mutable=True)
    assert matching_guard_contexts(resolver, "write", "read") == (set(), ())


def test_unconditional_reader_cannot_use_conditional_assignment():
    _, resolver, read = split_guard_fixture()
    assert resolver.evaluate(read, "root").exact is None


def test_real_tir_split_guards_resolve_loop_bound_without_rewriting_tree():
    pytest.importorskip("tilelang")
    from tvm import tirx
    from tilesight_for_tilelang.model.analysis import build_source_dag
    from tilesight_for_tilelang.model.values.analysis import prepare_source_values

    state = tirx.decl_buffer((1,), "int32", name="unrelated_name", scope="local")
    output = tirx.decl_buffer((2048,), "float32", name="output")
    pid, i = tirx.Var("pid", "int32"), tirx.Var("i", "int32")
    body = tirx.SeqStmt(
        [
            tirx.IfThenElse(pid < 8, tirx.BufferStore(state, tirx.const(128), [0]), None),
            tirx.IfThenElse(
                pid < 8,
                tirx.For(
                    i,
                    0,
                    state[0],
                    tirx.ForKind.SERIAL,
                    tirx.BufferStore(
                        output, tirx.const(1.0, "float32"), [pid * 128 + i]
                    ),
                ),
                None,
            ),
        ]
    )
    prim = tirx.PrimFunc(
        [output.data],
        tirx.For(pid, 0, 16, tirx.ForKind.SERIAL, body),
        buffer_map={output.data: output},
    )
    source = build_source_dag(prim, kernel_id="split-guards")
    model, _, evidence = prepare_source_values(source, {})
    assert next(a.extent for a in model.bundle.semantic.axes if a.name == "i") == 128
    assert model.bundle.semantic.expressions == source.bundle.semantic.expressions
    assert any(r.selected_value == 128 for r in evidence.resolutions)
