"""Structural extraction keeps syntax and scope without choosing execution."""

import pytest

from conftest import needs_tilelang
from tilesight_for_tilelang.semantics.structure import extract_structure


def statement(name, **fields):
    """Minimal statement-shaped object for compiler-independent contract tests."""
    return type(name, (), fields)()


def test_nested_loops_and_both_branch_arms_are_preserved():
    condition = object()
    load = statement("Evaluate", value=object())
    store = statement("BufferStore", buffer=object(), indices=(object(),), value=object())
    branch = statement("IfThenElse", condition=condition, then_case=load, else_case=store)
    inner = statement("For", loop_var="k", min=3, extent="n", kind="serial", body=branch)
    outer = statement("For", loop_var="q", min=0, extent=8, kind="parallel", body=inner)
    tree = extract_structure(outer)
    nested = tree.child("body")
    assert nested.kind == "loop"
    assert nested.attribute("min") == 3 and nested.attribute("extent") == "n"
    choice = nested.child("body")
    assert choice.attribute("condition") is condition
    assert choice.child("then").statement is load
    assert choice.child("else").statement is store
    assert choice.child("else").source.node_id == "stmt:root/body/body/else"


def test_node_ids_are_occurrence_based_and_deterministic():
    shared = statement("Evaluate", value=0)
    sequence = statement("SeqStmt", seq=(shared, shared))
    left, right = (n for _, n in extract_structure(sequence).children)
    assert left.statement is right.statement
    assert left.source.node_id != right.source.node_id
    assert left.source == extract_structure(sequence).child("item:0").source
    with pytest.raises(KeyError):
        left.child("body")


def test_block_init_predicate_and_declarations_are_not_lost():
    init = statement("Evaluate", value="init")
    body = statement("Evaluate", value="body")
    buffers = (object(),)
    block = statement("SBlock", init=init, body=body, alloc_buffers=buffers)
    realize = statement("SBlockRealize", predicate=False, iter_values=("i",), block=block)
    tree = extract_structure(realize)
    assert tree.attribute("predicate") is False
    assert tree.child("block").attribute("alloc_buffers") is buffers
    assert tree.child("block").child("init").statement is init
    assert tree.child("block").child("body").statement is body


def test_bindings_attributes_and_unknown_nodes_remain_explicit():
    unknown = statement("UnknownEffect", body=statement("Evaluate", value="effect"))
    bind = statement("LetStmt", var="x", value="external", body=unknown)
    attr = statement("AttrStmt", attr_key="thread_extent", node="tx", value=128, body=bind)
    tree = extract_structure(attr)
    assert tree.attribute("attr_key") == "thread_extent"
    assert tree.child("body").attribute("value") == "external"
    unsupported = tree.child("body").child("body")
    assert unsupported.kind == "unsupported"
    assert unsupported.child("body").kind == "evaluate"


def test_extraction_does_not_unroll_large_domains():
    loop = statement("For", loop_var="k", min=0, extent=10**12,
                     kind="serial", body=statement("Evaluate", value="tile_op"))
    tree = extract_structure(loop)
    assert len(tree.children) == 1
    assert tree.child("body").children == ()


@needs_tilelang
def test_real_tir_loop_and_branch_expressions_remain_opaque():
    from tilelang import tvm

    t = tvm.tirx
    index = t.Var("k", "int32")
    branch = t.IfThenElse(index < 7, t.Evaluate(index), t.Evaluate(index + 1))
    loop = t.For(index, 3, 1000, t.ForKind.SERIAL, branch)
    tree = extract_structure(loop)
    assert tree.attribute("loop_var").same_as(index)
    assert tree.child("body").attribute("condition").same_as(branch.condition)
    assert tree.child("body").child("else").statement.same_as(branch.else_case)


@needs_tilelang
def test_recursive_entry_uses_extracted_branch_and_sequence_children():
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.dependencies.recursive import interpret, root_domain

    t = tvm.tirx
    root = t.SeqStmt([t.IfThenElse(t.IntImm("bool", 0), t.Evaluate(1), t.Evaluate(2)),
                      t.Evaluate(3)])
    syntax, initial, observed = extract_structure(root), root_domain(), []
    def record(node, domain):
        observed.append((int(node.statement.value), node.source))
        return ()
    result = interpret(syntax, record, domain=initial)
    branch = result.children[0][1]
    inactive = next(n for role, n in branch.children if role == 'then')
    assert inactive.domain.empty and inactive.interpretation_status == 'empty'
    assert inactive.syntax is syntax.child('item:0').child('then')
    assert observed == [(2, syntax.child('item:0').child('else').source),
                        (3, syntax.child('item:1').source)]
    assert not result.gaps and not branch.gaps
    assert not initial.axes and not initial.expression_context.ranges


@needs_tilelang
def test_shared_expression_context_resolves_dependent_bindings():
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.context import ExpressionContext

    t = tvm.tirx
    n, k = t.Var("n", "int32"), t.Var("k", "int32")
    context = ExpressionContext({n: 16})
    context.vmap[k] = n // 4
    assert context.const(k + 1, "extent") == 5
    assert context.const(k < 8, "predicate") == 1
