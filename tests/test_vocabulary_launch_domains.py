"""Singleton launch dimensions retain source identity without adding work."""
from dataclasses import replace

import pytest
from conftest import needs_tilelang
from test_access_facts import fixture
from test_vocabulary_adapter import collect, nodes, launch, region
from tilesight_for_tilelang.errors import Refusal
from tilesight_for_tilelang.semantics.vocabulary_adapter import VocabularyAdapter
from tilesight_for_tilelang.semantics.dependencies.recursive import interpret
from tilesight_for_tilelang.semantics.dependencies.domains import with_range
from tilesight_for_tilelang.semantics.structure import extract_structure

pytestmark = needs_tilelang


@pytest.mark.parametrize("order", ["xyz", "zyx", "yxz"])
def test_singleton_axes_keep_x_actor_and_full_source_domain(order):
    from tilelang import tvm
    t, w = fixture()
    axes = {tag: t.Var(tag, "int32") for tag in "xyz"}
    shared = t.decl_buffer((8,), "float32", name="shared", scope="shared")
    body = t.IfThenElse(axes["x"] < 16,
        t.Evaluate(t.call_intrin("handle", tvm.ir.Op.get("tl.tileop.fill"), region(t, shared), 0)), None)
    for tag in reversed(order):
        body = launch(t, axes[tag], "threadIdx." + tag, 32 if tag == "x" else 1, body)
    adapter, source = collect(w, body)
    leaf = next(n for n in nodes(source.root) if n.products)
    event = source.event_for(leaf.source, leaf.products[0])
    assert event.participation.physical_threads == (0, 16)
    assert event.participation.physical_binding.same_as(axes["x"])
    assert {a.physical_tag for a in leaf.domain.axes} == {
        "threadIdx.x", "threadIdx.y", "threadIdx.z"}
    assert len(adapter.launch_axes) == 3
    assert leaf.products[0].accesses[0].executed_elements == 8


@pytest.mark.parametrize("kind", ["nontrivial", "narrowed", "nonzero", "missing"])
def test_non_x_dimension_is_not_silently_linearized(kind):
    from tilelang import tvm
    t, w = fixture()
    y = t.Var("y", "int32")
    tree = interpret(extract_structure(launch(t, y, "threadIdx.y", 2 if kind in (
        "nontrivial", "narrowed") else 1, t.Evaluate(1))), lambda n, d: ())
    leaf = next(n for n in nodes(tree) if n.kind == "evaluate")
    domain = leaf.domain
    if kind == "narrowed":
        domain = with_range(domain, y, 0, 1)
    elif kind == "nonzero":
        domain = replace(with_range(domain, y, 1, 1),
                         axes=(replace(domain.axes[0], start=1),))
    elif kind == "missing":
        context = domain.expression_context.fork()
        context.ranges.pop(y)
        domain = replace(domain, expression_context=context)
    with pytest.raises(Refusal, match="singleton y/z"):
        VocabularyAdapter(w).frame(leaf, domain, ())


def test_singleton_axis_index_does_not_multiply_element_work():
    t, w = fixture()
    x, y = t.Var("x", "int32"), t.Var("y", "int32")
    a, b = [t.decl_buffer((8,), "float32", name=name) for name in ("a", "b")]
    index = x + y * 8
    body = t.BufferStore(b, t.BufferLoad(a, [index]) + t.FloatImm("float32", 1), [index])
    _, source = collect(w, launch(t, y, "threadIdx.y", 1,
                        launch(t, x, "threadIdx.x", 8, body)))
    leaf = next(n for n in nodes(source.root) if n.products)
    assert leaf.products[0].accesses[0].executed_elements == 8
    assert leaf.products[-1].accesses[-1].executed_elements == 8
