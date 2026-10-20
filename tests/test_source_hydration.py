"""Vocabulary population consumes, rather than reinterprets, the scoped tree."""
from dataclasses import replace

import pytest
from conftest import needs_tilelang
from test_source_invocations import native, branch_tree, event
from tilesight_for_tilelang.errors import Refusal
from tilesight_for_tilelang.semantics.collector import EventCollector
from tilesight_for_tilelang.semantics.contracts import Op
from tilesight_for_tilelang.semantics.dependencies.source_input import hydrate_source


def walk(node):
    yield node
    for _, child in node.children:
        yield from walk(child)


def sample(kind):
    _, t, Context, extract, _ = native()
    if kind == "branch":
        _, tree, context, _ = branch_tree()
        return tree, context
    s = t.decl_buffer((1,), "int32", name="s", scope="local.var")
    k, slot = t.Var("k", "int32"), t.Var("slot", "int32")
    read = t.BufferLoad(s, [0])
    if kind == "scalar":
        body = t.SeqStmt([t.BufferStore(s, 0, [0]),
                         t.BufferStore(s, read + 1, [0]), t.Evaluate(read)])
    elif kind == "selector":
        body = t.For(k, 0, 8, t.ForKind.SERIAL,
            t.For(slot, 0, 3, t.ForKind.SERIAL,
                t.IfThenElse(t.EQ(slot, k % 3), t.Evaluate(slot), None)))
    elif kind == "escape":
        body = t.SeqStmt([t.BufferStore(s, 1, [0]),
            t.Evaluate(t.call_extern("int32", "opaque",
                t.call_intrin("handle", "tirx.address_of", read))),
            t.Evaluate(read)])
    elif kind == "retained":
        body = t.AttrStmt(t.IntImm("int32", 0), "opaque_scope", 1, t.Evaluate(1))
    elif kind == "empty":
        body = t.For(k, 0, 0, t.ForKind.SERIAL, t.Evaluate(1))
    else:
        raise AssertionError(kind)
    return extract(body), Context({})


def signature(node, domain):
    context = domain.expression_context.fork()
    try:
        value = ("resolved", str(context.subst(node.attribute("value"))))
    except Refusal as error:
        # An escaped scalar must remain unresolved in both collection orders.
        value = ("unresolved", str(error))
    return (node.source, value,
            tuple((str(axis.variable), axis.start, axis.extent, axis.execution)
                  for axis in domain.axes),
            tuple(sorted((str(var), str(value)) for var, value in context.vmap.items())),
            tuple(sorted((str(var), str(value)) for var, value in context.ranges.items())))


@needs_tilelang
@pytest.mark.parametrize("kind", ["branch", "scalar", "selector", "escape", "retained", "empty"])
@pytest.mark.parametrize("product_count", [0, 2])
def test_population_matches_interleaved_test_oracle_without_changing_tree(kind, product_count):
    from tilesight_for_tilelang.semantics.dependencies.recursive import interpret, root_domain
    tree, context = sample(kind)
    expected = []
    def oracle(node, domain):
        expected.append(signature(node, domain))
        return ()
    interpret(tree, oracle, domain=root_domain(context))
    root = interpret(tree, lambda n, d: (), domain=root_domain(context))
    before = [(n, n.domain.expression_context.fork()) for n in walk(root)]
    observed, collector = [], EventCollector()
    def vocabulary(node, domain, ancestors):
        observed.append(signature(node.syntax, domain))
        assert all(not p.children and not p.products for p in ancestors)
        if kind == "selector":
            assert any(p.kind == "selector" and p.selection is not None for p in ancestors)
        return event(collector, node.source,
                     [Op("elementwise", "item_%d_%d" % (len(observed), i))
                      for i in range(product_count)])
    result = hydrate_source(root, collector, vocabulary)
    assert observed == expected
    if kind == "escape":
        assert observed[-1][1][0] == "unresolved"
        assert "private_scalar_address_escaped" in observed[-1][1][1]
    assert len(result.invocations) == len(expected)
    for (original, context_before), updated in zip(before, walk(result.root), strict=True):
        assert updated.domain is original.domain
        assert updated.order is original.order
        assert updated.selection is original.selection
        assert updated.measure is original.measure
        assert updated.gaps is original.gaps
        assert not original.products
        if original.kind in ("store", "evaluate"):
            assert signature(original.syntax, original.domain) == signature(
                original.syntax, replace(original.domain, expression_context=context_before))


@needs_tilelang
def test_ancestor_and_leaf_scratch_contexts_cannot_mutate_saved_tree():
    from tilesight_for_tilelang.semantics.dependencies.recursive import interpret, root_domain
    _, t, _, _, _ = native()
    tree, context = sample("branch")
    root = interpret(tree, lambda n, d: (), domain=root_domain(context))
    scratch = t.Var("scratch", "int32")
    collector = EventCollector()
    def vocabulary(node, domain, ancestors):
        for snapshot in ancestors:
            snapshot.domain.expression_context.vmap[scratch] = t.IntImm("int32", 1)
        domain.expression_context.vmap[scratch] = t.IntImm("int32", 2)
        return event(collector, node.source, ())
    result = hydrate_source(root, collector, vocabulary)
    assert all(scratch not in n.domain.expression_context.vmap for n in walk(root))
    assert all(scratch not in i.domain.expression_context.vmap for i in result.invocations)


@needs_tilelang
def test_local_gap_does_not_suppress_an_actual_leaf():
    from tilesight_for_tilelang.semantics.dependencies.recursive import interpret, root_domain
    _, t, Context, extract, _ = native()
    root = interpret(extract(t.Evaluate(1)), lambda n, d: (), domain=root_domain(Context({})))
    root = replace(root, gaps=("test_local_gap",))
    collector = EventCollector()
    result = hydrate_source(root, collector, lambda n, d, a: event(collector, n.source, ()))
    assert len(result.invocations) == 1
    assert result.root.gaps == ("test_local_gap",)


@needs_tilelang
def test_population_failure_does_not_visit_later_vocabulary():
    from tilesight_for_tilelang.semantics.dependencies.recursive import interpret, root_domain
    tree, context = sample("scalar")
    root = interpret(tree, lambda n, d: (), domain=root_domain(context))
    collector, calls = EventCollector(), []
    def vocabulary(node, domain, ancestors):
        calls.append(node.source)
        if len(calls) == 2:
            raise ValueError("vocabulary unavailable")
        return event(collector, node.source, ())
    with pytest.raises(ValueError, match="unavailable"):
        hydrate_source(root, collector, vocabulary)
    assert len(calls) == 2 and len(collector.events) == 1
    assert all(not n.products for n in walk(root))


@needs_tilelang
@pytest.mark.parametrize("used", ["tree", "collector"])
def test_populated_inputs_are_not_silently_overwritten(used):
    from tilesight_for_tilelang.semantics.dependencies.recursive import interpret, root_domain
    _, t, Context, extract, _ = native()
    root = interpret(extract(t.Evaluate(1)), lambda n, d: (), domain=root_domain(Context({})))
    collector = EventCollector()
    if used == "tree":
        root = replace(root, products=(Op("elementwise", "already_populated"),))
    else:
        event(collector, root.source, ())
    def impossible(*args):
        pytest.fail("invalid collection input must not invoke vocabulary")
    with pytest.raises(RuntimeError, match="already|empty"):
        hydrate_source(root, collector, impossible)
