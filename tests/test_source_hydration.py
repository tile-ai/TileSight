"""Live collection preserves semantic facts and callback isolation."""
from dataclasses import replace

import pytest
from conftest import needs_tilelang
from test_source_invocations import native, branch_tree, event
from tilesight_for_tilelang.errors import Refusal
from tilesight_for_tilelang.semantics.collector import EventCollector
from tilesight_for_tilelang.semantics.contracts import Op
from tilesight_for_tilelang.semantics.dependencies.source_input import collect_source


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
def test_collection_matches_pure_recursive_oracle(kind, product_count):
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
    result = collect_source(tree, context, collector, vocabulary)
    assert observed == expected
    if kind == "escape":
        assert observed[-1][1][0] == "unresolved"
        assert "private_scalar_address_escaped" in observed[-1][1][1]
    assert len(result.invocations) == len(expected)
    for (original, context_before), updated in zip(before, walk(result.root), strict=True):
        assert updated.source == original.source and updated.kind == original.kind
        assert updated.interpretation_status == original.interpretation_status
        assert updated.gaps == original.gaps
        assert str(updated.order) == str(original.order)
        assert str(updated.selection) == str(original.selection)
        assert updated.measure == original.measure
        assert not original.products
        if original.kind in ("store", "evaluate"):
            assert signature(original.syntax, original.domain) == signature(
                original.syntax, replace(original.domain, expression_context=context_before))


@needs_tilelang
def test_ancestor_and_leaf_scratch_contexts_cannot_mutate_saved_tree():
    _, t, _, _, _ = native()
    tree, context = sample("branch")
    scratch = t.Var("scratch", "int32")
    collector = EventCollector()
    def vocabulary(node, domain, ancestors):
        assert scratch not in domain.expression_context.vmap
        assert scratch not in node.domain.expression_context.vmap
        assert all(scratch not in p.domain.expression_context.vmap for p in ancestors)
        for snapshot in ancestors:
            snapshot.domain.expression_context.vmap[scratch] = t.IntImm("int32", 1)
        node.domain.expression_context.vmap[scratch] = t.IntImm('int32', 3)
        domain.expression_context.vmap[scratch] = t.IntImm("int32", 2)
        return event(collector, node.source, ())
    result = collect_source(tree, context, collector, vocabulary)
    assert all(scratch not in n.domain.expression_context.vmap for n in walk(result.root))
    assert all(scratch not in i.domain.expression_context.vmap for i in result.invocations)
    assert scratch not in context.vmap


@needs_tilelang
def test_deferred_scope_gap_does_not_suppress_an_actual_leaf():
    _, t, Context, extract, _ = native()
    barrier = t.Var('barrier', 'handle')
    tree = extract(t.SBlock([], [], [], 'decl', t.Evaluate(1),
                           annotations={'barrier_init': {barrier: [128]}}))
    collector = EventCollector()
    result = collect_source(tree, Context({}), collector, lambda n, d, a: event(collector, n.source, ()))
    assert len(result.invocations) == 1
    assert 'block_effect_deferred:barrier_init' in result.root.gaps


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
        collect_source(tree, context, collector, vocabulary)
    assert len(calls) == 2 and len(collector.events) == 1
    assert all(not n.products for n in walk(root))


@needs_tilelang
def test_populated_collector_is_not_silently_overwritten():
    _, t, Context, extract, _ = native()
    tree = extract(t.Evaluate(1))
    collector = EventCollector()
    event(collector, tree.source, ())
    def impossible(*args):
        pytest.fail("invalid collection input must not invoke vocabulary")
    with pytest.raises(RuntimeError, match="already|empty"):
        collect_source(tree, Context({}), collector, impossible)


@needs_tilelang
def test_extraction_precedes_scalar_exit_and_next_sibling_context(monkeypatch):
    from tilesight_for_tilelang.semantics.dependencies import scalars
    tree, context = sample('scalar')
    collector, trace = EventCollector(), []
    original = scalars.store_exit
    def exit(node, domain):
        trace.append(('exit', node.source))
        return original(node, domain)
    monkeypatch.setattr(scalars, 'store_exit', exit)
    def vocabulary(node, domain, ancestors):
        trace.append(('extract', node.source))
        if node.kind == 'evaluate':
            assert int(domain.expression_context.subst(node.syntax.attribute('value'))) == 1
        return event(collector, node.source, ())
    collect_source(tree, context, collector, vocabulary)
    assert [kind for kind, _ in trace] == ['extract', 'exit', 'extract', 'exit', 'extract']
    assert trace[0][1] == trace[1][1] and trace[2][1] == trace[3][1]


@needs_tilelang
def test_failure_diagnostics_retain_actual_prefix_not_future_contexts():
    from tilesight_for_tilelang.progress import AnalysisProgress
    tree, context = sample('scalar')
    progress = AnalysisProgress()
    progress.source_tree(tree)
    collector, calls = EventCollector(), []
    def vocabulary(node, domain, ancestors):
        calls.append(node.source)
        if len(calls) == 2:
            raise ValueError('injected implementation error')
        return event(collector, node.source, ())
    with pytest.raises(ValueError, match='implementation error'):
        collect_source(tree, context, collector, vocabulary,
                       checkpoint=progress.source_occurrence)
    result = progress.payload()['interpretations']['source']
    assert result['traversal_complete'] is False
    assert len(result['nodes']) == 3  # Root, completed first leaf, interrupted second.
    assert [row['visit_state'] for row in result['nodes']] == [
        'interrupted', 'completed', 'interrupted']
    later = tree.children[2][1].source.node_id
    assert all(row['source'] != later for row in result['nodes'])
    assert any(row['source'] == later for row in progress.payload()['source_structure'])


@needs_tilelang
def test_entry_metadata_is_not_the_final_recurrence_gap(monkeypatch):
    from contextlib import contextmanager
    from tilesight_for_tilelang.semantics.dependencies import recurrences
    _, t, Context, extract, _ = native()
    k = t.Var('k', 'int32')
    tree = extract(t.For(k, 0, 2, t.ForKind.SERIAL, t.Evaluate(0)))
    collector, entries = EventCollector(), []
    @contextmanager
    def scope(node, domain, ancestors):
        entries.append(node)
        yield
    monkeypatch.setattr(recurrences, 'finish',
                        lambda proofs, axis, nested, child, outgoing:
                            (outgoing, ('test_recurrence_exit_gap',)))
    result = collect_source(tree, Context({}), collector,
                            lambda n, d, a: event(collector, n.source, ()), scope=scope)
    assert entries[0].introduced_axis.extent == 2
    assert 'test_recurrence_exit_gap' not in entries[0].gaps
    assert 'test_recurrence_exit_gap' in result.root.gaps
