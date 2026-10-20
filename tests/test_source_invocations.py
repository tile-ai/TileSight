"""Direct recursive collection preserves case-specific vocabulary identity."""
from dataclasses import replace
import pytest

from conftest import needs_tilelang
from tilesight_for_tilelang.semantics.collector import EventCollector
from tilesight_for_tilelang.semantics.contracts import Op, ParticipationDomain, SourceRef
from tilesight_for_tilelang.semantics.dependencies.source_input import SourceInput, _source_index


def event(collector, source, products):
    key = collector.reserve(source, "evaluate", ParticipationDomain(), ())
    collector.finish(key, products)
    return key


def test_exact_product_selects_its_event_among_same_source_occurrences():
    collector = EventCollector()
    source = SourceRef(("body",))
    first = event(collector, source, [Op("elementwise", "first")])
    second = event(collector, source, [Op("elementwise", "second")])
    events, products, originals = _source_index(collector)
    result = SourceInput(None, events, products, (), originals)
    for key in (first, second):
        product = collector.original_products[key][0]
        assert result.event_for(source, product).event_id == key
        assert result.event_for(SourceRef(("other",)), product) is None
        assert result.event_for(source, replace(product)) is None


@pytest.mark.parametrize("collision", ["event", "product"])
def test_corrupt_internal_identity_is_not_silently_reindexed(collision):
    collector = EventCollector()
    source = SourceRef(("body",))
    event(collector, source, [Op("elementwise", "first")])
    event(collector, source, [Op("elementwise", "second")])
    if collision == "event":
        collector.events[1] = replace(collector.events[1], event_id=0)
    else:
        collector.original_products[1] = collector.original_products[0]
    with pytest.raises(RuntimeError, match="identity|multiple events"):
        _source_index(collector)


def native():
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.context import ExpressionContext
    from tilesight_for_tilelang.semantics.structure import extract_structure
    from tilesight_for_tilelang.semantics.dependencies.source_input import collect_source
    return tvm, tvm.tirx, ExpressionContext, extract_structure, collect_source


def branch_tree():
    tvm, t, context, extract, collect = native()
    bx = t.Var("bx", "int32")
    binding = t.IterVar(tvm.ir.Range(0, 4), bx, t.IterVar.ThreadIndex, "blockIdx.x")
    tree = extract(t.AttrStmt(binding, "thread_extent", 4,
        t.IfThenElse(bx != 2, t.Evaluate(7), t.Evaluate(9))))
    return bx, tree, context({}), collect


@needs_tilelang
@pytest.mark.parametrize("product_count", [0, 1, 2])
def test_disjoint_cases_keep_distinct_events_including_zero_products(product_count):
    bx, tree, context, collect = branch_tree()
    collector = EventCollector()

    def vocabulary(node, domain, ancestors):
        key = len(collector.events)
        return event(collector, node.source,
            [Op("elementwise", "case_%d_product_%d" % (key, i)) for i in range(product_count)])

    result = collect(tree, context, collector, vocabulary)
    assert len(result.invocations) == len(collector.events) == 3
    assert sorted((int(i.domain.expression_context.ranges[bx].min),
                   int(i.domain.expression_context.ranges[bx].extent)) for i in result.invocations) == [
                       (0, 2), (2, 1), (3, 1)]
    assert sorted(len(v) for v in result.events.values()) == [1, 2]
    assert len(result.products) == 3 * product_count
    for invocation in result.invocations:
        key = invocation.event_id
        assert key in collector.original_products  # Includes finalized empties.
        for ordinal, product in enumerate(collector.original_products[key]):
            assert result.products[id(product)] == (key, ordinal)
            assert result.event_for(collector.events[key].source, product).event_id == key
    assert not result.reasons


@needs_tilelang
def test_empty_domains_do_not_invoke_vocabulary_or_create_events():
    _, t, Context, extract, collect = native()
    k = t.Var("k", "int32")
    collector = EventCollector()
    def impossible(*args):
        pytest.fail("empty source loop must not execute vocabulary")
    result = collect(extract(t.For(k, 0, 0, t.ForKind.SERIAL, t.Evaluate(0))),
                     Context({}), collector, impossible)
    assert not result.invocations and not result.products and not result.events


@needs_tilelang
@pytest.mark.parametrize("mistake", ["unfinished", "wrong_source", "reused", "invalid_id"])
def test_callback_mistakes_are_internal_errors_not_empty_semantics(mistake):
    _, tree, context, collect = branch_tree()
    collector = EventCollector()
    def broken(node, domain, ancestors):
        if mistake == "invalid_id":
            return True
        if mistake == "reused" and collector.events:
            return 0
        source = SourceRef(("alien",)) if mistake == "wrong_source" else node.source
        key = collector.reserve(source, "evaluate", ParticipationDomain(), ())
        if mistake != "unfinished":
            collector.finish(key, ())
        return key
    with pytest.raises(RuntimeError, match="event"):
        collect(tree, context, collector, broken)


@needs_tilelang
def test_scalar_transition_is_only_owned_by_the_recursive_interpreter():
    _, t, Context, extract, collect = native()
    scalar = t.decl_buffer((1,), "int32", name="counter", scope="local.var")
    tree = extract(t.SeqStmt([
        t.BufferStore(scalar, 0, [0]),
        t.BufferStore(scalar, t.BufferLoad(scalar, [0]) + 1, [0]),
        t.Evaluate(t.BufferLoad(scalar, [0]))]))
    collector, observed = EventCollector(), []
    def vocabulary(node, domain, ancestors):
        if node.kind == "evaluate":
            observed.append(int(domain.expression_context.subst(node.syntax.statement.value)))
        return event(collector, node.source, ())
    result = collect(tree, Context({}), collector, vocabulary)
    assert observed == [1]
    assert len(result.invocations) == 3


@needs_tilelang
def test_loop_classification_is_supplied_before_vocabulary_and_not_replayed():
    _, t, Context, extract, collect = native()
    k = t.Var("k", "int32")
    tree = extract(t.For(k, 0, 2, t.ForKind.SERIAL, t.Evaluate(0)))
    collector, calls = EventCollector(), []
    def classify(node, domain):
        calls.append(len(collector.events))
        return "serial_element"
    def vocabulary(node, domain, ancestors):
        assert domain.axes[-1].execution == "serial_element"
        return event(collector, node.source, ())
    result = collect(tree, Context({}), collector, vocabulary, classify_loop=classify)
    assert calls and set(calls) == {0}
    assert len(result.invocations) == 1  # One symbolic body, not two iterations.


@needs_tilelang
def test_invocation_domain_is_captured_before_callback_scratch_changes():
    _, t, _, _, _ = native()
    _, tree, context, collect = branch_tree()
    scratch = t.Var("scratch", "int32")
    collector = EventCollector()
    def vocabulary(node, domain, ancestors):
        domain.expression_context.vmap[scratch] = t.IntImm("int32", 99)
        return event(collector, node.source, ())
    result = collect(tree, context, collector, vocabulary)
    assert result.invocations
    assert all(scratch not in invocation.domain.expression_context.vmap for invocation in result.invocations)
    assert scratch not in context.vmap
