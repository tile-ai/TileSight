"""Binding products have one capture-time owner, not a late scope publication."""
from contextlib import contextmanager
from dataclasses import replace

import pytest
from conftest import needs_tilelang
from test_source_invocations import native
from test_source_hydration import walk
from tilesight_for_tilelang.semantics.collector import EventCollector
from tilesight_for_tilelang.semantics.contracts import Op, ParticipationDomain
from tilesight_for_tilelang.semantics.dependencies.source_input import collect_source

pytestmark = needs_tilelang


def reserve(collector, node, products=()):
    key = collector.reserve(node.source, node.kind, ParticipationDomain(), ())
    collector.finish(key, products)
    return key


def tree_with_binding(*, lexical=False):
    _, t, Context, extract, _ = native()
    value = t.Var('captured', 'float32')
    tree = extract(t.SeqStmt([
        t.Bind(value, t.FloatImm('float32', 3.0)), t.Evaluate(value + 1.0)]))
    if lexical:
        # Pinned TIRx has sequence Bind. Exercise the already supported
        # body-bearing structural contract, not an invented native LetStmt.
        first = tree.children[0][1]
        first = replace(first, children=(('body', extract(t.Evaluate(value * 2.0),
                                                         first.source.path + ('body',))),))
        tree = replace(tree, children=((tree.children[0][0], first), *tree.children[1:]))
    return tree, value


@pytest.mark.parametrize('lexical', [False, True])
@pytest.mark.parametrize('product_count', [0, 2])
def test_binding_finishes_before_children_and_later_items(lexical, product_count, monkeypatch):
    tree, value = tree_with_binding(lexical=lexical)
    _, _, Context, _, _ = native()
    witnesses = []
    collector, visits = EventCollector(), []

    original_bind = Context.bind_value
    def bind_once(self, variable, *args, **kwargs):
        result = original_bind(self, variable, *args, **kwargs)
        if variable.same_as(value):
            witnesses.append(self.definitions[variable])
        return result
    monkeypatch.setattr(Context, 'bind_value', bind_once)

    @contextmanager
    def scope(node, domain, ancestors):
        assert node.kind != 'binding'
        reserve(collector, node)
        yield

    def binding(node, domain, ancestors):
        assert len(witnesses) == 1
        assert node.binding_output.definition is witnesses[0]
        assert value not in domain.expression_context.definitions
        assert not node.products and not node.children
        visits.append(('binding', node.source))
        return reserve(collector, node, [Op('elementwise', 'capture_%d' % i)
                                         for i in range(product_count)])

    def leaf(node, domain, ancestors):
        assert visits and visits[0][0] == 'binding'
        defining_event = next(e for e in collector.events if e.kind == 'binding')
        assert defining_event.event_id in collector.original_products
        assert len(collector.original_products[defining_event.event_id]) == product_count
        if not lexical or any(p.kind == 'binding' for p in ancestors):
            assert domain.expression_context.definitions[value] is witnesses[0]
        visits.append(('leaf', node.source))
        return reserve(collector, node, [Op('elementwise', 'use_%d' % len(visits))])

    result = collect_source(tree, Context({}), collector, leaf, scope=scope, binding=binding)
    populated = next(n for n in walk(result.root) if n.kind == 'binding')
    assert len(populated.event_ids) == 1
    event_id, = populated.event_ids
    assert len(populated.products) == product_count
    assert populated.products == collector.original_products[event_id]
    assert len(result.invocations) == len(collector.events)
    assert len(result.originals) == product_count + (2 if lexical else 1)
    assert len(witnesses) == 1
    assert populated.binding_output.definition is witnesses[0]
    for product in populated.products:
        assert result.event_for(populated.source, product).event_id == event_id


@pytest.mark.parametrize('fault', ['extra_event', 'wrong_kind', 'unfinished', 'wrong_source'])
def test_invalid_binding_lifecycle_cannot_publish_as_complete(fault):
    root, _ = tree_with_binding()
    _, _, Context, _, _ = native()
    collector, leaves = EventCollector(), []
    def binding(node, domain, ancestors):
        if fault == 'extra_event':
            reserve(collector, node)
        key = collector.reserve(node.source if fault != 'wrong_source' else root.source,
                                'store' if fault == 'wrong_kind' else 'binding',
                                ParticipationDomain(), ())
        if fault != 'unfinished':
            collector.finish(key, [Op('elementwise', 'capture')])
        return key
    def leaf(*args):
        leaves.append(True)
        pytest.fail('descendant visited after an invalid capture')
    with pytest.raises(RuntimeError, match='binding event|finalized|mismatch'):
        collect_source(root, Context({}), collector, leaf, binding=binding)
    assert not leaves


def test_empty_binding_domain_does_not_invoke_callback():
    _, t, Context, extract, _ = native()
    value = t.Var('unused', 'float32')
    tree = extract(t.IfThenElse(t.const(False, 'bool'),
        t.Bind(value, t.FloatImm('float32', 1.0)), None))
    collector = EventCollector()
    def forbidden(*args):
        pytest.fail('inactive binding evaluated')
    result = collect_source(tree, Context({}), collector, forbidden, binding=forbidden)
    assert not result.invocations and not result.products
    assert any(n.kind == 'binding' and n.domain.empty for n in walk(result.root))


def test_repeated_source_bindings_keep_distinct_capture_events():
    tvm, t, Context, extract, _ = native()
    bx, value = t.Var('bx', 'int32'), t.Var('value', 'int32')
    axis = t.IterVar(tvm.ir.Range(0, 4), bx, t.IterVar.ThreadIndex, 'blockIdx.x')
    tree = extract(t.AttrStmt(axis, 'thread_extent', 4,
        t.IfThenElse(bx != 2, t.SeqStmt([t.Bind(value, bx + 1), t.Evaluate(value)]), None)))
    collector, witnesses = EventCollector(), []
    def binding(node, domain, ancestors):
        witnesses.append(node.binding_output.definition)
        return reserve(collector, node, [Op('elementwise', 'capture_%d' % len(witnesses))])
    result = collect_source(tree, Context({}), collector, lambda n, d, a: reserve(collector, n), binding=binding)
    bindings = [n for n in walk(result.root) if n.kind == 'binding' and n.event_ids]
    assert len(bindings) == 2 and bindings[0].source == bindings[1].source
    assert witnesses[0] is not witnesses[1]
    assert bindings[0].event_ids != bindings[1].event_ids
    for node in bindings:
        product, = node.products
        assert result.event_for(node.source, product).event_id == node.event_ids[0]
