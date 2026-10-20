"""Product topology for a binding followed by its lexical body.

These are projection-contract fixtures, not evidence that source data-value
materialization or the complete B2.2 path has been implemented.
"""
from dataclasses import replace

import pytest
from conftest import needs_tilelang
from test_structured_elements import source_case, leaves
from test_vocabulary_adapter import nodes
from tilesight_for_tilelang.semantics.collector import freeze
from tilesight_for_tilelang.semantics.dependencies.ordinary_input import aggregate_element_work, interpret_ordinary

pytestmark = needs_tilelang


def binding_products(*, keep_store=False, body_gap=False, body_effect=False,
                     binding_effect=False, async_load=False, product_count=2):
    _, source = source_case(binding=True)
    definition = next(n for n in nodes(source.root) if n.kind == 'binding')
    assert definition.binding_output is not None
    first, second = [n for n, _axes in leaves(source) if n.kind == 'store']
    selected = tuple(replace(p, sources=(definition.source,))
                     for p in ((*definition.products, *first.products) if keep_store
                               else definition.products[:product_count]))
    assert [p.kind for p in selected[:2]] == ['load', 'elementwise'][:len(selected[:2])]
    if async_load:
        selected = (replace(selected[0], engine='tma'), *selected[1:])
    body = replace(second, gaps=('unconsumed_lexical_body',)) if body_gap else second
    binding = replace(definition, products=selected, children=(('body', body),))
    def rewrite(node):
        if (len(node.children) == 3 and node.children[0][1] is definition
                and node.children[1][1] is first and node.children[2][1] is second):
            return replace(node, children=(('item:0', binding),))
        return replace(node, children=tuple((role, rewrite(child)) for role, child in node.children))
    event_id, = definition.event_ids
    removed_event, = first.event_ids
    events = {site: es for site, es in source.events.items() if site != first.source}
    events[definition.source] = tuple(replace(e, products=tuple(freeze(p) for p in selected),
                                            effects=(object(),) if binding_effect else e.effects)
                                     for e in events[definition.source])
    if body_effect:
        events[second.source] = tuple(replace(e, effects=(object(),)) for e in events[second.source])
    originals = {key: p for key, p in source.originals.items() if key[0] not in (removed_event, event_id)}
    originals.update({(event_id, n): p for n, p in enumerate(selected)})
    return replace(source, root=rewrite(source.root), events=events,
                   originals=originals, products={id(p): key for key, p in originals.items()}), binding, second


@pytest.mark.parametrize('product_count', [1, 2])
def test_binding_products_precede_body_without_losing_event_identity(product_count):
    source, binding, body = binding_products(product_count=product_count)
    result = aggregate_element_work(source)
    assert not result.gaps, result.gaps
    own_keys = [source.products[id(p)] for p in binding.products]
    body_keys = [source.products[id(p)] for p in body.products]
    assert [p.key for p in result.products] == own_keys + body_keys
    projected = [n for n in nodes(result.root) if n.products]
    assert [key for n in projected for key in n.product_keys] == own_keys + body_keys
    assert all(not n.children for n in projected)
    assert all(p.original is source.originals[p.key] for p in result.products)
    assert len(result.products) == len(source.originals)
    ordinary = interpret_ordinary(source)
    assert not ordinary.gaps, ordinary.gaps
    assert ordinary.summary.local_complete, ordinary.summary.gaps


@pytest.mark.parametrize('fault', ['body_gap', 'body_effect', 'binding_effect', 'async_load', 'keep_store'])
def test_unconsumed_binding_body_or_nonvalue_product_is_retained(fault):
    source, binding, body = binding_products(**{fault: True})
    result = aggregate_element_work(source)
    assert result.gaps and not result.products
    assert any(n is binding for n in nodes(result.root))
    if fault == 'body_gap':
        assert 'unconsumed_lexical_body' in result.gaps
    elif fault in ('body_effect', 'binding_effect'):
        assert any('effect_not_interchanged' in g for g in result.gaps)
    else:
        assert any('completion_basis_not_interpreted' in g for g in result.gaps)
    assert sum(len(n.products) for n in nodes(result.root)) == len(source.originals)
