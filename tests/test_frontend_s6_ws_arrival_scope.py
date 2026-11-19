"""Arrival-local order has a different extent from the following handoff."""
from types import SimpleNamespace
import pytest

from tilesight_for_tilelang.frontend.dependency.ws.execution import Graph
from tilesight_for_tilelang.frontend.dependency.ws.graph import local_arrival_completion


def fixture():
    def view(name, order):
        return dict(source_event_ref=name, loop_ref='loop', section_ref='loop',
                    order=(order,), coordinates=dict(first=0, step=1, count=2),
                    assumptions=(), actor_cells=(0,), inner_bindings=())
    graph = Graph(None, {'data': view('read', 0), 'arrival': view('arrive', 1)})
    events = {r: SimpleNamespace(completion='synchronous') for r in graph.views}
    facts = SimpleNamespace(actor_covers=lambda a, b: True)
    data = dict(source='read', source_domain_ref='data')
    protocol = dict(source='arrive', source_coordinates=dict(first=0, step=1, count=1))
    proof = dict(source_basis='actor_arrival_order')
    return facts, graph, events, data, protocol, proof


def test_last_arrival_is_ordered_even_without_next_wait():
    args = fixture()
    assert local_arrival_completion(*args)
    row, = args[1].rows.values()
    assert row['source_coordinates']['count'] == row['target_coordinates']['count'] == 2
    assert row['source_event'] == 'done'
    assert args[4]['source_coordinates']['count'] == 1  # Cross-group proof stays finite.
    assert row['proofs'][0]['applicability'] == 'source_and_arrival_occurrences'


def test_conditional_arrival_only_covers_its_actual_occurrences():
    args = fixture()
    args[1].views['arrival']['coordinates'] = dict(first=1, step=1, count=1)
    assert local_arrival_completion(*args)
    row, = args[1].rows.values()
    assert row['source_coordinates']['first'] == 1
    assert row['source_coordinates']['count'] == 1


@pytest.mark.parametrize('change', ['async', 'other_actor', 'other_section', 'later_source', 'other_inner'])
def test_local_order_requires_its_own_evidence(change):
    args = fixture()
    facts, graph, events, _, protocol, _ = args
    if change == 'async':
        events['data'].completion = 'async'
    elif change == 'other_actor':
        facts.actor_covers = lambda a, b: False
    elif change == 'other_section':
        graph.views['data']['section_ref'] = 'prefix'
    elif change == 'later_source':
        graph.views['data']['order'] = (2,)
    else:
        protocol['source_inner_bindings'] = (('inner', 3),)
    assert not local_arrival_completion(*args)
    assert not graph.rows


def test_async_completion_proof_is_not_replaced_by_local_order():
    args = fixture()
    args[-1]['source_basis'] = 'queue_completion_before_arrival'
    assert not local_arrival_completion(*args)
    assert not args[1].rows
