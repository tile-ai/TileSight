"""Executable scheduling contracts, independent of the TileSight cost backend."""
import pytest
from tilesight_for_tilelang.scheduling.timeline import (
    Operation as Op, Dependency as Edge, Reservation as Use, simulate, TimelineError)


def rows(result):
    return {(e.operation, e.iteration): e for e in result.executions}


def test_issue_order_does_not_serialize_completion_and_resources_are_shared():
    ops = (Op('a', 'producer', 5, (Use('copy', 2),)),
           Op('b', 'consumer', 4, (Use('copy', 4),)), Op('c', 'consumer', 1))
    result = simulate(ops, (Edge('a', 'b', 'start'), Edge('b', 'c')), 1)
    e = rows(result)
    assert e['a', 0].launch == e['b', 0].launch == 0
    assert e['b', 0].execute == 2
    assert e['b', 0].done == e['c', 0].launch == 6
    assert result.total == 7


def test_multiple_resources_offsets_and_skip_blocked_fifo():
    # a books a future interval; b cannot cross it; c may use the other resource.
    ops = (Op('a', 'x', 10, (Use('r', 5, 5),)),
           Op('b', 'x', 6, (Use('r', 6), Use('s', 2))),
           Op('c', 'y', 2, (Use('s', 2),)))
    e = rows(simulate(ops, (), 1))
    assert e['b', 0].execute == 10
    assert e['c', 0].execute == 0


def test_cross_round_and_signed_edges_preserve_endpoints():
    edges = (Edge('a', 'b'), Edge('b', 'a', distance=1), Edge('a', 'b', distance=-1))
    # The negative edge asks a(k+1) -> b(k), contradicting b(k) -> a(k+1).
    with pytest.raises(TimelineError, match='timeline_deadlock'):
        simulate((Op('a', 'x', 2), Op('b', 'x', 1)), edges, 3)
    result = simulate((Op('a', 'x', 2), Op('b', 'x', 1)), edges[:2], 3)
    assert result.total == 9
    assert rows(result)['a', 2].launch == 6
    assert result.clipped_dependencies == 1


def test_done_target_and_zero_cost_fixed_point():
    result = simulate((Op('a', 'x', 4), Op('b', 'y', 1), Op('z', 'y', 0)),
                      (Edge('a', 'b', target_event='done'), Edge('b', 'z')), 1)
    e = rows(result)
    assert e['b', 0].execute == 0
    assert e['b', 0].done == e['z', 0].launch == 4


def test_no_implicit_actor_order_and_permutation_stability():
    ops = (Op('b', 'same', 1, (Use('r', 1),)), Op('a', 'same', 3, (Use('s', 3),)))
    assert simulate(ops, (), 2) == simulate(reversed(ops), (), 2)
    assert rows(simulate(ops, (), 1))['b', 0].execute == 0
    assert simulate(ops, (), 0).total == 0


def test_event_schedule_satisfies_original_edges_and_nonoverlap():
    ops = (Op('load', 'p', 3, (Use('mem', 2),)), Op('calc', 'c', 5, (Use('tensor', 5),)))
    edges = (Edge('load', 'calc'), Edge('calc', 'load', distance=2))
    result = simulate(ops, edges, 25)
    e = rows(result)
    for k in range(25):
        assert e['calc', k].launch >= e['load', k].done
        if k >= 2:
            assert e['load', k].launch >= e['calc', k-2].done
    for resource in ('mem', 'tensor'):
        spans = sorted((start, start+duration) for _, _, r, start, duration in result.reservations if r == resource)
        assert all(b <= c for (_, b), (c, _) in zip(spans, spans[1:]))
    assert sum(r[-1] for r in result.reservations) == 25 * 7
