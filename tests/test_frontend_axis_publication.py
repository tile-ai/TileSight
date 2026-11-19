"""Closed definition graphs supply the same loop domains to all consumers."""
import pytest
from conftest import needs_tilelang
from test_frontend_s3 import api, analyze
from tilesight_for_tilelang.frontend.query import Query

pytestmark = needs_tilelang


def fixture(unknown=False):
    _, t = api()
    state = t.decl_buffer((1,), 'int32', name='state', scope='local')
    outer, inner = t.Var('outer', 'int32'), t.Var('inner', 'int32')
    update = t.call_extern('int32', 'runtime_next', state[0]) if unknown else state[0] + 1
    body = t.SeqStmt([t.BufferStore(state, 1, [0]),
        t.For(outer, 0, 4, t.ForKind.SERIAL, t.SeqStmt([
            t.For(inner, state[0], state[0] + 2, t.ForKind.SERIAL, t.Evaluate(inner)),
            t.BufferStore(state, update, [0])]))])
    return analyze(body), outer


def test_loop_bounds_refresh_after_enclosing_backedge_closes():
    m, outer = fixture()
    q = Query(m)
    node = next(n for n in m.nodes.values() if n.kind == 'loop' and 'body/item:0' in n.node_id)
    axes = [a for c in m.contexts.values() for a in c.axes if a['axis_id'] == node.attributes['axis_id']]
    assert axes
    for a in axes:
        assert a['lower'].state == a['extent'].state == 'known'
        assert int(q.tvm.arith.Analyzer().simplify(a['lower'].value - (outer + 1))) == 0
        assert int(q.tvm.arith.Analyzer().simplify(a['extent'].value - (outer + 3))) == 0
    from tilesight_for_tilelang.frontend.dependency.facts import Facts
    assert Facts(m).axis(node)['extent'].state == 'known'
    assert not m.coordinate_bindings  # No representative-round substitution.


def test_runtime_recurrence_remains_unknown_but_not_under_construction():
    m, _ = fixture(unknown=True)
    axes = [a for c in m.contexts.values() for a in c.axes if a['extent'].state != 'known']
    assert axes
    assert all(a['extent'].reason != 'loop_backedge_pending' for a in axes)


def test_s4_rebinding_does_not_modify_source_domains():
    from tilesight_for_tilelang.frontend.scenarios import select_scenarios
    m, _ = fixture()
    before = [(c.context_id, tuple((a['axis_id'], str(a['extent'].value)) for a in c.axes))
              for c in m.contexts.values()]
    selected = select_scenarios(m)
    assert selected is not m
    assert before == [(c.context_id, tuple((a['axis_id'], str(a['extent'].value)) for a in c.axes))
                      for c in m.contexts.values()]
