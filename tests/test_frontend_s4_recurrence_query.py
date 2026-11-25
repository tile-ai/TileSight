"""Ordinary unresolved state can request, but not assume, a representative query."""
import pytest
from conftest import needs_tilelang
from test_frontend_s3 import api, analyze
from test_frontend_call_effects import intrin
from tilesight_for_tilelang.frontend.scenarios import ScenarioBuilder

pytestmark = needs_tilelang


def fixture(lower=0, *, mixed=False, periodic=False, unrelated=False, ws=False):
    tvm, t = api()
    tx, k, outer, extent = [t.Var(n, 'int32') for n in ('tx', 'k', 'outer', 'extent')]
    state = t.decl_buffer((1,), 'int32', name='state', scope='shared')
    out = t.decl_buffer((16, 32), 'int32', name='out')
    sync = lambda: t.Evaluate(intrin(t, 'int32', 'tirx.tvm_storage_sync', 'shared'))
    predicate = state[0] == 7
    if mixed:
        predicate = t.And(tx < 8, predicate)
    if periodic:
        predicate = t.And(k % 2 == 0, predicate)
    body = t.SeqStmt([
        t.IfThenElse(tx == 0, t.BufferStore(state, 7, [0]), None), sync(),
        t.For(k, lower, 4, t.ForKind.SERIAL, t.SeqStmt([
            t.IfThenElse(predicate, t.BufferStore(out, 1, [k, tx]), t.BufferStore(out, 2, [k, tx])),
            t.IfThenElse(tx == 0, t.BufferStore(state, k + tx, [0]), None), sync()]))])
    if unrelated:
        body = t.For(outer, 0, extent, t.ForKind.SERIAL, body)
    iv = t.IterVar(tvm.ir.Range(0, 32), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    source = analyze(t.AttrStmt(iv, 'thread_extent', 32, body), (out,))
    if ws:
        for n in source.nodes.values():
            n.ws_scope = True
    b = ScenarioBuilder(source)
    b.rebind()
    n = next(n for n in b.m.nodes.values() if n.kind == 'branch'
             and 'state[0]' in str(b.m.expressions[n.expr_refs['predicate']].raw))
    return b, n, source


@pytest.mark.parametrize('lower', [0, 3])
@pytest.mark.parametrize('unrelated', [False, True])
def test_unresolved_header_requests_related_representative_axis(lower, unrelated):
    b, n, source = fixture(lower, unrelated=unrelated)
    ctx = b.m.contexts[n.entry_context_ref]
    assert b.q.resolve(n.expr_refs['predicate'], ctx, 'structure').state == 'unresolved'
    assert b.choose(n)
    assert n.selected_edge == 'then' and n.selection == 'representative_round'
    request = n.attributes['representative_query_request']
    record = b.m.selections[n.node_id]
    assert {b.m.symbols[s]['name']: v for s, v in record['selection_bindings'].items()} == {'k': lower}
    assert request['header_refs'] and request['input_revision'] == b.m.model_revision
    assert not ctx.coordinate_bindings
    assert all(not x.selected_edge for x in source.nodes.values() if x.kind == 'branch')


@pytest.mark.parametrize('mode', ['mixed', 'periodic', 'ws'])
def test_representative_request_does_not_select_threads_slots_or_ws(mode):
    b, n, _ = fixture(**{mode: True})
    b.choose(n)
    assert n.selected_edge is None
    if mode in ('periodic', 'ws'):
        assert 'representative_query_request' not in n.attributes


def test_known_condition_keeps_existing_proof_path():
    b, n, _ = fixture()
    ctx = b.m.contexts[n.entry_context_ref]
    axis = next(a['axis_id'] for a in ctx.axes if a['kind'] == 'temporal_loop')
    # A caller already supplying the coordinate needs no retry marker.
    bound = b.q.session.bound_context(ctx, {axis: 0})
    b.m.contexts[n.entry_context_ref] = bound
    b.choose(n)
    assert n.selected_edge == 'then' and n.selection == 'proved'
    assert 'representative_query_request' not in n.attributes


@pytest.mark.parametrize('reason', ['publication_not_reaching', 'writer_condition',
                                  'unknown_call_evaluation', 'call_result_not_static'])
def test_unrelated_failure_does_not_request_recurrence_query(reason):
    from tilesight_for_tilelang.frontend.contracts import Fact
    b, n, _ = fixture()
    ctx = b.m.contexts[n.entry_context_ref]
    b.classify(n, ctx, b.q.resolve(n.expr_refs['predicate'], ctx, 'structure'))
    assert n.attributes['predicate_attribution']['recurrence_refs']
    assert not b.mark_recurrence_query(n, ctx, Fact.unresolved(reason, ctx.context_id))
    assert 'representative_query_request' not in n.attributes
