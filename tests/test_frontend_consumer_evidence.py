"""Each consumer uses only evidence required for its requested conclusion."""
from dataclasses import replace
from types import SimpleNamespace
import pytest
from conftest import needs_tilelang
from test_frontend_s3 import api, analyze, stores, value
from test_frontend_s4 import run
from test_frontend_s5 import bind
from test_frontend_s6_regions import fixture
from tilesight_for_tilelang.frontend.contracts import Fact
from tilesight_for_tilelang.frontend.dependency.facts import Facts
from tilesight_for_tilelang.frontend.dependency.memory_closure import close_memory

pytestmark = needs_tilelang


def test_effect_ids_and_pre_operation_state_preserve_recurrences():
    f, r, edges, memory, make, k = fixture(count=4)
    seed = make('seed', 'write')
    rd = make('atomic', 'read')
    wr = replace(rd, access_id='atomic/write', mode='write')
    rd = replace(rd, access_id='atomic/read')
    memory.consumes(seed)
    memory.consume_event((rd, wr))
    assert not r.requirements
    assert {(e.source, e.target) for e in edges.snapshot()} == {('seed', 'atomic')}
    assert memory.reads[-1].access_id != memory.writes[-1].access_id
    assert memory.reads[-1].event_ref == memory.writes[-1].event_ref == 'atomic'
    # The seed overwrites the value each round; test the recurrence separately.
    f, r, edges, memory, make, _ = fixture(count=4)
    rd = make('atomic', 'read')
    memory.consume_event((replace(rd, access_id='atomic/read'),
                          replace(rd, access_id='atomic/write', mode='write')))
    close_memory(f, r, memory, edges, 4)
    assert any(e.source == e.target == 'atomic' and e.distance == 1 for e in edges.snapshot())


def test_facts_split_read_write_without_cloning_operations():
    _, t = api()
    a = t.decl_buffer((1,), 'int32', name='a', scope='shared')
    m = bind(t.BufferStore(a, 0, [0]))
    op = stores(m)[0]
    # Exercise the generic effect contract (atomic, accumulator, opaque alike).
    op.semantics = dict(op.semantics, effects=(('address', 'read_write'),))
    event = Facts(m).event(op.instance_id, {}, '')
    assert [x.mode for x in event.accesses] == ['read', 'write']
    assert len({x.access_id for x in event.accesses}) == 2
    assert {x.event_ref for x in event.accesses} == {event.event_id}


def slot_accesses():
    _, t = api()
    k = t.Var('k', 'int32')
    a = t.decl_buffer((4, 64), 'int32', name='a', scope='shared')
    m = bind(t.For(k, 0, 4, t.ForKind.SERIAL, t.BufferStore(a, 0, [k % 2, 0])))
    f = Facts(m); event = f.event(stores(m)[0].instance_id, {}, '')
    left = replace(event.accesses[0], event_ref='left', access_id='left/write', exact=False)
    right = replace(left, event_ref='right', access_id='right/read', mode='read')
    unknown = t.decl_buffer((1,), 'int32', name='unknown')[0]
    left = replace(left, offsets=(k % 2, unknown))
    right = replace(right, offsets=(t.bitwise_xor(k % 2, 1), unknown))
    events = {x: replace(event, event_id=x) for x in ('left', 'right')}
    axis = next(a for a in m.contexts[event.context_ref].axes if a['kind']=='temporal_loop')
    return f, events, left, right, axis, k


def test_partial_slot_proof_and_cross_round_reuse():
    f, events, a, b, axis, _ = slot_accesses()
    assert f.regions.intersect(a, b, events).status == 'empty'
    assert f.regions.intersect(a, f.regions.shifted(b, events, axis, 1), events).status != 'empty'
    residual = f.regions.subtract(a, b, events)
    assert len(residual) == 1 and residual[0].access_id == a.access_id
    assert f.regions.project(residual[0], events[a.event_ref]) == f.regions.project(a, events[a.event_ref])
    assert not a.exact and not b.exact


def test_native_relation_fallback_works_per_dimension():
    f, events, a, b, _, k = slot_accesses()
    # bitwise_or is not in the symbolic coordinate grammar.
    a = replace(a, offsets=(f.t.bitwise_or(k % 2, 2), a.offsets[1]))
    b = replace(b, offsets=(k % 2, b.offsets[1]))
    assert f.regions.intersect(a, b, events).status == 'empty'


def test_unknown_dimension_does_not_establish_equality_or_coverage():
    f, events, a, b, _, _ = slot_accesses()
    b = replace(b, offsets=a.offsets)
    assert f.regions.intersect(a, b, events).status == 'unknown'
    residual = f.regions.subtract(a, b, events)
    assert len(residual) == 1 and residual[0].access_id == a.access_id
    assert f.regions.project(residual[0], events[a.event_ref]) == f.regions.project(a, events[a.event_ref])


def test_partial_dimension_can_exclude_all_positive_distances():
    f, events, a, b, axis, k = slot_accesses()
    a = replace(a, offsets=(k, a.offsets[1]))
    b = replace(b, offsets=(k, b.offsets[1]))
    assert f.regions.candidates(a, b, events, axis, 4).status == 'empty'


def test_independent_unknown_states_can_still_have_distinct_residues():
    f, r, _, _, make, k = fixture(count=8)
    state = f.t.Var('state', 'int32')
    address = state % 4 * 8 + k
    a, b = make('a', 'write', address), make('b', 'read', address)
    assert f.regions.native_disjoint(a, b, r.events, r.axis, 8)


def test_unknown_coordinate_transform_is_not_an_unrelated_field():
    from tilesight_for_tilelang.semantics.scheduling_plan.access_regions.geometry import intersect_regions
    f, events, a, b, axis, _ = slot_accesses()
    left = replace(f.regions.project(a, events[a.event_ref]),
                   reasons=('compressed_instance_address_not_concrete',))
    right = f.regions.project(b, events[b.event_ref])
    assert intersect_regions(left, right, equal_symbols=(axis['axis_id'],)).status == 'unknown'


def test_public_matching_can_exclude_distinct_storage_before_unknown_index():
    from tilesight_for_tilelang.frontend.queries.access import match
    q = SimpleNamespace(address=lambda ref, ctx: Fact.unresolved('index', value={'storage_ref':ref}))
    assert match(q, 'allocated_a', None, 'allocated_b', None) is False


def test_activation_does_not_require_a_quantity():
    from tilesight_for_tilelang.frontend.work.profiles import ProfileBuilder
    from tilesight_for_tilelang.frontend.work.integrate import number
    _, t = api()
    m = bind(t.Evaluate(t.const(0, 'int32')))
    builder = ProfileBuilder(m)
    p = dict(profile_id='test', context_revision=0, scenario_ref='s', rule_ref='r', input_version='v',
             unresolved_fields=['base_quantity_unresolved'], activation_unresolved_fields=[], integrand=None)
    assert number(builder.integrate(p, [], t.const(1, 'int64'), purpose='activation').value) == 1
    assert builder.integrate(p, []).state == 'unresolved'


def test_publication_skips_provably_unrelated_unknown_index():
    tvm, t = api()
    tx = t.Var('tx', 'int32')
    iv = t.IterVar(tvm.ir.Range(0,32), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    s = t.decl_buffer((2,32), 'int32', name='s', scope='shared')
    data = t.decl_buffer((1,), 'int32', name='data')
    out = t.decl_buffer((1,), 'int32', name='out')
    body = t.SeqStmt([t.IfThenElse(tx==0, t.SeqStmt([
        t.BufferStore(s, 7, [0,0]), t.BufferStore(s, 9, [1,data[0]])]), None),
        t.Evaluate(t.call_intrin('int32','tirx.tvm_storage_sync','shared')),
        t.BufferStore(out, s[0,0], [0])])
    m = analyze(t.AttrStmt(iv,'thread_extent',32,body), (data,out))
    assert int(value(stores(m)[-1]).value) == 7


def test_publication_matching_does_not_equate_reader_and_writer_threads():
    from tilesight_for_tilelang.frontend.query import Query
    from tilesight_for_tilelang.frontend.queries.access import match
    tvm, t = api()
    tx = t.Var('tx', 'int32')
    iv = t.IterVar(tvm.ir.Range(0, 32), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    s = t.decl_buffer((33,), 'int32', name='s', scope='shared')
    out = t.decl_buffer((32,), 'int32', name='out')
    m = analyze(t.AttrStmt(iv, 'thread_extent', 32, t.SeqStmt([
        t.BufferStore(s, 7, [tx + 1]), t.BufferStore(out, s[tx], [tx])])), (out,))
    writer, reader = stores(m)
    target = next(x.expr_ref for x in writer.operands if x.role == 'address')
    read = next(x.expr_ref for x in reader.operands if x.operand_id.endswith('/value'))
    wc, rc = m.contexts[writer.execution_context_ref], m.contexts[reader.execution_context_ref]
    q = Query(m)
    assert match(q, read, rc, target, wc) is False  # Same-lane comparison.
    assert match(q, read, rc, target, wc, independent_threads=True) is None


def test_atomic_producer_threads_do_not_classify_scalar_rescan_as_thread_filter():
    tvm, t = api()
    tx, k = t.Var('tx','int32'), t.Var('k','int32')
    iv = t.IterVar(tvm.ir.Range(0,32),tx,t.IterVar.ThreadIndex,'threadIdx.x')
    s = t.decl_buffer((2,), 'int32',name='count',scope='shared')
    out = t.decl_buffer((1,), 'int32',name='out')
    ptr = t.call_intrin('handle',tvm.ir.Op.get('tl.access_ptr'),s[k%2],1,3)
    atomic = t.Evaluate(t.call_intrin('int32',tvm.ir.Op.get('tl.atomic_add_elem_op'),ptr,1))
    body = t.SeqStmt([t.IfThenElse(tx<2,t.BufferStore(s,0,[tx]),None),
        t.For(k,0,3,t.ForKind.SERIAL,t.SeqStmt([atomic,
        t.Evaluate(t.call_intrin('int32','tirx.tvm_storage_sync','shared')),
        t.BufferStore(out,t.if_then_else(s[k%2]>16,8192,2048),[0])]))])
    m=run(t.AttrStmt(iv,'thread_extent',32,body),(out,))
    branches=[n for n in m.nodes.values() if n.attributes.get('s0_expression_branch')]
    assert branches and all(n.selected_edge=='then' for n in branches)
