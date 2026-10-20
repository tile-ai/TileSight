"""Collector evidence is ordered, detached, and does not imply protocol coverage."""

from dataclasses import FrozenInstanceError

import pytest

from conftest import example_profile, needs_tilelang, needs_tilesight
from tilesight_for_tilelang.semantics.collector import EventCollector, freeze, occurrences
from tilesight_for_tilelang.semantics.contracts import (
    LoopN, Op, ParticipationDomain, Slice, SourceRef)
from tilesight_for_tilelang.semantics.provenance import semantic_nodes


def test_snapshot_detaches_all_mutable_adapter_fields():
    op = Op('load', 'a', src=Slice('A', (('tile', 'k'),)), dst='s', inputs=('x',))
    loop = LoopN('k', 3, 2, body=[op], issue_order={'p': ['a']}, meta={'p': {'pre': {('arrive', 1): 2}}})
    saved = freeze(loop)
    before = repr(saved)
    op.src.items = (('tile', 'other'),)
    op.inputs = ('new',)
    op.window = 9
    loop.issue_order['p'].append('b')
    loop.meta['p']['pre'][('arrive', 1)] = 99
    loop.body.clear()
    assert repr(saved) == before
    with pytest.raises(FrozenInstanceError):
        saved.kind = 'changed'


def test_deferred_event_finalization_preserves_source_order():
    collector = EventCollector()
    first = collector.reserve(SourceRef(('store',)), 'store', ParticipationDomain(), ())
    second = collector.reserve(SourceRef(('wait',)), 'evaluate', ParticipationDomain(), ())
    collector.finish(second, ())
    collector.finish(first, (Op('elementwise', 'work'),))
    assert [event.event_id for event in collector.events] == [0, 1]
    assert dict(collector.events[0].products[0].fields)['name'] == 'work'


@needs_tilelang
def test_flatten_store_effect_store_has_original_event_order():
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.analyze import _Walker
    from tilesight_for_tilelang.semantics.context import ExpressionContext
    from tilesight_for_tilelang.semantics.structure import extract_structure
    t = tvm.tirx
    i = t.Var('i', 'int32')
    output = t.decl_buffer((8,), 'float32', scope='local')
    body = t.SeqStmt([t.BufferStore(output, t.FloatImm('float32', 1), [i]),
                     t.Evaluate(t.call_intrin('handle', 'tirx.tvm_storage_sync', 'shared')),
                     t.BufferStore(output, t.FloatImm('float32', 2), [i])])
    walker = _Walker.__new__(_Walker)
    walker.tirx, walker.env = t, ExpressionContext({})
    walker._elementwise = lambda store, value, lanes, actor, out: out.append(
        (actor, Op('elementwise', 'work%d' % len(out))))
    out = []
    walker._parallel(extract_structure(t.For(i, 0, 8, t.ForKind.PARALLEL, body)), (0, 32), out)
    events = walker._events().events
    assert [event.kind for event in events] == ['store', 'evaluate', 'store']
    assert [len(event.products) for event in events] == [1, 0, 1]
    assert events[1].effects[0].call == 'tirx.tvm_storage_sync'
    assert events[1].root_effect_indices == (0,)
    assert all(event.owning_loops[0].execution == 'element_parallel' for event in events)
    assert all(event.participation.logical_lanes for event in events)
    assert all(event.participation.physical_threads == (0, 32) for event in events)


@needs_tilelang
def test_selected_slot_has_source_loop_but_one_execution():
    from test_loop_context import fixture, run
    t, x, k, env, walker, observed = fixture()
    # Selector is invariant and in [0,8), so the existing rewrite visits once.
    run(walker, t.For(k, 0, 8, t.ForKind.SERIAL, t.IfThenElse(k == 3, t.Evaluate(42), None)))
    events = walker._events().events
    assert len(events) == 1 and len(observed) == 1
    owner = events[0].owning_loops[0]
    assert owner.execution == 'selected_slot' and owner.extent == 8
    assert int(owner.selector) == 3
    assert not getattr(walker, 'source_loop_context', ())


@needs_tilelang
def test_tile_call_is_captured_before_interpretation_changes_scalar_state():
    from tilelang import tvm
    from test_loop_context import fixture, run
    t, x, k, env, walker, observed = fixture()
    output = t.decl_buffer((1,), 'float32', scope='local')
    call = t.call_intrin('handle', tvm.ir.Op.get('tl.tileop.fill'), t.BufferLoad(output, [0]), t.BufferLoad(x, [0]))
    def evaluate(value, actor, out):
        env.assign_scalar(x, t.IntImm('int32', 9))
        out.append((actor, Op('elementwise', 'fill')))
    walker._evaluate = evaluate
    result = run(walker, t.Evaluate(call))
    assert int(walker.call_sites[0][1].operands[1]) == 5
    assert int(env.subst(t.BufferLoad(x, [0]))) == 9
    assert result[0][1].call_facts is walker.call_sites[0][1]
    assert walker._events().events[0].call is walker.call_sites[0][1]


@needs_tilelang
def test_expression_collectives_are_not_statement_issue_order():
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.analyze import _Walker
    from tilesight_for_tilelang.semantics.context import ExpressionContext
    from tilesight_for_tilelang.semantics.structure import extract_structure
    t = tvm.tirx
    output = t.decl_buffer((1,), 'float32', scope='local')
    a = t.call_intrin('float32', tvm.ir.Op.get('tl.shfl_sync'), t.IntImm('uint32', 4294967295),
                     t.FloatImm('float32', 1), 0, 32)
    b = t.call_intrin('float32', tvm.ir.Op.get('tl.shfl_sync'), t.IntImm('uint32', 4294967295),
                     t.FloatImm('float32', 2), 1, 32)
    walker = _Walker.__new__(_Walker)
    walker.tirx, walker.env = t, ExpressionContext({})
    walker._scope = lambda buffer: 'local'
    walker._elementwise = lambda stmt, value, lanes, actor, out: out.append((actor, Op('elementwise', 'sum')))
    walker._stmt(extract_structure(t.BufferStore(output, a + b, [0])), (0, 32), [])
    event = walker._events().events[0]
    assert len(event.effects) == 2
    assert event.effect_order == 'expression_occurrences_unordered'
    assert event.root_effect_indices == ()
    # Evaluate is a statement container, not proof that its operands are root effects.
    walker._evaluate = lambda value, actor, out: out.append((actor, Op('elementwise', 'fill')))
    fill = t.call_intrin('handle', tvm.ir.Op.get('tl.tileop.fill'), t.BufferLoad(output, [0]), a + b)
    walker._stmt(extract_structure(t.Evaluate(fill)), (0, 32), [])
    event = walker._events().events[-1]
    assert len(event.effects) == 2 and event.root_effect_indices == ()
    assert event.effect_order == 'expression_occurrences_unordered'


@needs_tilelang
def test_proven_true_element_guard_is_retained_at_reservation():
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.analyze import _Walker
    from tilesight_for_tilelang.semantics.context import ExpressionContext
    from tilesight_for_tilelang.semantics.structure import extract_structure
    t = tvm.tirx
    i = t.Var('i', 'int32')
    output = t.decl_buffer((8,), 'float32', scope='local')
    body = t.IfThenElse(i < 8, t.BufferStore(output, t.FloatImm('float32', 1), [i]), None)
    walker = _Walker.__new__(_Walker)
    walker.tirx, walker.env = t, ExpressionContext({})
    walker._elementwise = lambda *args: None
    walker._parallel(extract_structure(t.For(i, 0, 8, t.ForKind.PARALLEL, body)), (0, 32), [])
    event = walker._events().events[0]
    assert event.participation.predicates and event.participation.guard_facts
    assert int(event.participation.guard_facts[0][1]) == 1


@needs_tilelang
def test_barrier_counts_are_closed_at_declaration_and_storage_identity_is_reused():
    from test_loop_context import fixture, run
    t, x, k, env, walker, observed = fixture()
    data = t.Var('bar', 'handle')
    env.bind_value(k, t.IntImm('int32', 7))
    block = t.SBlock([], [], [], 'root', t.Evaluate(0), annotations={'barrier_init': {data: [k]}})
    run(walker, block)
    env.bind_value(k, t.IntImm('int32', 9))
    run(walker, block)
    first, second = walker._events().declarations
    assert first.count_values == (7,) and second.count_values == (9,)
    assert first.slots == 1 and first.counts[0].same_as(k)
    assert first.storage_id == second.storage_id and first.storage_id.startswith('barrier:')
    assert first.data.same_as(data) and not getattr(walker, 'names', {})
    # Unresolved runtime data is captured, not consumed to invent a count.
    count = t.Var('runtime_count', 'int32')
    run(walker, t.SBlock([], [], [], 'root', t.Evaluate(0), annotations={'barrier_init': {data: [count]}}))
    unknown = walker._events().declarations[-1]
    assert unknown.count_values == (None,) and unknown.count_reasons == ('not_constant_at_declaration',)


@needs_tilelang
@pytest.mark.parametrize('annotation', [7, {'not_a_pointer': 7}])
def test_unexpected_barrier_annotation_is_retained_without_new_refusal(annotation):
    from test_loop_context import fixture, run
    t, x, k, env, walker, observed = fixture()
    run(walker, t.SBlock([], [], [], 'root', t.Evaluate(0), annotations={'barrier_init': annotation}))
    declaration = walker._events().declarations[0]
    assert declaration.status == 'recorded_unproven' and declaration.declaration_reason
    assert declaration.slots is None


def test_binding_does_not_silently_drop_a_second_occurrence():
    collector = EventCollector()
    index = collector.reserve(SourceRef(('work',)), 'evaluate', ParticipationDomain(), ())
    op = Op('elementwise', 'work')
    collector.finish(index, (op,))
    assert [binding.canonical_path for binding in collector.bindings([op, op])] == [(0,), (1,)]


@needs_tilelang
def test_source_loop_extent_detaches_mutable_cta_trip_wrapper():
    from test_loop_context import fixture, run
    from tilesight_for_tilelang.semantics.contracts import CtaTrips
    from tilesight_for_tilelang.semantics.structure import extract_structure
    t, x, k, env, walker, observed = fixture()
    count = t.Var('count', 'int32')
    trips = CtaTrips(count)
    tree = extract_structure(t.For(k, 0, count, t.ForKind.SERIAL, t.Evaluate(0)))
    with walker._evidence_loop(tree, 0, trips):
        run(walker, t.Evaluate(0))
    trips.expr = t.IntImm('int32', 99)
    assert walker._events().events[0].owning_loops[0].extent.same_as(count)


def test_reroll_candidate_preserves_removed_work_and_pre_mutation_fields():
    from test_provenance import declared_op, src
    from tilesight_for_tilelang.semantics.program import _reroll
    from tilesight_for_tilelang.semantics.contracts import Buf
    buffers = {n: Buf(n, 'register', (32,), 'fp32', base=n) for n in ('a', 'b', 'c', 'd')}
    buffers['a'].slots = 2
    def gemm(name, output, offset):
        return declared_op('gemm', name, inputs=('a', 'b'), output=output,
                           ring=('write', offset), sources=(src(name),))
    ahead, behind = gemm('ahead', 'c', 1), gemm('behind', 'd', 0)
    peeled, drained = gemm('peeled', 'c', 1), gemm('drained', 'd', 0)
    extra = declared_op('elementwise', 'first_only', inputs=('c',), output='c', ops=(('exp2', 1., 'sfu'),))
    loop = LoopN('k', 2, 2, body=[ahead, behind], sources=(src('loop'),))
    candidates = []
    _reroll([peeled, extra, loop, drained], 'consumer', buffers, [], candidates=candidates)
    candidate = candidates[0]
    assert len(candidate.before) == 4 and len(candidate.after) == 1
    assert dict(candidate.before[1].fields)['ops'] == (('exp2', 1., 'sfu'),)
    assert dict(candidate.before[2].fields)['trips'] == 2
    assert dict(candidate.after[0].fields)['trips'] == 3
    assert candidate.removed == ((0,), (1,), (3,))
    stable = repr(candidate)
    ahead.inputs = ('changed',)
    loop.issue_order['consumer'].clear()
    assert repr(candidate) == stable


@needs_tilesight
@pytest.mark.parametrize('name,expected_counts', [
    ('gemm', [(128, 128, 128), (128, 128, 128)]),
    ('gemm_pipelined', [(1, 1, 1, 256, 256, 256)]),
    ('gqa', [(32,), (32, 32), (32, 32), (256, 256), (256, 256)]),
])
def test_real_source_facts_are_complete_without_claiming_coverage(name, expected_counts):
    profile = example_profile(name)
    assert profile.status == 'complete', profile.refusal
    program = profile.program
    assert sorted(tuple(int(x) for x in d.counts) for d in program.barrier_declarations) == sorted(expected_counts)
    assert all(d.status == 'recorded_unproven' for d in program.barrier_declarations)
    events = program.source_events
    assert [event.event_id for event in events] == list(range(len(events)))
    assert sum(len(event.effects) for event in events) == len(program.effects)
    assert {(event.source.node_id, event.call.name) for event in events if event.call} == {
        (source.node_id, call.name) for source, call in program.call_sites}
    assert all(call.participation is not None for _, call in program.call_sites)
    assert all(event.participation.physical_threads for event in events)
    # All retained operations have a direct visitor product; source unions on
    # ancestor loops are not used to manufacture operation ownership.
    direct = {dict(product.fields)['name'] for event in events for product in event.products}
    assert {op.name for op in semantic_nodes(program.items) if isinstance(op, Op)} <= direct
    final = dict(occurrences(program.items))
    assert {binding.canonical_path for binding in program.source_product_bindings} == {
        path for path, op in final.items() if isinstance(op, Op)}
    for binding in program.source_product_bindings:
        product = events[binding.event_id].products[binding.product_index]
        assert dict(product.fields)['name'] == final[binding.canonical_path].name
    assert program.reroll_candidates
    assert all(candidate.status == 'recorded_unproven' for candidate in program.reroll_candidates)
    if name == 'gqa':
        assert any(candidate.removed for candidate in program.reroll_candidates)
        calls = [event for event in events if event.call and event.call.name == 'tl.tileop.wgmma_gemm']
        assert calls and any(event.owning_loops for event in calls)
        assert any(not event.owning_loops for event in calls)  # actual peel/drain
