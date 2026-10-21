"""Aggregate ownership and real Sequence consumption, not a latency fit."""
from dataclasses import replace
from types import SimpleNamespace
import json

import pytest
pytest.importorskip('tilelang')
from tilelang import tvm
from conftest import example_request, example_profile, needs_tilesight
from tilesight_for_tilelang import backend
from tilesight_for_tilelang.entry import resolve
from tilesight_for_tilelang.capture import capture
from tilesight_for_tilelang.translate import translate
from tilesight_for_tilelang.emit import emit_program
from tilesight_for_tilelang.semantics.collector import occurrences
from tilesight_for_tilelang.semantics.contracts import ExecutionAxis, RecursiveNode, SourceRef
from tilesight_for_tilelang.semantics.dependencies import source_input as bridge
from tilesight_for_tilelang.semantics.dependencies.domains import with_range
from tilesight_for_tilelang.semantics.dependencies.ordinary_input import (
    aggregate_leaf, interpret_ordinary, _element_axis)
from tilesight_for_tilelang.semantics.dependencies.ordinary_projection import project_ordinary
from tilesight_for_tilelang.semantics.dependencies.recursive import enter_axis
from tilesight_for_tilelang.semantics.dependencies.sequence import _gap


def nodes(node):
    yield node
    for _, child in node.children:
        yield from nodes(child)


def test_event_replay_classifier_is_retired():
    assert not hasattr(bridge, 'source_input')
    assert not hasattr(bridge, 'loop_execution')


@pytest.fixture(scope='module', params=['gelu', 'sum'])
def real(request):
    req = example_request(request.param)
    source = resolve(req)
    captured = capture(source.prim_func, target_arch=req.target_arch,
                       pass_configs=dict(source.pass_configs))
    original, found = bridge.collect_source, []

    def observe(*args, **kwargs):
        result = original(*args, **kwargs)
        found.append(result)
        return result

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(bridge, 'collect_source', observe)
        neutral = translate(captured, req.bindings)
    parsed, = found
    return request.param, neutral, captured, parsed


def element(real):
    source = real[3]
    outer = next(n for n in nodes(source.root) if _element_axis(n) is not None)
    axes, leaf = [], outer
    while (axis := _element_axis(leaf)) is not None:
        axes.append(axis)
        leaf = leaf.children[0][1]
    event, = source.events[leaf.source]
    return outer, leaf, tuple(axes), event


def test_actual_aggregated_axes_have_one_tile_transfer(real):
    name, neutral, _, _ = real
    result = neutral.ordinary_interpretation
    assert not result.gaps and result.summary.local_complete
    expected = 3 if name == 'gelu' else 5
    assert len(result.products) == expected
    aggregate = next(x for x in result.products if len(x.consumed_axes) == 2)
    assert [a.extent for a in aggregate.consumed_axes] == ([128, 16] if name == 'gelu' else [2, 8192])
    assert all(a.execution in ('serial_element', 'parallel_element') for a in aggregate.consumed_axes)
    assert max(a.executed_elements for a in aggregate.original.accesses) == (2048 if name == 'gelu' else 16384)
    assert len(result.summary.owners) == expected
    assert all(not any(a.execution.endswith('_element') for a in o.domain.axes)
               for o in result.summary.owners)
    assert all(not d.axis_relations for c in result.summary.cells
               for case in c.summary.cases for d in case.transfer.dependencies)


def test_ordinary_aggregation_uses_product_event_not_first_same_source(real):
    source = real[3]
    events = {key: list(value) for key, value in source.events.items()}
    for key, values in events.items():
        values.insert(0, replace(values[0], event_id=-1, call=None))
    result = interpret_ordinary(replace(source, events=events))
    assert not result.gaps
    assert [p.key for p in result.products] == [p.key for p in real[1].ordinary_interpretation.products]


def test_same_printed_lane_variable_is_not_an_identity(real):
    outer, leaf, axes, event = element(real)
    product, = leaf.products
    access = next(a for a in product.accesses if a.participation.lane_bindings)
    lane, count, kind = access.participation.lane_bindings[0]
    alien = tvm.tirx.Var(lane.name, lane.dtype)
    changed = replace(access, participation=replace(access.participation,
        lane_bindings=((alien, count, kind),) + access.participation.lane_bindings[1:]))
    clone = replace(product, accesses=(changed,))
    result, reason = aggregate_leaf(replace(leaf, products=(clone,)), outer, axes, event)
    assert result is None and reason == 'aggregate_lane_identity_not_bound'


def test_partial_participant_domain_is_not_a_whole_tile(real):
    outer, leaf, axes, event = element(real)
    thread = next(a for a in leaf.domain.axes if a.execution == 'thread' and a.extent > 1)
    domain = with_range(leaf.domain, thread.variable, 0, thread.extent // 2)
    result, reason = aggregate_leaf(replace(leaf, domain=domain), outer, axes, event)
    assert result is None and reason == 'aggregate_partial_participant_or_element_domain'


def test_async_copy_is_not_ordinary_completion(real):
    source = real[3]
    leaf = next(n for n in nodes(source.root) if n.products and n.products[0].kind == 'load')
    event, = source.events[leaf.source]
    for engine in ('cp_async', 'tma'):
        clone = replace(leaf, products=(replace(leaf.products[0], engine=engine),))
        assert aggregate_leaf(clone, clone, (), event)[0] is None
    event = replace(event, call=replace(event.call, name='tl.tileop.async_copy'))
    assert aggregate_leaf(leaf, leaf, (), event)[0] is None


def test_repeated_product_invocation_is_not_lifted_twice(real):
    outer, leaf, _, _ = element(real)
    sequence = replace(leaf, kind='sequence', products=(),
                       children=(('a', leaf), ('b', leaf)))
    def rewrite(node):
        if node is leaf:
            return sequence
        return replace(node, children=tuple((r, rewrite(c)) for r, c in node.children))
    result = interpret_ordinary(replace(real[3], root=rewrite(outer)))
    assert 'aggregate_product_invocation_repeated' in result.gaps
    assert not result.products


@pytest.mark.parametrize('depth', [0, 1])
def test_removed_element_scope_cannot_discard_its_gap(real, depth):
    outer, _, _, _ = element(real)
    def insert(node, remaining):
        if remaining == 0:
            return replace(node, gaps=node.gaps + ('uninterpreted_loop_exit',))
        return replace(node, children=tuple((r, insert(c, remaining-1)) for r, c in node.children))
    result = interpret_ordinary(replace(real[3], root=insert(outer, depth)))
    assert 'uninterpreted_loop_exit' in result.gaps and not result.products


def test_temporal_loop_outside_aggregate_remains_temporal(real):
    outer, _, _, _ = element(real)
    k = tvm.tirx.Var('round', 'int32')
    axis = ExecutionAxis(SourceRef(('actual_temporal',)), k, 0, 3, 'temporal')
    def qualify(node):
        return replace(node, domain=enter_axis(node.domain, axis),
                       children=tuple((r, qualify(c)) for r, c in node.children))
    root = RecursiveNode('loop', axis.source, outer.domain,
                         (('body', qualify(outer)),))
    result = interpret_ordinary(replace(real[3], root=root))
    assert not result.gaps and result.summary.local_complete
    assert len(result.products) == 1
    owner, = result.summary.owners
    assert any(a.source == axis.source and a.extent == 3 for a in owner.domain.axes)
    assert all(a.source != axis.source for a in result.products[0].consumed_axes)
    edges = [d for c in result.summary.cells for case in c.summary.cases for d in case.transfer.dependencies]
    assert any(d.axis_relations for d in edges)


@needs_tilesight
def test_real_sequence_and_analyze_preserve_work_and_accesses(real):
    name, neutral, captured, _ = real
    ts = backend.load()
    new = emit_program(neutral, ts.sight, residency=1, mechanisms=captured.device.mechanisms)
    old = emit_program(replace(neutral, ordinary_interpretation=None), ts.sight,
                       residency=1, mechanisms=captured.device.mechanisms)
    assert not new.ordinary.gaps
    assert len(new.ordinary.consumed) == (2 if name == 'gelu' else 4)
    assert not any(s.in_pipeline for s in new.program.op_sites())
    assert all(c.source_position < c.target_position for c in new.ordinary.consumed)
    a, b = (backend.analyze(ts, e.program, backend.arch(ts)) for e in (new, old))
    def work(result):
        return {key: (o.kind, o.count, o.useful_flops, o.executed_bytes, o.traffic_total)
                for key, o in result.ops.items()}
    assert work(a) == work(b)
    assert a.launch('main').kernel_body_s == b.launch('main').kernel_body_s > 0


def builder_fixture(neutral, emitted):
    # Test reconstruction of the known fixture products, not production matching.
    ops = {op.name: op for _, op in occurrences(neutral.items)}
    return {s.operation: (ops[s.adapter_operation], s.origin) for s in emitted.sources}


@needs_tilesight
def test_incomplete_cell_keeps_known_individual_relationships(real):
    _, neutral, captured, _ = real
    ts = backend.load()
    emitted = emit_program(neutral, ts.sight, residency=1, mechanisms=captured.device.mechanisms)
    data = neutral.ordinary_interpretation
    cells = tuple(replace(c, summary=replace(c.summary,
        gaps=c.summary.gaps + (_gap(SourceRef(('uninterpreted',)), 'local_unknown'),)))
        for c in data.summary.cells)
    assert all(not c.summary.complete for c in cells)
    changed = replace(neutral, ordinary_interpretation=replace(data,
        summary=replace(data.summary, cells=cells)))
    result = project_ordinary(changed, emitted, ts.sight, builder_fixture(neutral, emitted))
    assert result.consumed == emitted.ordinary.consumed
    assert result.consumed and 'local_unknown' in result.gaps


@needs_tilesight
@pytest.mark.parametrize('mutation', ['missing', 'ambiguous', 'reverse', 'global_gap'])
def test_missing_or_unordered_actual_targets_do_not_claim_consumption(real, mutation):
    _, neutral, captured, _ = real
    ts = backend.load()
    emitted = emit_program(neutral, ts.sight, residency=1, mechanisms=captured.device.mechanisms)
    products = builder_fixture(neutral, emitted)
    if mutation == 'missing':
        products.clear()
    elif mutation == 'ambiguous':
        neutral = replace(neutral, source_product_bindings=neutral.source_product_bindings * 2)
    elif mutation == 'reverse':
        launch, = emitted.program.launches
        body = launch.body
        children = tuple(reversed(body.children))
        emitted = replace(emitted, program=replace(emitted.program, launches=(
            replace(launch, body=replace(body, children=children)),)))
    else:
        data = neutral.ordinary_interpretation
        summary = replace(data.summary, cells=(), gaps=(_gap(SourceRef(('partition',)), 'partition_gap'),))
        neutral = replace(neutral, ordinary_interpretation=replace(data, summary=summary))
    result = project_ordinary(neutral, emitted, ts.sight, products)
    assert not result.consumed and result.gaps
    if mutation == 'global_gap':
        assert 'partition_gap' in result.gaps


@needs_tilesight
def test_nested_sequences_consume_relations_without_flattening(real):
    _, neutral, captured, _ = real
    ts = backend.load()
    emitted = emit_program(neutral, ts.sight, residency=1, mechanisms=captured.device.mechanisms)
    products = builder_fixture(neutral, emitted)
    launch, = emitted.program.launches
    body = launch.body
    nested = replace(body, children=tuple(replace(body, children=(child,)) for child in body.children))
    changed = replace(emitted, program=replace(emitted.program, launches=(replace(launch, body=nested),)))
    result = project_ordinary(neutral, changed, ts.sight, products)
    assert not result.gaps and len(result.consumed) == len(emitted.ordinary.consumed)
    assert all(c.rule == 'sequence_completion' for c in result.consumed)
    old, new = (backend.analyze(ts, e.program, backend.arch(ts)) for e in (emitted, changed))
    assert old.launch('main').kernel_body_s == new.launch('main').kernel_body_s


@needs_tilesight
@pytest.mark.parametrize('trips', [1, 3])
def test_existing_round_relations_reach_actual_serial_program(real, trips):
    from tilesight_for_tilelang.semantics.contracts import LoopN, LoopOccurrence, SourceLoop
    from tilesight_for_tilelang.semantics.dependencies.loops import _relation
    _, original, captured, _ = real
    axis = ExecutionAxis(SourceRef(('serial_test',)), tvm.tirx.Var('k', 'int32'), 5, trips, 'temporal')
    node = LoopN('serial_test', trips, None, body=list(original.items))
    node._start = 5
    data = original.ordinary_interpretation
    cells = []
    for cell in data.summary.cells:
        cases = []
        for case in cell.summary.cases:
            # Projection fixture: place existing same-round edges in a repeated
            # body. Loop-closure inference has its own tests; closing the final
            # root summary would be wrong because its local allocations exited.
            edges = [_relation(edge, axis, 0, (5, 5 + trips)) for edge in case.transfer.dependencies]
            if trips > 1:
                edge = case.transfer.dependencies[0]
                repeated_write = replace(edge, target=edge.source, kind='WAW')
                edges.append(_relation(repeated_write, axis, 1, (6, 5 + trips)))
            cases.append(replace(case, transfer=replace(case.transfer, dependencies=tuple(edges))))
        cells.append(replace(cell, summary=replace(cell.summary, cases=tuple(cases))))
    data = replace(data, summary=replace(data.summary, cells=tuple(cells)))
    assert data.summary.local_complete
    neutral = replace(original, items=[node], ordinary_interpretation=data,
        source_product_bindings=tuple(replace(b, canonical_path=(0, 'body') + b.canonical_path)
                                      for b in original.source_product_bindings),
        loop_occurrences=(LoopOccurrence(SourceLoop(axis.source, axis.variable, 5, trips), node),))
    ts = backend.load()
    emitted = emit_program(neutral, ts.sight, residency=1, mechanisms=captured.device.mechanisms)
    assert not emitted.ordinary.gaps
    assert emitted.ordinary.consumed and all(c.source_iterations for c in emitted.ordinary.consumed)
    if trips > 1:
        assert any(c.rule == 'serial_iteration_completion' for c in emitted.ordinary.consumed)
    without = emit_program(replace(neutral, ordinary_interpretation=None), ts.sight,
                           residency=1, mechanisms=captured.device.mechanisms)
    a, b = (backend.analyze(ts, e.program, backend.arch(ts)) for e in (emitted, without))
    assert a.launch('main').kernel_body_s == b.launch('main').kernel_body_s > 0
    assert {key: op.count for key, op in a.ops.items()} == {key: op.count for key, op in b.ops.items()}


@needs_tilesight
def test_case_identity_survives_deduplication_and_cta_bindings_are_not_ignored(real):
    from tilesight_for_tilelang.semantics.dependencies.ordinary_coordinates import same_work_instance
    _, neutral, captured, _ = real
    data = neutral.ordinary_interpretation
    cell = data.summary.cells[0]
    case = cell.summary.cases[0]
    edge = case.transfer.dependencies[0]
    assert same_work_instance(edge.source, edge.target, case)
    axis = next(a for a in edge.target.domain.axes if a.execution == 'coherent_parameter')
    other = replace(axis, variable=tvm.tirx.Var(str(axis.variable), axis.variable.dtype))
    domain = replace(edge.target.domain, axes=tuple(other if a is axis else a for a in edge.target.domain.axes))
    assert not same_work_instance(edge.source, replace(edge.target, domain=domain), case)
    # Identical ranges/axis identities are insufficient if explicit bindings disagree.
    left, right = edge.source.domain.expression_context.fork(), edge.target.domain.expression_context.fork()
    left.vmap[axis.variable] = tvm.tirx.IntImm('int32', 0)
    right.vmap[axis.variable] = tvm.tirx.IntImm('int32', 1)
    assert not same_work_instance(
        replace(edge.source, domain=replace(edge.source.domain, expression_context=left)),
        replace(edge.target, domain=replace(edge.target.domain, expression_context=right)), case)
    doubled = replace(cell, summary=replace(cell.summary, cases=cell.summary.cases * 2))
    neutral = replace(neutral, ordinary_interpretation=replace(
        data, summary=replace(data.summary, cells=(doubled,) + data.summary.cells[1:])))
    ts = backend.load()
    emitted = emit_program(neutral, ts.sight, residency=1, mechanisms=captured.device.mechanisms)
    assert not emitted.ordinary.gaps
    assert {c.case for c in emitted.ordinary.consumed if c.case[0] == 0} == {(0, 0), (0, 1)}


@needs_tilesight
def test_same_case_distinct_operand_relations_are_not_deduplicated(real):
    from tilesight_for_tilelang.semantics.dependencies.ordinary_projection import ordinary_payload
    _, neutral, captured, _ = real
    data = neutral.ordinary_interpretation
    cell = data.summary.cells[0]
    case = cell.summary.cases[0]
    edge = case.transfer.dependencies[0]
    other = replace(edge, target=replace(edge.target, operand=edge.target.operand + 1))
    case = replace(case, transfer=replace(case.transfer, dependencies=(edge, other)))
    cell = replace(cell, summary=replace(cell.summary, cases=(case,)))
    neutral = replace(neutral, ordinary_interpretation=replace(
        data, summary=replace(data.summary, cells=(cell,))))
    ts = backend.load()
    emitted = emit_program(neutral, ts.sight, residency=1, mechanisms=captured.device.mechanisms)
    assert not emitted.ordinary.gaps and len(emitted.ordinary.consumed) == 2
    assert {c.relation_id for c in emitted.ordinary.consumed} == {0, 1}
    assert {c.relation.target.operand for c in emitted.ordinary.consumed} == {
        edge.target.operand, other.target.operand}
    payload = ordinary_payload(emitted.ordinary)
    assert {row['relation_id'] for row in payload['consumed']} == {0, 1}
    assert {row['target_operand'] for row in payload['consumed']} == {
        edge.target.operand, other.target.operand}
    assert all(row['intersection'] for row in payload['consumed'])


@needs_tilesight
@pytest.mark.parametrize('after_consumer', [False, True])
def test_every_builder_site_of_a_product_must_precede_consumer(real, after_consumer):
    _, neutral, captured, _ = real
    ts = backend.load()
    emitted = emit_program(neutral, ts.sight, residency=1, mechanisms=captured.device.mechanisms)
    products = builder_fixture(neutral, emitted)
    launch, = emitted.program.launches
    children = list(launch.body.children)
    extra = replace(children[0], op_id='extra_actual_builder_site')
    products[extra.op_id] = products[children[0].op_id]
    children.insert(2 if after_consumer else 1, extra)
    emitted = replace(emitted, program=replace(emitted.program, launches=(
        replace(launch, body=replace(launch.body, children=tuple(children))),)))
    result = project_ordinary(neutral, emitted, ts.sight, products)
    first_key = neutral.ordinary_interpretation.products[0].key
    selected = [c for c in result.consumed if c.source_key == first_key]
    if after_consumer:
        assert not selected and 'ordinary_sequence_order_reversed' in result.gaps
    else:
        assert len(selected) == 2 and not result.gaps


@needs_tilesight
@pytest.mark.parametrize('name', ['gelu', 'sum'])
def test_reports_show_sequence_consumer_without_new_pipeline(name, tmp_path):
    from tilesight_for_tilelang.report import render_html, write_tables
    from tilesight_for_tilelang.semantics.emission import annotate_trace
    profile = example_profile(name)
    payload = profile.payload()
    data = payload['emission']['ordinary_data']
    assert data['consumed'] and not data['gaps'] and data['added_dependencies'] == 0
    html = render_html(payload)
    assert 'Ordinary data dependencies' in html and 'No analyzable periodic pipeline' in html
    assert 'ordinary_dependencies.csv' in {p.name for p in write_tables(payload, tmp_path)}
    trace = profile.tilesight.sight.perfetto.perfetto_trace(profile.result)
    before = [(e.get('ts'), e.get('dur')) for e in trace['traceEvents']]
    annotate_trace(trace, profile.result, profile.emitted)
    assert before == [(e.get('ts'), e.get('dur')) for e in trace['traceEvents']]
    assert trace['adapter_ordinary_data'] == data
    json.dumps(trace)
