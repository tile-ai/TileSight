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


def test_selected_slot_class_still_enters_recursive_selector_pass():
    k = tvm.tirx.Var('slot', 'int32')
    node = SimpleNamespace(attribute=lambda name: k if name == 'loop_var' else tvm.tirx.ForKind.SERIAL)
    axis = SimpleNamespace(variable=k, execution='selected_slot')
    assert bridge.loop_execution(node, (axis,)) == 'temporal'
    alien = SimpleNamespace(variable=tvm.tirx.Var('slot', 'int32'), execution='selected_slot')
    assert bridge.loop_execution(node, (alien,)) == 'unclassified'
    assert bridge.loop_execution(node, (axis, alien)) == 'unclassified'
    conflict = SimpleNamespace(variable=k, execution='element_serial')
    assert bridge.loop_execution(node, (axis, conflict)) == 'unclassified'


@pytest.fixture(scope='module', params=['gelu', 'sum'])
def real(request):
    req = example_request(request.param)
    source = resolve(req)
    captured = capture(source.prim_func, target_arch=req.target_arch,
                       pass_configs=dict(source.pass_configs))
    original, found = bridge.source_input, []

    def observe(*args, **kwargs):
        result = original(*args, **kwargs)
        found.append(result)
        return result

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(bridge, 'source_input', observe)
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


def test_interleaved_statements_are_not_lifted_to_whole_tile_order(real):
    outer, leaf, _, _ = element(real)
    sequence = replace(leaf, kind='sequence', products=(),
                       children=(('a', leaf), ('b', leaf)))
    def rewrite(node):
        if node is leaf:
            return sequence
        return replace(node, children=tuple((r, rewrite(c)) for r, c in node.children))
    result = interpret_ordinary(replace(real[3], root=rewrite(outer)))
    assert any('aggregate_element_nest_is_not_single_product' in g for g in result.gaps)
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
@pytest.mark.parametrize('mutation', ['missing', 'ambiguous', 'reverse', 'scope', 'global_gap'])
def test_missing_or_unordered_actual_targets_do_not_claim_consumption(real, mutation):
    _, neutral, captured, _ = real
    ts = backend.load()
    emitted = emit_program(neutral, ts.sight, residency=1, mechanisms=captured.device.mechanisms)
    products = builder_fixture(neutral, emitted)
    if mutation == 'missing':
        products.clear()
    elif mutation == 'ambiguous':
        neutral = replace(neutral, source_product_bindings=neutral.source_product_bindings * 2)
    elif mutation in ('reverse', 'scope'):
        launch, = emitted.program.launches
        body = launch.body
        children = (tuple(reversed(body.children)) if mutation == 'reverse' else
                    tuple(replace(body, children=(child,)) for child in body.children))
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
        assert not selected and 'ordinary_sequence_endpoints_not_ordered' in result.gaps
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
