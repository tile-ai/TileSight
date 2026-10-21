"""Positive legacy obligations exercised only through recursive capture/use."""
from dataclasses import replace
from collections import Counter

import pytest
from conftest import needs_tilelang, needs_tilesight
from test_recursive_value_materialization import case, counts
from test_vocabulary_adapter import nodes
from tilesight_for_tilelang.semantics.dependencies.ordinary_input import aggregate_element_work, interpret_ordinary
from tilesight_for_tilelang.semantics.recursive_program import lower_program

pytestmark = needs_tilelang


def test_one_missing_consumer_is_visible_even_with_two_other_real_consumers():
    from test_access_facts import fixture
    from test_vocabulary_adapter import collect, forbid_old_visitor, launch
    t, walker = fixture()
    bx, tx, i = [t.Var(name, 'int32') for name in ('bx', 'tx', 'i')]
    value = t.Var('value', 'float32')
    a = t.decl_buffer((8,), 'float32', name='a')
    outputs = [t.decl_buffer((8,), 'float32', name=name, scope='shared') for name in ('s', 'z', 'w')]
    body = t.For(i, 0, 8, t.ForKind.PARALLEL, t.SeqStmt([
        t.Bind(value, t.BufferLoad(a, [i]) * 2),
        *[t.BufferStore(out, expression, [i]) for out, expression in
          zip(outputs, (value + 1, value - 1, value * 3))],
    ]))
    forbid_old_visitor(walker)
    adapter, source = collect(walker, launch(t, bx, 'blockIdx.x', 1,
        launch(t, tx, 'threadIdx.x', 32, body)))
    aggregation = aggregate_element_work(source)
    clean = lower_program(source, aggregation, adapter)
    assert not clean.gaps and len(clean.bindings) == 3
    capture, = adapter.values.produced.values()
    binding = next(n for n in nodes(source.root) if n.kind == 'binding')
    uses = tuple(adapter.values.uses)
    assert len(uses) == 3 and len({u.consumer_event for u in uses}) == 3
    assert all(u.definition is capture.record.definition and u.product_keys for u in uses)
    original_products = tuple(source.originals.items())
    adapter.values.uses.remove(uses[1])
    incomplete = lower_program(source, aggregation, adapter)
    assert incomplete.gaps == ('recursive_binding_not_consumed:' + binding.source.node_id,)
    assert tuple(adapter.values.uses) == (uses[0], uses[2])
    assert adapter.values.captured(capture.record.definition) is capture
    assert tuple(source.originals.items()) == original_products


def emitted_case(family, **options):
    return emitted_source(*case(family, **options))


def emitted_source(walker, adapter, source):
    from types import SimpleNamespace
    from tilesight_for_tilelang import backend
    from tilesight_for_tilelang.emit import emit_program
    lowered = lower_program(source, aggregate_element_work(source), adapter)
    assert not lowered.gaps, lowered.gaps
    ordinary = interpret_ordinary(source)
    assert not ordinary.gaps and ordinary.summary.local_complete, ordinary.summary.gaps
    # Supply only fixture device/launch facts. The actual normalizer owns SSA,
    # collector/source bindings and target relations, exactly as in translate.
    walker.bindings = {}
    walker.transformation_sources = []
    walker.reroll_candidates = []
    threads = lowered.thread_axis.extent
    program = lowered.prepare(SimpleNamespace(device=SimpleNamespace(threads=(threads, 1, 1), thread_count=threads)), adapter)
    program.ordinary_interpretation = ordinary
    ts = backend.load()
    emitted = emit_program(program, ts.sight, residency=1)
    assert not emitted.operand_bindings.gaps, emitted.operand_bindings.gaps
    assert not emitted.ordinary.gaps, emitted.ordinary.gaps
    edges = [d for cell in ordinary.summary.cells for c in cell.summary.cases for d in c.transfer.dependencies]
    assert Counter((r.source_key, r.target_key, r.kind) for r in emitted.ordinary.consumed) == Counter(
        (d.source.product_key, d.target.product_key, d.kind) for d in edges)
    assert set(dict(emitted.ordinary.product_sites)) == set(source.originals)
    return walker, source, ts, emitted, backend.analyze(ts, emitted.program, backend.arch(ts))


@needs_tilesight
@pytest.mark.parametrize('scope', ['shared', 'shared.dyn'])
@pytest.mark.parametrize('in_place', [False, True])
def test_shared_arithmetic_store_has_one_physical_write_without_binding_special_cases(scope, in_place):
    from test_access_facts import fixture
    from test_vocabulary_adapter import collect, launch
    t, w = fixture()
    bx, tx, i = [t.Var(n, 'int32') for n in ('bx', 'tx', 'i')]
    a = t.decl_buffer((8,), 'float32', name='a')
    s = t.decl_buffer((8,), 'float32', name='s', scope=scope)
    statement = launch(t, bx, 'blockIdx.x', 1, launch(t, tx, 'threadIdx.x', 32,
        t.For(i, 0, 8, t.ForKind.PARALLEL, t.BufferStore(s, t.BufferLoad(s if in_place else a, [i]) * 2, [i]))))
    adapter, source = collect(w, statement)
    node = next(n for n in nodes(source.root) if n.kind == 'store')
    physical = [(p, a) for p in node.products for a in p.accesses if a.mode == 'write' and not a.storage.synthetic]
    assert len(physical) == 1 and physical[0][0].kind == 'move'
    compute = next(p for p in node.products if p.kind == 'elementwise')
    assert {n: c for n, c, _ in compute.ops} == {'mul': 1}
    assert all(a.storage.synthetic for a in compute.accesses if a.mode == 'write')
    move = physical[0][0]
    assert move.src == compute.output and move.engine == 'ldst'
    assert source.event_for(node.source, compute) is source.event_for(node.source, move)
    w, source, ts, emitted, result = emitted_source(w, adapter, source)
    stores = [site.op for site in emitted.program.op_sites() if isinstance(site.op, ts.sight.Store)]
    assert len(stores) == 1
    measured = result.ops['main/' + stores[0].op_id]
    assert measured.executed_bytes == measured.traffic_total.value('smem_write_bytes') == 32
    assert all(dict(c.service_s)['smem'] > 0 for c in measured.cost_groups)


@pytest.mark.parametrize('family', ['basic', 'diamond', 'alias', 'load_identity', 'cast', 'identity'])
def test_every_synthetic_read_has_an_actual_preceding_producer(family):
    walker, adapter, source = case(family)
    produced = set()
    for op in source.originals.values():
        for access in op.accesses:
            if access.mode == 'read' and access.storage.synthetic:
                assert access.value in produced
        produced.update(a.value for a in op.accesses if a.mode == 'write')
    assert not lower_program(source, aggregate_element_work(source), adapter).gaps


def test_parameter_and_aliases_are_inline_without_capture_work():
    walker, adapter, source = case('parameter')
    bindings = [n for n in nodes(source.root) if n.kind == 'binding']
    assert len(bindings) == 3 and all(not n.products for n in bindings)
    assert all(adapter.values.captured(n.binding_output.definition).value.scalar is not None for n in bindings)
    assert counts(walker, source) == {'add': 8, 'sub': 8}
    assert not lower_program(source, aggregate_element_work(source), adapter).gaps


def test_interleaved_alias_preserves_capture_store_alias_store_events():
    walker, adapter, source = case('interleaved')
    events = [n for n in nodes(source.root) if n.kind in ('binding', 'store')]
    assert [n.kind for n in events] == ['binding', 'store', 'binding', 'store']
    assert not events[2].products
    first, second = [adapter.values.captured(n.binding_output.definition) for n in events if n.kind == 'binding']
    assert first.value is second.value and first.operand.symbol.same_as(second.operand.symbol)
    assert counts(walker, source) == {'mul': 8, 'add': 8, 'sub': 8}
    assert not lower_program(source, aggregate_element_work(source), adapter).gaps


def test_thread_serial_coordinates_keep_physical_source_map():
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.dependencies.element_interchange import _canonical
    walker, adapter, source = case(physical=True)
    assert counts(walker, source) == {'mul': 256, 'add': 256, 'sub': 256}
    load, = [p for p in source.originals.values() if p.kind == 'load']
    physical = load.accesses[0]
    tx, lane, start, count = physical.participation.lane_coordinates[0]
    assert (start, count) == (0, 128)
    serial = next(v for v, _, kind in physical.participation.lane_bindings if kind == 'serial')
    analyzer = tvm.arith.Analyzer()
    assert analyzer.can_prove_equal(physical.normalized_expressions[0], 128 * serial + lane)
    binding = next(n for n in nodes(source.root) if n.kind == 'binding')
    axes = tuple(a for a in binding.domain.axes if a.execution.endswith('_element'))
    canonical = _canonical(physical, binding, axes)
    assert analyzer.can_prove_equal(canonical.normalized_expressions[0], 128 * serial + tx)
    assert not analyzer.can_prove_equal(canonical.normalized_expressions[0], 2 * tx + serial)
    assert physical.executed_elements == physical.footprint_elements == 256
    assert not lower_program(source, aggregate_element_work(source), adapter).gaps
    capture = next(p for p in source.originals.values() if p.kind == 'elementwise')
    assert load.dst in capture.inputs
    captured, = adapter.values.produced.values()
    logical = captured.value.access
    assert logical.storage.shape == (128, 2) and logical.extents == (1, 1)
    assert len(logical.normalized_expressions) == 2
    assert logical.normalized_expressions[0].same_as(lane)
    assert logical.normalized_expressions[1].same_as(serial)
    # Logical register coordinates must not replace physical source addresses.
    assert not analyzer.can_prove_equal(2 * logical.normalized_expressions[0] + serial,
                                        physical.normalized_expressions[0])
    from tilesight_for_tilelang.semantics.dependencies.regions import normalize
    from tilesight_for_tilelang.semantics.target import mapped_input_descriptor
    context = captured.record.context.fork()
    for var, extent, _kind in logical.participation.lane_bindings:
        if var not in context.ranges:
            context.bind_range(var, tvm.ir.Range.from_min_extent(0, extent))
        else:
            assert int(context.ranges[var].min) == 0 and int(context.ranges[var].extent) == extent
    bounds = lambda access: tuple(tuple(int(x) for x in pair) for pair in normalize(access, context).bounds)
    assert bounds(logical) == ((0, 128), (0, 2))
    assert bounds(physical) == ((0, 256),)
    consumer = next(p for p in source.originals.values() if logical.value in p.mapped_inputs)
    descriptor = mapped_input_descriptor(consumer, logical.value)
    assert descriptor['accesses'][0]['normalized_indices'] == list(logical.normalized_indices)
    assert descriptor['accesses'][0]['extents'] == [1, 1]
    for access in capture.accesses:
        assert access.executed_elements == access.footprint_elements == 256


@needs_tilesight
def test_thread_serial_actual_products_and_dependencies_reach_official_analysis():
    walker, source, ts, emitted, result = emitted_case('basic', physical=True)
    assert counts(walker, source) == {'mul': 256, 'add': 256, 'sub': 256}
    stores = [s.op for s in emitted.program.op_sites() if isinstance(s.op, ts.sight.Store)]
    assert len(stores) == 2
    for store in stores:
        measured = result.ops['main/' + store.op_id]
        assert measured.executed_bytes == 1024
        assert measured.traffic_total.value('smem_write_bytes') == 1024


def test_original_index_alias_survives_normalized_coordinate_projection():
    walker, adapter, source = case(index_alias=True)
    bindings = [n for n in nodes(source.root) if n.kind == 'binding']
    assert not bindings[0].products
    load, = [p for p in source.originals.values() if p.kind == 'load']
    access = load.accesses[0]
    assert access.indices == ('original_index_alias',)
    assert access.normalized_indices == ('i',)
    assert not access.index_expressions[0].same_as(access.normalized_expressions[0])
    assert counts(walker, source) == {'mul': 8, 'add': 8, 'sub': 8}
    assert not lower_program(source, aggregate_element_work(source), adapter).gaps


def test_known_index_table_is_not_silently_accepted_without_its_runtime_load():
    walker, adapter, source = case(index_lookup=True)
    binding = next(n for n in nodes(source.root) if n.kind == 'binding')
    # Known contents can resolve the access coordinate. They do not account
    # for the runtime index-table read; this remains a localized use gap.
    assert not binding.products
    lowered = lower_program(source, aggregate_element_work(source), adapter)
    assert 'recursive_binding_not_consumed:' + binding.source.node_id in lowered.gaps
    assert counts(walker, source) == {'mul': 8, 'add': 8, 'sub': 8}


@pytest.mark.parametrize('same_input', [False, True])
def test_scaled_operands_preserve_physical_identity_and_actual_load_inputs(same_input):
    from test_access_facts import fixture
    from test_vocabulary_adapter import collect, forbid_old_visitor, launch
    t, walker = fixture()
    bx, tx, i = [t.Var(n, 'int32') for n in ('bx', 'tx', 'i')]
    a, b = [t.decl_buffer((8,), 'float32', name=n) for n in ('a', 'b')]
    s = t.decl_buffer((8,), 'float32', name='s', scope='shared')
    v = t.Var('v', 'float32')
    raw = t.BufferLoad(a, [i]) * 2 + t.BufferLoad(a if same_input else b, [i]) * 2
    statement = launch(t, bx, 'blockIdx.x', 1, launch(t, tx, 'threadIdx.x', 32,
        t.For(i, 0, 8, t.ForKind.PARALLEL, t.SeqStmt([t.Bind(v, raw), t.BufferStore(s, v, [i])]))))
    forbid_old_visitor(walker)
    adapter, source = collect(walker, statement)
    captured, = adapter.values.produced.values()
    loads = [p for _, p in captured.products if p.kind == 'load']
    compute, = [p for _, p in captured.products if p.kind == 'elementwise']
    assert len(loads) == len(compute.inputs) == (1 if same_input else 2)
    assert set(compute.inputs) == {p.dst for p in loads}
    assert {n: c for n, c, _ in compute.ops} == ({'add': 1, 'mul': 1} if same_input else {'fma': 1, 'mul': 1})
    assert all(p.accesses[0].indices == ('i',) and p.accesses[0].storage.data is not None for p in loads)
    assert not lower_program(source, aggregate_element_work(source), adapter).gaps


@needs_tilesight
def test_overwrite_retains_physical_war_raw_and_official_sequence_order():
    walker, source, ts, emitted, result = emitted_case('overwrite')
    ordinary = interpret_ordinary(source)
    edges = [d for cell in ordinary.summary.cells for c in cell.summary.cases for d in c.transfer.dependencies]
    loads = [p for p in source.originals.values() if p.kind == 'load']
    store, = [p for p in source.originals.values() if p.kind == 'store']
    key = lambda p: next(k for k, v in source.originals.items() if v is p)
    assert any(d.kind == 'WAR' and d.source.operation_key == key(loads[0])
               and d.target.operation_key == key(store) for d in edges)
    assert any(d.kind == 'RAW' and d.source.operation_key == key(store)
               and d.target.operation_key == key(loads[1]) for d in edges)
    trace = {e.op_id: e for e in result.regions['main'].groups[0].completion_trace}
    for before, after in zip([loads[0], store, loads[1]], [store, loads[1]]):
        assert trace[after.name].start_s >= trace[before.name].start_s + trace[before.name].completion_latency_s - 1e-20


@needs_tilesight
@pytest.mark.parametrize('family', ['identity', 'cast', 'load_identity'])
def test_real_recursive_products_receive_official_costs_without_extra_conversions(family):
    walker, source, ts, emitted, result = emitted_case(family)
    operations = list(source.originals.values())
    sites = emitted.program.op_sites()
    assert len(sites) == len(operations)
    assert all(s.source_nodes for s in emitted.sources)
    trace = {e.op_id: e for e in result.regions['main'].groups[0].completion_trace}
    for before, after in zip(operations, operations[1:]):
        assert trace[after.name].start_s + 1e-20 >= trace[before.name].start_s + trace[before.name].completion_latency_s
    stores = [s.op for s in sites if isinstance(s.op, ts.sight.Store)]
    assert len(stores) == 2
    for store in stores:
        measured = result.ops['main/' + store.op_id]
        assert measured.executed_bytes == 32
        assert measured.traffic_total.value('smem_write_bytes') == 32
        assert all(dict(c.service_s)['smem'] > 0 for c in measured.cost_groups)
    assert counts(walker, source) == ({'mul': 8} if family == 'identity' else
                                    {'convert': 8, 'add': 8, 'sub': 8} if family == 'cast' else {})


@pytest.mark.parametrize('change', ['missing', 'witness'])
def test_registry_requires_the_original_immutable_witness(change):
    from tilesight_for_tilelang.errors import Refusal
    walker, adapter, source = case()
    capture, = adapter.values.produced.values()
    context = capture.record.context.fork()
    var = capture.record.statement.var
    if change == 'missing':
        del context.definitions[var]
    else:
        context.definitions[var] = None
    with pytest.raises(Refusal, match='does not match|missing this occurrence'):
        context.with_value_operands(adapter.values)


def test_same_printed_definition_name_keeps_two_values():
    walker, adapter, source = case('same_name')
    records = list(adapter.values.produced.values())
    assert len(records) == 2
    assert records[0].operand.variable.name == records[1].operand.variable.name
    assert not records[0].operand.variable.same_as(records[1].operand.variable)
    assert not records[0].operand.symbol.same_as(records[1].operand.symbol)
    assert records[0].value.buffer.name != records[1].value.buffer.name
    assert counts(walker, source) == {'mul': 16, 'add': 8, 'sub': 8}
    assert not lower_program(source, aggregate_element_work(source), adapter).gaps


@pytest.mark.parametrize('bad', ['witness', 'dtype', 'source_symbol', 'duplicate'])
def test_callers_cannot_forge_value_projection_symbols(bad):
    from tilelang import tvm
    from tilesight_for_tilelang.errors import Refusal
    from tilesight_for_tilelang.semantics.contracts import DefinitionOperand
    walker, adapter, source = case()
    capture, = adapter.values.produced.values()
    var, witness = capture.operand.variable, capture.record.definition
    symbol = tvm.tirx.Var('logical', 'int32' if bad == 'dtype' else 'float32')
    if bad == 'witness':
        witness = None
    elif bad == 'source_symbol':
        symbol = var
    operand = DefinitionOperand(var, witness, symbol)
    with pytest.raises(Refusal, match='EXPRESSION_DEFINITION_UNSUPPORTED'):
        capture.record.context.with_value_operands((operand, operand) if bad == 'duplicate' else (operand,))
