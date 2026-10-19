"""Symbolic invariant-loop summaries checked against small dynamic traces."""

from dataclasses import replace
from itertools import product

import pytest

pytest.importorskip('tilelang')
from tilelang import tvm
from tilesight_for_tilelang.semantics.contracts import ExecutionAxis, Op, RecursiveNode, SourceRef
from tilesight_for_tilelang.semantics.dependencies.recursive import enter_axis, interpret, root_domain
from tilesight_for_tilelang.semantics.dependencies.sequence import transfer
from tilesight_for_tilelang.semantics.dependencies.projection import periodic_distance
from tilesight_for_tilelang.semantics.dependencies.participation import refine_node
from tilesight_for_tilelang.semantics.structure import extract_structure
from test_sequence_transfers import access, cells, operation, sequence, storage, project_for_test

t = tvm.tirx


def loop(name, count, body, start=0):
    axis = ExecutionAxis(SourceRef((name,)), t.Var('k', 'int64'), start, count, 'temporal')
    def enter(node):
        return replace(refine_node(node, enter_axis(node.domain, axis)),
                       children=tuple((role, enter(child)) for role, child in node.children))
    return RecursiveNode('loop', axis.source, root_domain(), (('body', enter(body)),)), axis


def coordinates(occurrence):
    selections = occurrence.iterations
    for values in product(*(range(*s.interval) for s in selections)):
        yield dict(zip((s.axis.source for s in selections), values))


def dynamic_key(occurrence, values):
    return occurrence.source, tuple(sorted((s.path, k) for s, k in values.items()))


def edges(summary):
    result = set()
    for edge in summary.dependencies:
        for a, b in product(coordinates(edge.source), coordinates(edge.target)):
            if all(b[r.target_axis.source] - a[r.source_axis.source] == r.coordinate_delta and
                   r.target_interval[0] <= b[r.target_axis.source] < r.target_interval[1]
                   for r in edge.axis_relations):
                result.update((dynamic_key(edge.source, a), dynamic_key(edge.target, b), edge.kind, x)
                              for x in cells(edge.intersection))
    return result


def boundary(frontiers):
    return {(dynamic_key(f.occurrence, k), x) for f in frontiers
            for k in coordinates(f.occurrence) for x in cells(f.region)}


def events(node, values=None):
    values = values or {}
    if node.domain.empty:
        return
    if node.kind == 'loop':
        body = node.children[0][1]
        axis = next(a for a in body.domain.axes if a.source == node.source)
        for k in range(axis.start, axis.start+axis.extent):
            yield from events(body, {**values, axis.source: k})
    elif node.products:
        yield (node.source, tuple(sorted((s.path, k) for s, k in values.items()))), node.products[0].accesses
    else:
        for _, child in node.children:
            yield from events(child, values)


def point_oracle(node):
    writers, readers, first = {}, {}, {}
    expected, entry = set(), set()
    for key, facts in events(node):
        reads, writes = set(), set()
        for f in facts:
            assert f.storage.storage_id == 'S'
            lo = int(f.normalized_indices[0])
            (reads if f.mode == 'read' else writes).update((x,) for x in range(lo, lo+f.extents[0]))
        for x in reads:
            if x in writers: expected.add((writers[x], key, 'RAW', x))
            else: entry.add((key, x))
        for x in writes:
            if x in writers: expected.add((writers[x], key, 'WAW', x))
            expected.update((r, key, 'WAR', x) for r in readers.get(x, ()))
            first.setdefault(x, key)
            writers[x], readers[x] = key, set()
        for x in reads-writes:
            readers.setdefault(x, set()).add(key)
    return (expected, entry, {(key,x) for x,key in first.items()},
            {(key,x) for x,key in writers.items()}, {(key,x) for x,ks in readers.items() for key in ks})


def check(node):
    result = transfer(node)
    assert result.complete, result.gaps
    expected = point_oracle(node)
    assert edges(result) == expected[0]
    assert boundary(result.entry_reads) == expected[1]
    assert boundary(result.first_writes) == expected[2]
    assert boundary(tuple(f for b in result.state.allocations for f in b.writers)) == expected[3]
    assert boundary(tuple(f for b in result.state.allocations for f in b.readers)) == expected[4]
    return result


@pytest.mark.parametrize('count', [0, 1, 2, 4])
def test_small_loop_oracle_with_partial_updates(count):
    s = storage(size=3)
    choices = [(mode, lo, hi) for mode in ('read', 'write', 'rmw')
               for lo, hi in ((0, 1), (1, 3), (0, 3))]
    for a, b in product(choices, repeat=2):
        body = sequence(*(operation(i, *(access(s, m, lo, hi) for m in ('read', 'write')
                     if mode in (m, 'rmw'))) for i, (mode,lo,hi) in enumerate((a,b))))
        root, _ = loop('loop', count, body, start=2)
        check(root)


def test_three_nested_loops_have_independent_last_first_endpoints():
    s = storage()
    body = operation(0, access(s, 'read'), access(s, 'write'))
    inner, k = loop('inner', 2, body, start=3)
    middle, j = loop('middle', 3, inner, start=7)
    outer, i = loop('outer', 2, middle, start=1)
    result = check(outer)
    assert len(result.children) == 1
    assert len(result.children[0][1].children) == 1
    carry = next(d for d in result.dependencies if d.kind == 'RAW' and
                 any(r.source_axis.source == i.source and r.coordinate_delta == 1 for r in d.axis_relations))
    assert len(carry.axis_relations) == 1
    a = {x.axis.source: x.interval for x in carry.source.iterations}
    b = {x.axis.source: x.interval for x in carry.target.iterations}
    assert a[k.source] == (4, 5) and b[k.source] == (3, 4)
    assert a[j.source] == (9, 10) and b[j.source] == (7, 8)
    assert periodic_distance(carry, i)[0] is None  # no nested-axis flattening


def test_readonly_nested_families_and_external_write_read_edges():
    s = storage()
    inner, _ = loop('inner', 2, operation(1, access(s, 'read')))
    outer, _ = loop('outer', 3, inner)
    root = sequence(operation(0, access(s, 'write')), outer, operation(2, access(s, 'write')))
    result = check(root)
    for d in result.dependencies:
        if d.kind in ('RAW', 'WAR'):
            assert not d.axis_relations  # one endpoint outside both loops
            assert len(d.source.iterations) + len(d.target.iterations) == 2


def test_sibling_loops_partial_exit_and_zero_inner():
    s = storage()
    left, _ = loop('left', 3, operation(0, access(s, 'write', 1, 5)))
    empty, _ = loop('empty', 0, operation(1, access(s, 'write')))
    right, _ = loop('right', 2, sequence(empty, operation(2, access(s, 'read'))))
    check(sequence(left, right, operation(3, access(s, 'write'))))


def test_zero_count_does_not_interpret_opaque_body():
    opaque = RecursiveNode('attribute', SourceRef(('opaque',)), root_domain(), gaps=('uninterpreted',))
    root, _ = loop('zero', 0, opaque)
    result = transfer(root)
    assert result.complete and not result.state.allocations and not result.dependencies


def test_real_tir_loop_body_visited_once_and_large_count_is_constant_size():
    s = storage()
    summaries = []
    for count in (3, 10**9):
        calls = []
        k = t.Var('k', 'int64')
        stmt = t.For(k, 0, count, t.ForKind.SERIAL, t.SeqStmt([t.Evaluate(10),t.Evaluate(20)]))
        def leaf(node, domain):
            calls.append(node.source)
            facts = (access(s, 'read'), access(s, 'write')) if int(node.statement.value)==10 else (access(s, 'read'),)
            return (Op('elementwise','logical_tile',accesses=facts,sources=(node.source,)),)
        result = transfer(interpret(extract_structure(stmt), leaf))
        assert result.complete and len(calls) == 2
        summaries.append(result)
    assert len(summaries[0].dependencies) == len(summaries[1].dependencies)
    assert len(summaries[0].entry_reads) == len(summaries[1].entry_reads)


def test_varying_map_is_local_gap_not_invariant_exit():
    s, q = storage(), storage('Q')
    root, axis = loop('varying', 4, sequence())
    domain = enter_axis(root_domain(), axis)
    fact = replace(access(s, 'write', 0, 1), normalized_expressions=(axis.variable,))
    body = refine_node(operation(0, fact, access(q, 'write')), domain)
    result = transfer(replace(root, children=(('body', body),)))
    assert not result.complete and not result.state.unknown_effects
    assert any(g.reason == 'varying_loop_region_not_closed' for g in result.gaps)
    assert result.state.allocations[0].unresolved and not result.state.allocations[0].writers
    assert result.state.allocations[1].writers


def test_single_axis_projection_checks_applicability_and_self_carry():
    s = storage()
    root, axis = loop('loop', 4, operation(0, access(s,'read'),access(s,'write')), start=2)
    result = check(root)
    assert {d.kind for d in result.dependencies} == {'RAW', 'WAW'}
    assert all(d.source.operation_key == d.target.operation_key for d in result.dependencies)
    assert all(periodic_distance(d, axis) == (1, '') for d in result.dependencies)
    d = result.dependencies[0]
    restricted = replace(d, axis_relations=(replace(d.axis_relations[0], target_interval=(4,6)),))
    assert periodic_distance(restricted, axis)[0] is None
    other = replace(axis, source=SourceRef(('other',)))
    assert periodic_distance(d, other)[0] is None


def test_invariant_loop_reaches_real_program_and_backend_dag():
    from conftest import needs_tilesight
    if needs_tilesight.args[0]: pytest.skip('needs pinned TileSight environment')
    from tilesight_for_tilelang import backend
    s, x, y = storage(), storage('X'), storage('Y')
    nodes = [operation(0, access(s,'read'), access(s,'write')),
             operation(1, access(s,'read'), access(y,'write'))]
    root, axis = loop('loop', 4, sequence(*nodes), start=2)
    result = transfer(root)
    ts = backend.load()
    official, _, expected, _, _ = project_for_test(nodes, result, ts, axis)
    arch = backend.arch(ts)
    analysis = backend.analyze(ts, official, arch)
    from tilesight.modeling.program.lowering import lower_launch
    from tilesight.modeling.lowering import lower_periodic
    from tilesight.modeling.program.generic_oracle import GenericOracle, BindingContext, WaveView
    lowered = lower_launch(official.launches[0], 'loop', ts.sight.WorkGroup(), backend.options(ts))
    provenance = dict(analysis.launch('main').provenance)
    oracle = GenericOracle(arch, backend.options(ts), ts.sight.Context())
    wave = WaveView(**(provenance['tail_wave_context'] or provenance['wave_context']))
    binding = BindingContext('main', 'loop', lowered.trip_counts, (), wave,
                             'fixture', oracle.view.arch_id, 'fixture', 'fixture')
    dag = lower_periodic(lowered.kernel, 'sequence_probe', oracle=oracle.bind(lowered.sites, binding, None))
    assert {(d.source,d.target,d.iteration_distance) for d in dag.dependencies} == expected
    assert any(a==b and distance==1 for a,b,distance in expected)
    assert sum(op.executed_flops for op in analysis.ops.values()) == 64
    assert analysis.launch('main').kernel_body_s > 0


def test_serial_outer_inner_pipeline_and_exit_use_structural_completion():
    from conftest import needs_tilesight
    if needs_tilesight.args[0]: pytest.skip('needs pinned TileSight environment')
    from tilesight_for_tilelang import backend
    s, y = storage(), storage('Y')
    nodes = [operation(0, access(s,'read'), access(s,'write')),
             operation(1, access(s,'read'), access(y,'write'))]
    inner, axis = loop('inner', 4, sequence(*nodes))
    outer, _ = loop('outer', 3, inner)
    exit_node = operation(2, access(y,'read'), access(s,'write'))
    summary = transfer(sequence(outer, exit_node))
    assert summary.complete
    external = [d for d in summary.dependencies if d.target.source == exit_node.source]
    assert external and all(periodic_distance(d, axis)[0] is None for d in external)
    ts = backend.load()
    inner_program, _, _, _, _ = project_for_test(nodes, transfer(inner), ts, axis)
    exit_program, _, _, _, _ = project_for_test([exit_node], transfer(exit_node), ts)
    exit_site, = tuple(exit_program.op_sites())
    exit_op = replace(exit_site.op, op_id='exit')
    launch = inner_program.launches[0]
    # The known serial scope boundary covers all inner endpoint families. No
    # cross-Pipeline edge is fabricated, and the inner Pipeline is not flattened.
    body = ts.sight.Sequence((ts.sight.Loop('outer', 3, launch.body), exit_op), name='root')
    official = replace(inner_program, launches=(replace(launch, body=body),))
    analysis = backend.analyze(ts, official, backend.arch(ts))
    assert isinstance(official.launches[0].body.children[0].body.body, ts.sight.Pipeline)
    assert {op.op_id for op in analysis.ops.values()} == {'target_0', 'target_1', 'exit'}
    assert sum(op.executed_flops for op in analysis.ops.values()) == 200
    assert all(site.op.timing is None for site in official.op_sites())
    assert analysis.launch('main').kernel_body_s > 0
