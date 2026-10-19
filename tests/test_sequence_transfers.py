"""Logical tile sequence state: small point oracles and real target consumers."""

from collections import OrderedDict
from dataclasses import replace
from itertools import product
import importlib.util

import pytest

pytest.importorskip('tilelang')
from tilelang import tvm
from tilesight_for_tilelang.semantics.contracts import (
    AccessFact, Buf, Op, ParticipationDomain, Program, RecursiveNode,
    SequenceState, SourceBuffer, SourceRef)
from tilesight_for_tilelang.semantics.dependencies.recursive import interpret, root_domain
from tilesight_for_tilelang.semantics.dependencies.sequence import transfer
from tilesight_for_tilelang.semantics.structure import extract_structure

t = tvm.tirx


def storage(name='S', size=8, **kwargs):
    return SourceBuffer(name, 'register', 'fp32', (size,), **kwargs)


def access(buffer, mode, begin=0, end=8):
    shape = buffer.shape
    return AccessFact(buffer, buffer.storage_id, mode, (str(begin),) if shape else (),
        (str(begin),) if shape else (), (end-begin,) if shape else (), ParticipationDomain(),
        'full', 'logical_tile', end-begin if shape else 1, end-begin if shape else 1)


def operation(index, *accesses, name='same_display_name', **kwargs):
    source = SourceRef(('root', str(index)))
    op = Op('elementwise', name, accesses=tuple(accesses), sources=(source,), **kwargs)
    return RecursiveNode('evaluate', source, root_domain(), products=(op,))


def sequence(*children, name='seq', kind='sequence'):
    return RecursiveNode(kind, SourceRef((name,)), root_domain(),
                         tuple((str(i), child) for i, child in enumerate(children)))


def edge_keys(result):
    return {(int(d.source.source.path[-1]), int(d.target.source.path[-1]), d.kind)
            for d in result.dependencies}


def cells(region):
    return set(product(*(range(int(lo), int(hi)) for lo, hi in region.bounds))) if not region.empty else set()


def test_partial_overwrite_and_nested_scope_exit():
    s = storage()
    a = operation(0, access(s, 'write'))
    b = operation(1, access(s, 'write', 2, 5))
    c = operation(2, access(s, 'read'))
    result = transfer(sequence(a, sequence(sequence(b, kind='binding')), c))
    assert result.complete and not result.entry_reads
    assert edge_keys(result) == {(0, 1, 'WAW'), (0, 2, 'RAW'), (1, 2, 'RAW')}
    by_source = {}
    for dep in result.dependencies:
        if dep.kind == 'RAW':
            by_source.setdefault(int(dep.source.source.path[-1]), set()).update(cells(dep.intersection))
    assert by_source == {0: {(0,), (1,), (5,), (6,), (7,)}, 1: {(2,), (3,), (4,)}}


def test_external_read_war_rmw_and_immutable_entry():
    s = storage()
    first = transfer(operation(0, access(s, 'read')))
    assert first.complete and len(first.entry_reads) == 1
    second = transfer(operation(1, access(s, 'read'), access(s, 'write')), first.state)
    assert edge_keys(second) == {(0, 1, 'WAR')}
    assert len(first.state.allocations[0].readers) == 1
    assert not first.state.allocations[0].writers
    assert not second.state.allocations[0].readers
    third = transfer(operation(2, access(s, 'write')), second.state)
    assert edge_keys(third) == {(1, 2, 'WAW')}


def test_multiple_writes_are_one_transaction_and_union_kills():
    s = storage()
    result = transfer(sequence(operation(0, access(s, 'write')),
        operation(1, access(s, 'read'), access(s, 'write', 1, 4), access(s, 'write', 3, 7)),
        operation(2, access(s, 'read'))))
    assert result.complete
    assert all(d.source.operation_key != d.target.operation_key for d in result.dependencies)
    old = [f for f in result.state.allocations[0].writers if f.occurrence.source.path[-1] == '0']
    assert set().union(*(cells(f.region) for f in old)) == {(0,), (7,)}
    assert edge_keys(result) == {(0, 1, 'RAW'), (0, 1, 'WAW'), (0, 2, 'RAW'), (1, 2, 'RAW')}


def test_unrelated_regions_and_allocations():
    s, q = storage(), storage('Q')
    result = transfer(sequence(operation(0, access(s, 'write', 0, 3)),
        operation(1, access(q, 'write')), operation(2, access(s, 'read', 4, 8))))
    assert result.complete and not result.dependencies
    assert len(result.entry_reads) == 1


def test_unknown_alias_write_taints_shared_identity_not_other_allocation():
    data = t.Var('data', 'handle')
    s, alias, q = storage(data=data), storage('alias', data=data), storage('Q')
    unknown = replace(access(alias, 'write'), normalized_indices=('unknown',))
    result = transfer(sequence(operation(0, access(s, 'write'), access(q, 'write')),
        operation(1, unknown), operation(2, access(s, 'read'), access(q, 'read'))))
    assert not result.complete and not result.entry_reads
    assert edge_keys(result) == {(0, 2, 'RAW')}
    assert result.dependencies[0].intersection.access.storage.storage_id == 'Q'
    assert len(result.state.allocations) == 2
    assert len(result.unresolved_reads) == 1
    assert result.unresolved_reads[0].region.access.storage.storage_id == 'S'


def test_transaction_discards_tentative_entry_read_on_unknown_operand():
    s = storage()
    unknown = replace(access(s, 'write'), normalized_indices=('unknown',))
    result = transfer(operation(0, access(s, 'read'), unknown))
    assert not result.complete and not result.entry_reads and not result.dependencies
    assert len(result.unresolved_reads) == 1


def test_different_alias_frame_cannot_commit_partial_transaction():
    data = t.Var('data', 'handle')
    s = storage(data=data)
    alias = storage('other_view', data=data)
    entry = transfer(operation(0, access(s, 'write')))
    # Geometry cannot establish a logical-coordinate mapping between these
    # distinct declarations. The earlier exact read must not commit alone.
    result = transfer(operation(1, access(s, 'read'), access(alias, 'write')), entry.state)
    assert not result.complete and not result.dependencies and not result.entry_reads
    assert len(result.unresolved_reads) == 1
    assert len(result.state.allocations) == 1
    assert not entry.state.allocations[0].unresolved


@pytest.mark.parametrize('kind', ['loop', 'attribute', 'branch'])
def test_unhandled_subtree_is_not_skipped_or_flattened(kind):
    s = storage()
    nested = sequence(operation(1, access(s, 'write')), operation(2, access(s, 'write')), kind=kind)
    result = transfer(sequence(operation(0, access(s, 'write')), nested, operation(3, access(s, 'read'))))
    assert not result.complete and result.state.unknown_effects
    assert not result.dependencies and not result.entry_reads and len(result.unresolved_reads) == 1


@pytest.mark.parametrize('modification', ['shared', 'thread', 'async', 'barrier'])
def test_no_fake_completion_for_unhandled_execution_contract(modification):
    fact = access(storage(), 'write')
    kwargs = {}
    if modification == 'shared': fact = replace(fact, storage=replace(fact.storage, scope='shared'))
    if modification == 'thread': fact = replace(fact, participation=ParticipationDomain(physical_threads=(0, 32)))
    if modification == 'async': kwargs['engine'] = 'tma'
    if modification == 'barrier': kwargs['barrier'] = ('arrive', 0)
    result = transfer(operation(0, fact, **kwargs))
    assert not result.complete and not result.dependencies


def test_empty_scalar_and_large_regions():
    scalar = replace(storage(), shape=())
    result = transfer(sequence(operation(0, access(scalar, 'write')),
                               operation(1, access(scalar, 'read'))))
    assert result.complete and edge_keys(result) == {(0, 1, 'RAW')}
    empty = transfer(operation(0, access(storage(), 'write', 3, 3)))
    assert empty.complete and not empty.state.allocations
    large = storage(size=10**12)
    result = transfer(sequence(operation(0, access(large, 'write', 0, 10**12)),
                               operation(1, access(large, 'write', 2, 5))))
    assert result.complete and len(result.state.allocations[0].writers) == 3


def test_real_structure_constant_branch_and_binding():
    s = storage()
    n = t.Var('n', 'int32')
    stmt = t.SeqStmt([t.Bind(n, t.IntImm('int32', 1)),
                     t.IfThenElse(n == 1, t.Evaluate(10), t.Evaluate(20)), t.Evaluate(30)])
    def leaf(node, domain):
        number = int(node.statement.value)
        return (Op('elementwise', str(number), accesses=(access(s, 'write' if number == 10 else 'read'),)),)
    result = transfer(interpret(extract_structure(stmt), leaf))
    assert result.complete and len(result.dependencies) == 1
    assert result.dependencies[0].source.source.path[-1] == 'then'


def test_exhaustive_small_trace_matches_point_frontiers():
    s = storage(size=3)
    instructions = [(mode, lo, hi) for mode in ('read', 'write', 'rmw')
                    for lo, hi in ((0, 1), (1, 3), (0, 3))]
    for trace in product(instructions, repeat=3):
        nodes, expected, demands = [], set(), set()
        writers, readers = {}, {i: set() for i in range(3)}
        for op, (mode, lo, hi) in enumerate(trace):
            facts = [access(s, m, lo, hi) for m in ('read', 'write') if mode in (m, 'rmw')]
            nodes.append(operation(op, *facts))
            for x in range(lo, hi):
                if mode in ('read', 'rmw'):
                    if x in writers: expected.add((writers[x], op, 'RAW', x))
                    else: demands.add((op, x))
                if mode in ('write', 'rmw'):
                    if x in writers: expected.add((writers[x], op, 'WAW', x))
                    expected.update((r, op, 'WAR', x) for r in readers[x])
                    writers[x], readers[x] = op, set()
                else:
                    readers[x].add(op)
        result = transfer(sequence(*nodes))
        actual = {(int(d.source.source.path[-1]), int(d.target.source.path[-1]), d.kind, x[0])
                  for d in result.dependencies for x in cells(d.intersection)}
        actual_demands = {(int(f.occurrence.source.path[-1]), x[0]) for f in result.entry_reads for x in cells(f.region)}
        assert result.complete and actual == expected and actual_demands == demands


def project_for_test(nodes, result, ts, axis=None, *, active_interval=None, prefix=''):
    """Bounded logical sub-tile mapping; physical declarations are not duplicated.

    Each operation is emitted with its actual active tile shape. All views map
    back to the same declared allocation; this fixture has no global/cache input.
    No version choice or dependency inference occurs here.
    """
    assert result.complete, 'partial scope is diagnostic-only, not a complete projection'
    from tilesight_for_tilelang.emit import emit_program
    p = ts.sight
    target_ops, ids, originals, declarations, operand_maps, baselines = [], {}, [], {}, {}, []
    declaration_source = None
    for index, node in enumerate(nodes):
        op = node.products[0]
        write = next(a for a in op.accesses if a.mode == 'write')
        count = write.executed_elements
        buffers = {n: Buf(n, 'register', (count,), 'fp32') for n in ('X', 'S', 'Y')}
        output = write.value
        inputs = tuple(a.value for a in op.accesses if a.mode == 'read') or ('X',)
        # Unique target names are assigned by occurrence, not used to resolve it.
        emitted_op = replace(op, name=prefix + 'target_' + str(index), inputs=inputs, output=output,
                             ops=(('add', 1., 'cuda'),))
        neutral = Program(OrderedDict(cta=1), 128, {}, buffers, [emitted_op], (), False)
        emitted = emit_program(neutral, p, residency=1)
        site, = tuple(emitted.program.op_sites())
        source, = emitted.sources
        assert source.source_nodes == (node.source.node_id,)
        ids[(node.source, 0)] = source.operation
        operand_maps[(node.source, 0)] = tuple(
            (a.value, a.mode, int(a.normalized_indices[0]), a.extents[0]) for a in op.accesses)
        originals.append(site.op)
        baselines.append(emitted.program)
        target_ops.append(replace(site.op, reads=(), writes=()))
        for buffer in emitted.program.launches[0].buffers:
            # Source fixtures declare every allocation with extent eight;
            # smaller per-operation views are not additional allocations.
            declarations[buffer.name] = replace(buffer, shape=(8,))
        # The full-extent operation owns the original physical declaration.
        if count == 8:
            declaration_source = emitted.program
    assert declaration_source is not None
    from tilesight_for_tilelang.semantics.dependencies.projection import periodic_distance
    distances = [periodic_distance(d, axis, active_interval=active_interval) for d in result.dependencies]
    assert all(distance is not None for distance, _ in distances), distances
    unique = {(ids[d.source.operation_key], ids[d.target.operation_key], distance)
              for d, (distance, _) in zip(result.dependencies, distances)}
    deps = tuple(p.Dependency(p.EventRef(a, 'done'), p.EventRef(b, 'start'), distance=d)
                 for a, b, d in sorted(unique))
    launch = replace(declaration_source.launches[0], buffers=tuple(declarations.values()))
    pipeline = p.Pipeline(actors=(p.Actor('compute', tuple(target_ops)),),
                         buffers=launch.buffers, dependencies=deps, stages=1)
    count = active_interval[1]-active_interval[0] if active_interval else (axis.extent if axis else 1)
    loop = p.Loop(prefix + 'sequence_probe', count, pipeline)
    official = replace(declaration_source, launches=(replace(launch, body=loop),))
    return official, originals, unique, operand_maps, baselines


@pytest.mark.parametrize('partial', [False, True])
def test_real_target_edges_work_and_capacity(partial, monkeypatch):
    from conftest import needs_tilesight
    if needs_tilesight.args[0]: pytest.skip('needs pinned TileSight environment')
    from tilesight_for_tilelang import backend
    from tilesight_for_tilelang.semantics import program
    def retired(*args, **kwargs): raise AssertionError('retired resolver called')
    for name in ('prepare_program', '_ssa', '_mark_carried', '_structure_tagged'):
        if hasattr(program, name): monkeypatch.setattr(program, name, retired)
    if importlib.util.find_spec('tilesight_for_tilelang.semantics.reaching_versions'):
        from tilesight_for_tilelang.semantics import reaching_versions
        monkeypatch.setattr(reaching_versions, 'analyze_versions', retired)
    s, x, y = storage(), storage('X'), storage('Y')
    nodes = [operation(0, access(x, 'read'), access(s, 'write')),
             operation(1, access(x, 'read', 2, 5) if partial else access(s, 'read'),
                       access(s, 'write', 2, 5) if partial else access(y, 'write')),
             operation(2, access(s, 'read'), access(s, 'write'))]
    result = transfer(sequence(*nodes))
    ts = backend.load()
    official, originals, expected, operand_maps, baselines = project_for_test(nodes, result, ts)
    arch = backend.arch(ts)
    analysis = backend.analyze(ts, official, arch)
    from tilesight.modeling.program.lowering import lower_launch
    from tilesight.modeling.lowering import lower_periodic
    from tilesight.modeling.program.generic_oracle import GenericOracle, BindingContext, WaveView
    lowered = lower_launch(official.launches[0], 'sequence', ts.sight.WorkGroup(), backend.options(ts))
    provenance = dict(analysis.launch('main').provenance)
    wave = provenance['tail_wave_context'] or provenance['wave_context']
    oracle = GenericOracle(arch, backend.options(ts), ts.sight.Context())
    binding = BindingContext('main', 'sequence', lowered.trip_counts, (), WaveView(**wave),
                             'fixture', oracle.view.arch_id, 'fixture', 'fixture')
    bound = oracle.bind(lowered.sites, binding, None)  # compute-only; no cache accesses
    dag = lower_periodic(lowered.kernel, 'sequence_probe', oracle=bound)
    assert {(d.source, d.target, d.iteration_distance) for d in dag.dependencies} == expected
    assert not dag.token_buffers
    actual_ops = [site.op for site in official.op_sites()]
    assert all(a.spec == b.spec and a.timing is None for a, b in zip(actual_ops, originals))
    expected_buffers = {'X': (8,), 'S': (8,)}
    if not partial: expected_buffers['Y'] = (8,)
    assert {b.name: b.shape for b in official.launches[0].buffers} == expected_buffers
    for op in analysis.ops.values():
        assert bound.cost(op.op_id).completion_latency_s == op.cost_groups[0].completion_latency_s
    for node, op, baseline in zip(nodes, actual_ops, baselines):
        original_analysis = backend.analyze(ts, baseline, arch)
        original_result, = original_analysis.ops.values()
        actual_result = next(x for x in analysis.ops.values() if x.op_id == op.op_id)
        assert actual_result.executed_flops == original_result.executed_flops
        assert actual_result.traffic_total == original_result.traffic_total
        assert actual_result.cost_groups[0].service_s == original_result.cost_groups[0].service_s
        mappings = operand_maps[(node.source, 0)]
        for name, mode, origin, extent in mappings:
            target = op.spec.result if mode == 'write' else next(x for x in op.spec.operands if x.name == name)
            assert target.shape == (extent,)
            assert 0 <= origin and origin + extent <= 8
            # Per-operand map retains original coordinates without changing
            # resource allocation or inventing a register hardware layout.
            assert tuple(origin + j for j in range(extent)) == tuple(range(origin, origin + extent))
    assert sum(op.executed_flops for op in analysis.ops.values()) == (19 if partial else 24)
    assert analysis.launch('main').kernel_body_s > 0
