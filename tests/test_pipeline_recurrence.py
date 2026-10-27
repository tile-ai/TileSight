"""Cross-round geometry/state closure, with event-level finite reference checks."""
import random

import pytest

from tilesight_for_tilelang.semantics.dependency_pass.relative import Affine, Modulo, IntervalMap, SymbolicRegion
from tilesight_for_tilelang.semantics.scheduling_plan.pipeline_state import ForwardMemoryState, MemoryUse
from tilesight_for_tilelang.semantics.scheduling_plan.pipeline_recurrence import close_memory_recurrence


def use(offset=0, extent=1, *, slope=0, modulus=None, definite=True, storage='S', extra=()):
    value = Affine((('k', slope), *extra), offset)
    if modulus is not None:
        value = Modulo(value, modulus)
    region = SymbolicRegion(storage, storage, (IntervalMap(value, extent),), frame_basis='test_injective')
    return MemoryUse(region, f'{storage}:{offset}:{extent}', definite)


def run(ops, trips=8, **kwargs):
    state = ForwardMemoryState(equal_symbols=('k',))
    for name, reads, writes in ops:
        state.process(name, reads=reads, writes=writes)
    return state, close_memory_recurrence(state.snapshot(), 'k', trip_count=trips, equal_symbols=('k',), **kwargs)


def rows(result, kind):
    return {(e.source, e.target, e.distance) for e in result.relations if any(r[0] == kind for r in e.reasons)}


def test_fixed_storage_reuse_and_self_update():
    _, result = run([('W', (), (use(),)), ('R', (use(),), ())])
    assert rows(result, 'WAR') == {('R', 'W', 1)}
    assert rows(result, 'WAW') == {('W', 'W', 1)}
    state, result = run([('U', (use(),), (use(),))])
    assert rows(result, 'RAW') == {('U', 'U', 1)}
    assert len(state.snapshot().incoming_reads) == 1  # First-round initialization survives.


@pytest.mark.parametrize('distance', [1, 2, 5])
def test_constant_shift_retains_symbolic_axis(distance):
    state, result = run([('W', (), (use(slope=1),)), ('R', (use(-distance, slope=1),), ())])
    assert rows(result, 'RAW') == {('W', 'R', distance)}
    assert not result.findings
    assert state.snapshot().outgoing_writes[0].use.region.dimensions[0].start.terms == (('k', 1),)


def test_ring_slots_reuse_at_period_not_distance_one():
    slot = use(slope=1, modulus=3)
    _, result = run([('W', (), (slot,)), ('R', (slot,), ())])
    assert rows(result, 'WAR') == {('R', 'W', 3)}
    assert rows(result, 'WAW') == {('W', 'W', 3)}
    assert not result.findings


def test_nearer_writer_replaces_stale_source_per_region():
    _, result = run([('old', (), (use(0, 4, slope=4),)),
                     ('recent', (), (use(-8, 2, slope=4),)),
                     ('read', (use(-12, 4, slope=4),), ())])
    assert rows(result, 'RAW') == {('recent', 'read', 1), ('old', 'read', 3)}
    _, result = run([('old', (), (use(0, 4, slope=4),)),
                     ('recent', (), (use(-8, 4, slope=4),)),
                     ('read', (use(-12, 4, slope=4),), ())])
    assert rows(result, 'RAW') == {('recent', 'read', 1)}


def test_broad_read_requeries_residual_for_multiple_distances():
    _, result = run([('W', (), (use(slope=1),)), ('R', (use(-3, 3, slope=1),), ())])
    assert rows(result, 'RAW') == {('W', 'R', d) for d in (1, 2, 3)}
    assert not result.findings


def test_each_reader_keeps_its_own_first_future_write():
    _, result = run([('R1', (use(0, slope=1),), ()), ('R2', (use(1, slope=1),), ()),
                     ('W', (), (use(-1, slope=1),))])
    assert rows(result, 'WAR') == {('R1', 'W', 1), ('R2', 'W', 2)}


@pytest.mark.parametrize('trips', [0, 1, 2])
def test_distances_stay_in_finite_domain(trips):
    _, result = run([('W', (), (use(slope=1),)), ('R', (use(-2, slope=1),), ())], trips)
    assert not result.relations
    assert not result.findings


def test_symbolic_domain_is_explicit():
    _, result = run([('U', (use(),), (use(),))], None)
    assert rows(result, 'RAW') == {('U', 'U', 1)}
    assert result.trip_count is None
    assert 'i + distance < trip_count' in result.iteration_domain


def test_unknown_thread_coordinate_does_not_invent_distance():
    _, result = run([('W', (), (use(extra=(('tx', 1),)),)), ('R', (use(extra=(('tx', 1),)),), ())])
    assert not result.relations
    assert result.coverage_status == 'limited'
    assert any('retained_coordinates_not_equated' in f.reason for f in result.findings)


def test_optional_multi_distance_family_stays_unclosed():
    _, result = run([('W', (), (use(definite=False),)), ('R', (use(),), ())])
    assert result.coverage_status == 'limited'
    assert any(f.reason == 'conditional_recurrence_family_unclosed' for f in result.findings)
    assert all(r[1] == 'conservative' for e in result.relations for r in e.reasons)


def test_distance_one_policy_preserves_assumptions_and_unclosed_state():
    _, result = run([('W', (), (use(extra=(('tx', 1),)),)),
                     ('R', (use(extra=(('tx', 1),)),), ())], unknown_distance_policy='one')
    assert result.assumptions and not result.findings
    assert all(e.distance == 1 for e in result.relations)
    assert all(r[1] == 'conservative' for e in result.relations for r in e.reasons)
    assert all(not a['establishes_coverage'] for a in result.assumptions)
    assert result.remainders and result.coverage_status == 'complete_with_assumptions'


@pytest.mark.parametrize('trips', [0, 1])
def test_distance_one_policy_does_not_create_impossible_rounds(trips):
    _, result = run([('W', (), (use(extra=(('tx', 1),)),)),
                     ('R', (use(extra=(('tx', 1),)),), ())], trips, unknown_distance_policy='one')
    assert not result.relations and not result.assumptions


def test_distance_one_policy_preserves_exact_distance_and_disjointness():
    _, result = run([('W', (), (use(slope=1),)), ('R', (use(-2, slope=1),), ())],
                    unknown_distance_policy='one')
    assert rows(result, 'RAW') == {('W', 'R', 2)} and not result.assumptions
    _, result = run([('W', (), (use(storage='A'),)), ('R', (use(storage='B'),), ())],
                    unknown_distance_policy='one')
    assert not rows(result, 'RAW') and not result.assumptions


def test_modeled_write_truncates_only_covered_region_without_source_certainty():
    from dataclasses import replace
    state = ForwardMemoryState(equal_symbols=('k',))
    state.process('initial', writes=(use(0, 8),))
    state.process('update', writes=(replace(use(0, 4, definite=False),
        modeled_occurrence=True, assumptions=('adopted_write',)),))
    state.process('read', reads=(use(0, 8),))
    edges = [e for e in state.edges.snapshot() if e.target == 'read']
    assert {e.source for e in edges} == {'initial', 'update'}
    assert all(r[1] == 'conservative' for e in edges if e.source == 'update' for r in e.reasons)
    assert {(r.endpoint, r.use.region.dimensions[0].extent) for r in state.snapshot().outgoing_writes} == {
        ('initial', 4), ('update', 4)}


def test_fragment_budget_reports_remaining_work():
    _, result = run([('W', (), (use(slope=1),)), ('R', (use(-6, 6, slope=1),), ())], piece_budget=2)
    assert any(f.reason == 'recurrence_piece_budget_exhausted' for f in result.findings)
    assert result.remainders


def test_budget_retains_all_pending_partial_regions():
    _, result = run([('W1', (), (use(0, 2, slope=4),)),
                     ('W2', (), (use(5, 2, slope=4),)),
                     ('W3', (), (use(3, 1, slope=4),)),
                     ('R', (use(-5, 4, slope=4),), ())], piece_budget=1)
    remaining = {(r.region.dimensions[0].start.constant, r.region.dimensions[0].extent)
                 for r in result.remainders if r.kind == 'RAW' and r.endpoint == 'R'}
    assert remaining == {(-5, 1), (-2, 1)}


def _points(access, iteration):
    d = access.region.dimensions[0]
    form = d.start.value if isinstance(d.start, Modulo) else d.start
    start = form.constant + dict(form.terms).get('k', 0) * iteration
    if isinstance(d.start, Modulo):
        start %= d.start.modulus
    return {(access.region.storage, p) for p in range(start, start + d.extent)}


def _reachable(graph, source, target):
    todo, visited = [source], set()
    while todo:
        node = todo.pop()
        if node == target:
            return True
        if node not in visited:
            visited.add(node)
            todo.extend(graph.get(node, ()))
    return False


def test_random_finite_execution_hazards_have_completion_paths():
    rng = random.Random(314159)
    for trial in range(100):
        slope, modulus = rng.choice(((0, None), (1, None), (2, None), (1, 3)))
        ops = []
        for n in range(6):
            u = use(rng.randrange(-3, 4), 1 if modulus else rng.randrange(1, 4), slope=slope, modulus=modulus)
            mode = rng.choice(('R', 'W', 'RW'))
            ops.append((str(n), (u,) if 'R' in mode else (), (u,) if 'W' in mode else ()))
        state, result = run(ops, 7)
        assert not result.findings, (trial, result.findings)
        graph = {}
        def edge(a, b):
            graph.setdefault(a, set()).add(b)
        for i in range(7):
            for name, _, _ in ops:
                edge((name, i, 'start'), (name, i, 'done'))
            for e in (*state.edges.snapshot(), *result.relations):
                if i + e.distance < 7:
                    edge((e.source, i, e.source_event), (e.target, i+e.distance, e.target_event))
        writers, readers, expected = {}, {}, []
        for i in range(7):
            for name, reads, writes in ops:
                op = (name, i)
                for point in {p for access in reads for p in _points(access, i)}:
                    if point in writers and writers[point] != op:
                        expected.append((writers[point], op))
                    readers.setdefault(point, set()).add(op)
                for point in {p for access in writes for p in _points(access, i)}:
                    if point in writers and writers[point] != op:
                        expected.append((writers[point], op))
                    expected.extend((reader, op) for reader in readers.get(point, ()) if reader != op)
                    readers[point], writers[point] = set(), op
        for source, target in expected:
            assert _reachable(graph, (*source, 'done'), (*target, 'start')), (trial, source, target, ops)
        reference = {}
        for i in range(7):
            for name, _, _ in ops:
                reference.setdefault((name, i, 'start'), set()).add((name, i, 'done'))
        for source, target in expected:
            reference.setdefault((*source, 'done'), set()).add((*target, 'start'))
        for source, targets in graph.items():
            for target in targets:
                assert _reachable(reference, source, target), (trial, 'unjustified edge', source, target)


def test_issue_edge_alone_does_not_satisfy_completion_reference():
    graph = {('A', 0, 'start'): {('B', 0, 'start'), ('A', 0, 'done')}}
    assert not _reachable(graph, ('A', 0, 'done'), ('B', 0, 'start'))
