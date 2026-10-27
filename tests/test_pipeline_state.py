"""Forward memory updates and event deduplication, without native IR or timing."""
from dataclasses import replace
from itertools import product

import pytest

from tilesight_for_tilelang.semantics.dependency_pass.relative import (
    Affine, Modulo, IntervalMap, SymbolicRegion)
from tilesight_for_tilelang.semantics.scheduling_plan.access_regions.geometry import (
    intersect_regions, subtract_region)
from tilesight_for_tilelang.semantics.scheduling_plan.pipeline_state import (
    EventEdges, ForwardMemoryState, MemoryUse)


def region(start=0, extent=8, *, storage='S', view='S', terms=()):
    return SymbolicRegion(storage, view, (IntervalMap(Affine(terms, start), extent),),
                          frame_basis='explicit_test_frame')


def use(start=0, extent=8, *, storage='S', definite=True, terms=(), ref='access'):
    return MemoryUse(region(start, extent, storage=storage, terms=terms), ref, definite)


def pairs(state, kind):
    return {(e.source, e.target) for e in state.edges.snapshot() if any(r[0] == kind for r in e.reasons)}


def bounds(record):
    d = record.use.region.dimensions[0]
    return d.start.constant, d.start.constant + d.extent


def test_partial_write_preserves_uncovered_writer_and_entry_requirements():
    state = ForwardMemoryState()
    state.process('A', writes=(use(),))
    state.process('B', writes=(use(0, 4),))
    state.process('C', reads=(use(),))
    assert pairs(state, 'RAW') == {('A', 'C'), ('B', 'C')}
    assert pairs(state, 'WAW') == {('A', 'B')}
    frontier = state.snapshot()
    assert {(r.endpoint, bounds(r)) for r in frontier.outgoing_writes} == {('A', (4, 8)), ('B', (0, 4))}
    assert not frontier.incoming_reads
    assert {(r.endpoint, bounds(r)) for r in frontier.first_writes} == {('A', (0, 8))}
    assert frontier.cross_round_status == 'not_run'


def test_read_uncovered_by_local_write_is_loop_entry_demand():
    state = ForwardMemoryState()
    state.process('W', writes=(use(2, 4),))
    state.process('R', reads=(use(),))
    assert {bounds(r) for r in state.snapshot().incoming_reads} == {(0, 2), (6, 8)}


def test_partial_overwrite_preserves_only_outstanding_read_remainder():
    state = ForwardMemoryState()
    state.process('R', reads=(use(),))
    state.process('W1', writes=(use(0, 4),))
    state.process('W2', writes=(use(0, 4),))
    state.process('W3', writes=(use(4, 4),))
    assert pairs(state, 'WAR') == {('R', 'W1'), ('R', 'W3')}
    assert pairs(state, 'WAW') == {('W1', 'W2')}
    assert not state.snapshot().outstanding_reads


def test_may_write_does_not_kill_old_writer_or_entry_demand():
    state = ForwardMemoryState()
    state.process('A', writes=(use(),))
    state.process('B', writes=(use(definite=False),))
    state.process('C', reads=(use(),))
    assert pairs(state, 'RAW') == {('A', 'C'), ('B', 'C')}
    assert {r.endpoint for r in state.snapshot().outgoing_writes} == {'A', 'B'}
    only_maybe = ForwardMemoryState()
    only_maybe.process('B', writes=(use(definite=False),))
    only_maybe.process('C', reads=(use(),))
    assert len(only_maybe.snapshot().incoming_reads) == 1
    assert all(reason[1] == 'conservative' for e in only_maybe.edges.snapshot() for reason in e.reasons)


def test_definite_write_can_replace_previous_may_write():
    state = ForwardMemoryState()
    state.process('maybe', writes=(use(definite=False),))
    state.process('certain', writes=(use(),))
    state.process('read', reads=(use(),))
    assert pairs(state, 'RAW') == {('certain', 'read')}


def test_self_update_reads_before_writing_without_zero_distance_self_edge():
    state = ForwardMemoryState()
    state.process('update', reads=(use(0, 1),), writes=(use(0, 1),))
    frontier = state.snapshot()
    assert not state.edges.snapshot()
    assert len(frontier.incoming_reads) == len(frontier.first_writes) == len(frontier.outgoing_writes) == 1
    assert not frontier.outstanding_reads


def test_fixed_address_reuse_retains_frontiers_for_later_cross_round_closure():
    state = ForwardMemoryState()
    state.process('write', writes=(use(0, 1),))
    state.process('read', reads=(use(0, 1),))
    frontier = state.snapshot()
    assert frontier.first_writes[0].endpoint == 'write'
    assert frontier.outstanding_reads[0].endpoint == 'read'
    assert frontier.outgoing_writes[0].endpoint == 'write'
    assert frontier.cross_round_status == 'not_run'


def test_symbolic_shift_keeps_pipeline_coordinate_and_partial_state():
    state = ForwardMemoryState(equal_symbols=('k',))
    state.process('W', writes=(use(0, 8, terms=(('k', 8),)),))
    state.process('U', writes=(use(0, 4, terms=(('k', 8),)),))
    state.process('R', reads=(use(0, 8, terms=(('k', 8),)),))
    assert pairs(state, 'RAW') == {('W', 'R'), ('U', 'R')}
    assert all(r.use.region.dimensions[0].start.terms == (('k', 8),)
               for r in state.snapshot().outgoing_writes)


def test_shifted_read_remains_entry_demand_without_concretizing_k():
    state = ForwardMemoryState(equal_symbols=('k',))
    state.process('W', writes=(use(0, 1, terms=(('k', 1),)),))
    state.process('R', reads=(use(-1, 1, terms=(('k', 1),)),))
    assert not state.edges.snapshot()
    assert state.snapshot().incoming_reads[0].use.region.dimensions[0].start == Affine((('k', 1),), -1)


def test_shared_thread_symbol_is_not_canceled_without_equal_coordinate_fact():
    left, right = region(0, 1, terms=(('tx', 1),)), region(1, 1, terms=(('tx', 1),))
    assert intersect_regions(left, right).status == 'unknown'
    assert intersect_regions(left, right, equal_symbols=('tx',)).status == 'empty'
    state = ForwardMemoryState(equal_symbols=('k',))
    state.process('left', writes=(MemoryUse(left, 'S[tx]'),))
    state.process('right', writes=(MemoryUse(right, 'S[tx+1]'),))
    assert pairs(state, 'WAW') == {('left', 'right')}
    assert len(state.snapshot().outgoing_writes) == 2
    assert state.snapshot().findings


def test_private_owner_is_part_of_explicit_storage_identity():
    state = ForwardMemoryState()
    state.process('t0', writes=(use(storage='private:F:thread0'),))
    state.process('t1', reads=(use(storage='private:F:thread1'),))
    assert not state.edges.snapshot()


@pytest.mark.parametrize('first,second', [('S', None), (None, 'S'), (None, None)])
def test_unknown_storage_is_consulted_in_both_directions_and_never_killed(first, second):
    state = ForwardMemoryState()
    state.process('A', writes=(use(storage=first),))
    state.process('B', writes=(use(storage=second),))
    state.process('C', reads=(use(storage='S'),))
    assert pairs(state, 'WAW') == {('A', 'B')}
    assert pairs(state, 'RAW') == {('A', 'C'), ('B', 'C')}
    assert len(state.snapshot().outgoing_writes) == 2
    assert state.snapshot().incoming_reads or first == 'S' or second == 'S'


def test_unknown_frame_and_extent_keep_old_state():
    old = region()
    uncertain = replace(old, dimensions=(IntervalMap(None, None),))
    state = ForwardMemoryState()
    state.process('A', writes=(MemoryUse(old, 'old'),))
    state.process('B', writes=(MemoryUse(uncertain, 'unknown'),))
    state.process('C', reads=(MemoryUse(old, 'read'),))
    assert pairs(state, 'RAW') == {('A', 'C'), ('B', 'C')}
    assert len(state.snapshot().outgoing_writes) == 2
    assert subtract_region(old, replace(old, view='other_view')) == (old,)


def test_modulo_slots_match_only_equated_round_coordinates():
    def slot(offset):
        return replace(region(), dimensions=(IntervalMap(Modulo(Affine((('k', 1),), offset), 3), 1),))
    assert intersect_regions(slot(0), slot(3), equal_symbols=('k',)).status == 'exact'
    assert intersect_regions(slot(0), slot(1), equal_symbols=('k',)).status == 'empty'
    assert intersect_regions(slot(0), slot(1)).status == 'unknown'
    assert not subtract_region(slot(0), slot(3), equal_symbols=('k',))
    assert subtract_region(slot(0), slot(1), equal_symbols=('k',)) == (slot(0),)


def test_data_and_issue_edges_are_independent_and_event_key_preserves_distance():
    edges = EventEdges(); state = ForwardMemoryState(edges)
    state.process('A', writes=(use(storage='S'),))
    state.process('B', writes=(use(storage='T'),))
    state.process('C', reads=(use(storage='S'),))
    edges.add('B', 'C', source_event='start', kind='issue_order')
    edges.add('A', 'C', kind='RAW', evidence='second independent explanation')
    edges.add('A', 'C', source_event='start', kind='issue_order')
    edges.add('C', 'C', kind='RAW', distance=1)
    edges.add('C', 'C', kind='RAW', distance=0)
    rows = edges.snapshot()
    assert len(rows) == 4
    assert {e.source_event for e in rows if e.source == 'A'} == {'start', 'done'}
    assert len(next(e for e in rows if e.source == 'A' and e.source_event == 'done').reasons) == 2
    assert any(e.source == e.target == 'C' and e.distance == 1 for e in rows)
    assert not any(e.source == e.target and e.distance == 0 for e in rows)


def test_repeated_overwrites_do_not_accumulate_all_historical_writers():
    state = ForwardMemoryState()
    for n in range(1000):
        state.process(str(n), writes=(use(),))
    assert len(state.snapshot().outgoing_writes) == 1
    assert len(state.snapshot().first_writes) == 1
    assert len(state.edges.snapshot()) == 999


def test_snapshot_is_immutable_and_duplicate_instance_is_implementation_error():
    state = ForwardMemoryState()
    state.process('W', writes=(use(),))
    snapshot = state.snapshot()
    state.process('R', reads=(use(),))
    assert not snapshot.outstanding_reads
    with pytest.raises(ValueError, match='twice'):
        state.process('R')


def test_empty_access_has_no_effect_even_with_unknown_storage():
    state = ForwardMemoryState()
    state.process('empty', reads=(use(0, 0, storage=None),), writes=(use(0, 0, storage=None),))
    snapshot = state.snapshot()
    assert not (snapshot.incoming_reads or snapshot.first_writes or snapshot.outgoing_writes or snapshot.outstanding_reads)


def test_two_dimensional_difference_matches_explicit_points_without_duplicate_pieces():
    def rectangle(x0, x1, y0, y1):
        return replace(region(), dimensions=(IntervalMap(Affine(constant=x0), x1-x0),
                                              IntervalMap(Affine(constant=y0), y1-y0)))
    def points(r):
        return set(product(*(range(d.start.constant, d.start.constant + d.extent) for d in r.dimensions)))
    left = rectangle(0, 4, 0, 4)
    for x0, x1, y0, y1 in product(range(5), repeat=4):
        if x1 < x0 or y1 < y0:
            continue
        right = rectangle(x0, x1, y0, y1)
        pieces = subtract_region(left, right)
        union = set()
        for piece in pieces:
            assert not union & points(piece)
            union |= points(piece)
        assert union == points(left) - points(right)


def test_unordered_siblings_join_without_a_cross_branch_write_edge():
    state = ForwardMemoryState()
    state.process('entry', writes=(use(),))
    a, b = state.fork(), state.fork()
    a.process('A', writes=(use(),))
    b.process('B', writes=(use(),))
    state.join([a, b])
    state.process('after', reads=(use(),))
    assert pairs(state, 'WAW') == {('entry', 'A'), ('entry', 'B')}
    assert pairs(state, 'RAW') == {('A', 'after'), ('B', 'after')}
    assert all(not r.use.definite for r in state.snapshot().outgoing_writes)


def test_issue_frontier_updates_only_overlapping_participants():
    from tilesight_for_tilelang.semantics.dependency_pass.geometry import Box
    from tilesight_for_tilelang.semantics.scheduling_plan.pipeline_participants import IssueFrontier, ParticipantDomain
    edges = EventEdges(); state = IssueFrontier(edges)
    def domain(a, b):
        return ParticipantDomain(('tx',), Box(((a, b),)), True, False)
    state.statement(('A',), ('A',), domain(0, 4))
    state.statement(('B',), ('B',), domain(2, 6))
    state.statement(('C',), ('C',), domain(0, 2))
    assert {(e.source, e.target, e.source_event) for e in edges.snapshot()} == {('A', 'B', 'start'), ('A', 'C', 'start')}


def test_unknown_issue_domain_does_not_erase_known_frontier():
    from tilesight_for_tilelang.semantics.dependency_pass.geometry import Box
    from tilesight_for_tilelang.semantics.scheduling_plan.pipeline_participants import IssueFrontier, ParticipantDomain
    edges = EventEdges(); state = IssueFrontier(edges)
    known = ParticipantDomain(('tx',), Box(((0, 64),)), True, True)
    state.statement(('A',), ('A',), known)
    state.statement(('unknown',), ('unknown',), ParticipantDomain(('tx',), None, False, False))
    state.statement(('B',), ('B',), known)
    assert {(e.source, e.target) for e in edges.snapshot()} == {('A', 'B'), ('A', 'unknown'), ('unknown', 'B')}
    assert not state.findings
    assert any('unknown' in endpoints for endpoints, _ in state.first)
    assert any('unknown' in endpoints for endpoints, _ in state.records)
