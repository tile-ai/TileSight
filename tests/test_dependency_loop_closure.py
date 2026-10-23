"""Finite test-only traces check loop carry selection and retained alternatives."""
from dataclasses import replace
from itertools import product
import random

from test_dependency_transfer import event, ordered, all_ordered
from tilesight_for_tilelang.semantics.dependency_pass.geometry import Conditions
from tilesight_for_tilelang.semantics.dependency_pass.regional import OrderingBasis
from tilesight_for_tilelang.semantics.dependency_pass.transfer import event_summary, sequence, choice, compose
from tilesight_for_tilelang.semantics.dependency_pass.relative import Affine, Modulo, IntervalMap, SymbolicRegion
from tilesight_for_tilelang.semantics.dependency_pass.loop_closure import invariant_boundary, close_loop


def carry_order(source, target, query):
    assert query.purpose in ('carry', 'overwrite') and query.distances.first > 0
    return OrderingBasis('common_participants', 'test serial iteration order')


def symbolic_boundary(summary, regions):
    boundary = invariant_boundary(summary)
    fields = {}
    for name in ('entry_reads', 'first_writes', 'writers', 'readers'):
        fields[name] = tuple(replace(p, region=regions[p.frontier.event.endpoint]) for p in getattr(boundary, name))
    return replace(boundary, **fields)


def mapped(offset=0, modulus=None):
    start = Affine((('k', 1),), offset)
    return SymbolicRegion('storage', 'view', (IntervalMap(start if modulus is None else Modulo(start, modulus), 1),),
                          frame_basis='test injective slot coordinate')


def test_invariant_body_selects_last_writer_first_write_and_tail_reader():
    summary = sequence(map(event_summary, [event('early', 'read'), event('first', 'write'),
                                           event('last', 'write'), event('late', 'read')]), ordered)
    closure = close_loop(invariant_boundary(summary), 'k', trip_count=8, ordering=carry_order)
    assert {(c.source.frontier.event.endpoint, c.target.frontier.event.endpoint, c.kind, c.family.first)
            for c in closure.carries} == {('last', 'early', 'RAW', 1), ('last', 'first', 'WAW', 1), ('late', 'first', 'WAR', 1)}
    assert all(c.selection == 'nearest' and c.family.last == 1 for c in closure.carries)
    assert [(r.first, r.stop) for r in closure.incoming_reads] == [(0, 1)]
    assert closure.boundary.local_conflicts == summary.conflicts


def test_invariant_lift_uses_residual_piece_not_original_full_write():
    summary = sequence(map(event_summary, [event('initial', 'write'), event('update', 'write', 0, 4)]), ordered)
    boundary = invariant_boundary(summary)
    old = next(p for p in boundary.writers if p.frontier.event.endpoint == 'initial')
    assert old.region.dimensions == (IntervalMap(Affine(constant=4), 4),)
    assert old.frontier.event.box.bounds == ((0, 8),)


def test_rmw_static_endpoint_can_depend_on_itself_in_a_later_round():
    summary = sequence(map(event_summary, [event('atomic', 'read'), event('atomic', 'write')]), ordered)
    closure = close_loop(invariant_boundary(summary), 'k', trip_count=4, ordering=carry_order)
    assert {c.kind for c in closure.carries} == {'RAW', 'WAW'}
    assert all(c.source.frontier.event.endpoint == c.target.frontier.event.endpoint == 'atomic' for c in closure.carries)
    assert all(c.selection == 'nearest' and c.family.first == 1 for c in closure.carries)


def test_offset_distance_and_initial_read_domain():
    summary = sequence(map(event_summary, [event('write', 'write', 0, 1), event('read', 'read', -2, -1)]), ordered)
    boundary = symbolic_boundary(summary, {'write': mapped(), 'read': mapped(-2)})
    closure = close_loop(boundary, 'k', trip_count=8, ordering=carry_order)
    assert [(c.kind, c.family.first, c.selection) for c in closure.carries] == [('RAW', 2, 'nearest')]
    assert [(r.first, r.stop) for r in closure.incoming_reads] == [(0, 2)]
    assert closure.boundary is boundary  # No last-body shortcut for outgoing footprint.


def test_conditional_writer_keeps_variable_distance_and_independent_arm_conditions():
    summary = compose(event_summary(event('read', 'read')),
                      choice('branch', event_summary(event('write', 'write'))), ordered)
    closure = close_loop(invariant_boundary(summary), 'k', trip_count=9, ordering=carry_order)
    raw = next(c for c in closure.carries if c.kind == 'RAW')
    assert raw.selection == 'candidate' and raw.family.contains(7)
    assert 'conditional_write_recurrence' in raw.reasons
    war = next(c for c in closure.carries if c.kind == 'WAR')
    assert war.source.frontier.conditions == Conditions((('branch', False),))
    assert war.target.frontier.conditions == Conditions((('branch', True),))
    assert war.family.contains(1)  # else(i) and then(i+1) are compatible.
    assert closure.incoming_reads[0].stop == 9


def test_partial_coverage_and_unknown_geometry_do_not_pick_one_producer():
    summary = sequence(map(event_summary, [event('read', 'read'), event('write', 'write', 0, 4)]), ordered)
    closure = close_loop(invariant_boundary(summary), 'k', trip_count=8, ordering=carry_order)
    raw = next(c for c in closure.carries if c.kind == 'RAW')
    assert raw.selection == 'candidate' and 'partial_cover_recurrence' in raw.reasons
    unknown = replace(event('write', 'write'), box=None)
    summary = sequence(map(event_summary, [event('read', 'read'), unknown]), ordered)
    closure = close_loop(invariant_boundary(summary), 'k', trip_count=8, ordering=carry_order)
    assert all(c.selection == 'candidate' for c in closure.carries)


def test_nearer_writer_does_not_erase_farther_unordered_shared_writer():
    operations = [event('near', 'write', 1, 2, (0, 4), private=False),
                  event('far', 'write', 2, 3, (4, 8), private=False),
                  event('read', 'read', 0, 1, (0, 4), private=False)]
    summary = sequence(map(event_summary, operations), ordered)
    boundary = symbolic_boundary(summary, {'near': mapped(1), 'far': mapped(2), 'read': mapped()})
    result = close_loop(boundary, 'k', trip_count=8, ordering=carry_order)
    raw = [c for c in result.carries if c.kind == 'RAW']
    assert len(raw) == 2 and all(c.selection == 'candidate' for c in raw)
    assert {c.family.first for c in raw} == {1, 2}
    # Equal multi-thread domains alone still do not order shared cross-thread aliases.
    operations[1] = replace(operations[1], participants=operations[0].participants)
    summary = sequence(map(event_summary, operations), ordered)
    boundary = symbolic_boundary(summary, {'near': mapped(1), 'far': mapped(2), 'read': mapped()})
    result = close_loop(boundary, 'k', trip_count=8, ordering=carry_order)
    raw = [c for c in result.carries if c.kind == 'RAW']
    assert len(raw) == 2 and all(c.selection == 'candidate' for c in raw)
    assert all('carry_alias_order_unresolved' in c.reasons for c in raw)
    # A complete all-participant chain permits removing the far write.
    result = close_loop(boundary, 'k', trip_count=8, ordering=all_ordered)
    raw = [c for c in result.carries if c.kind == 'RAW']
    assert len(raw) == 1 and raw[0].source.frontier.event.endpoint == 'near' and raw[0].selection == 'nearest'


def test_shared_recurrence_requires_alias_order_on_carry_and_overwrite():
    for threads in ((0, 1), (0, 4)):
        summary = sequence(map(event_summary, [event('read', 'read', threads=threads, private=False),
                                               event('write', 'write', threads=threads, private=False)]), ordered)
        boundary = invariant_boundary(summary)
        result = close_loop(boundary, 'k', trip_count=8, ordering=carry_order)
        assert all(c.selection == ('nearest' if threads == (0, 1) else 'candidate') for c in result.carries)
        if threads == (0, 4):
            assert all('carry_alias_order_unresolved' in c.reasons for c in result.carries)
            def incomplete_handoff(source, target, query):
                return (all_ordered if query.purpose == 'carry' else carry_order)(source, target, query)
            result = close_loop(boundary, 'k', trip_count=8, ordering=incomplete_handoff)
            assert all(c.selection == 'candidate' and 'overwrite_alias_order_unresolved' in c.reasons
                       for c in result.carries)
        result = close_loop(boundary, 'k', trip_count=8, ordering=all_ordered)
        assert all(c.selection == 'nearest' for c in result.carries)


def test_repeated_static_write_also_needs_overwrite_order():
    summary = sequence(map(event_summary, [event('read', 'read'), event('write', 'write')]), ordered)
    def missing_overwrite(source, target, query):
        return carry_order(source, target, query) if query.purpose == 'carry' else None
    closure = close_loop(invariant_boundary(summary), 'k', trip_count=8, ordering=missing_overwrite)
    assert all(c.selection == 'candidate' and 'overwrite_order_unresolved' in c.reasons for c in closure.carries)


def test_short_loops_and_no_write_requirements():
    boundary = invariant_boundary(event_summary(event('input', 'read')))
    for trips in (None, 0, 1, 9):
        result = close_loop(boundary, 'k', trip_count=trips, ordering=carry_order)
        assert not result.carries
        assert [(r.first, r.stop) for r in result.incoming_reads] == ([] if trips == 0 else [(0, trips)])


def test_random_unconditional_loops_match_finite_trace_versions():
    rng = random.Random(401)
    for _ in range(150):
        names_modes = [(str(i), rng.choice(('read', 'write'))) for i in range(rng.randrange(1, 8))]
        events = [event(name, mode, 0, 1) for name, mode in names_modes]
        summary = sequence(map(event_summary, events), ordered)
        modulus, trips = rng.choice((None, 1, 2, 3, 5)), rng.randrange(0, 13)
        boundary = (invariant_boundary(summary) if modulus is None else
                    symbolic_boundary(summary, {name: mapped(modulus=modulus) for name, _ in names_modes}))
        result = close_loop(boundary, 'k', trip_count=trips, ordering=carry_order)
        assert all(c.selection == 'nearest' for c in result.carries)
        writers, readers, expected = {}, {}, set()
        for iteration in range(trips):
            address = 0 if modulus is None else iteration % modulus
            for name, mode in names_modes:
                current = (name, iteration)
                writer = writers.get(address)
                if mode == 'read':
                    if writer is not None and writer[1] < iteration:
                        expected.add((writer[0], name, 'RAW', writer[1], iteration))
                    readers.setdefault(address, set()).add(current)
                else:
                    if writer is not None and writer[1] < iteration:
                        expected.add((writer[0], name, 'WAW', writer[1], iteration))
                    expected.update((r, name, 'WAR', prior, iteration)
                                    for r, prior in readers.get(address, ()) if prior < iteration)
                    writers[address] = current
                    readers.pop(address, None)
        actual = {(c.source.frontier.event.endpoint, c.target.frontier.event.endpoint, c.kind, i, j)
                  for c in result.carries for i, j in product(range(trips), repeat=2)
                  if i < j and c.family.contains(j-i)}
        assert actual == expected
