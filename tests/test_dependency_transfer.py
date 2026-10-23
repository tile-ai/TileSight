"""Small finite oracles for the new core; production never enumerates points."""
from dataclasses import replace
from itertools import product
import random

from tilesight_for_tilelang.semantics.dependency_pass.geometry import Box, Conditions, intersection, subtract
from tilesight_for_tilelang.semantics.dependency_pass.regional import AccessEvent, Participants, OrderingBasis
from tilesight_for_tilelang.semantics.dependency_pass.transfer import (
    RegionalSummary, event_summary, compose, sequence, choice)


def event(name, mode, lo=0, hi=8, threads=(0, 4), *, private=True, view='view', condition=Conditions()):
    return AccessEvent(name, name + '/access', 'storage', view, mode, Box(((lo, hi),)),
                       Participants('threadIdx', Box((threads,))), condition, private)


def ordered(source, target, overlap):
    return OrderingBasis('common_participants', 'test same-thread sequence')


def all_ordered(source, target, overlap):
    return OrderingBasis('all_participants', 'test explicit completed handoff')


def points(box):
    return set(product(*(range(lo, hi) for lo, hi in box.bounds)))


def active(conditions, world):
    return all(world[name] == arm for name, arm in conditions.arms)


def expand(frontiers, world):
    output = {}
    for f in frontiers:
        if active(f.conditions, world):
            for address, participant in product(points(f.box), points(f.participants.box)):
                output.setdefault((address, participant), set()).add(f.event.endpoint)
    return output


def expand_conflicts(conflicts, world):
    output = set()
    for candidate in conflicts:
        if not active(candidate.overlap.conditions, world):
            continue
        participants = points(candidate.source.participants.box) & points(candidate.target.participants.box)
        for address, participant in product(points(candidate.overlap.box), participants):
            output.add((candidate.source.event.endpoint, candidate.target.event.endpoint,
                        candidate.kind, address, participant))
    return output


def test_rectangular_difference_is_disjoint_and_exact():
    rng = random.Random(1)
    for _ in range(100):
        a, b = (Box(tuple((n, n + rng.randrange(1, 5)) for n in (rng.randrange(4), rng.randrange(4))))
                for _ in range(2))
        pieces = subtract(a, b)
        represented = [points(p) for p in pieces]
        assert set().union(*represented) == points(a) - points(b)
        assert sum(map(len, represented)) == len(set().union(*represented))
        common = intersection(a, b)
        assert (set() if common is None else points(common)) == points(a) & points(b)


def test_partial_write_keeps_unmodified_producers_and_war():
    operations = [event('initial', 'write'), event('read', 'read'), event('update', 'write', 0, 4), event('use', 'read')]
    summary = sequence(map(event_summary, operations), ordered)
    assert {(f.event.endpoint, f.box.bounds) for f in summary.writers} == {
        ('initial', ((4, 8),)), ('update', ((0, 4),))}
    edges = {(c.source.event.endpoint, c.target.event.endpoint, c.kind, c.overlap.box.bounds) for c in summary.conflicts}
    assert ('initial', 'update', 'WAW', ((0, 4),)) in edges
    assert ('read', 'update', 'WAR', ((0, 4),)) in edges
    assert ('initial', 'use', 'RAW', ((4, 8),)) in edges
    assert ('update', 'use', 'RAW', ((0, 4),)) in edges
    assert not summary.entry_reads


def test_participant_and_condition_residuals_survive_overwrite():
    before = event_summary(event('before', 'write'))
    branch = choice('if', event_summary(event('update', 'write', threads=(2, 4))))
    result = compose(before, branch, ordered)
    yes, no = expand(result.writers, {'if': True}), expand(result.writers, {'if': False})
    assert all(value == ({'before'} if thread[0] < 2 else {'update'}) for (_, thread), value in yes.items())
    assert all(value == {'before'} for value in no.values())
    # Global synchronization does not merge distinct private instances either.
    global_result = compose(before, event_summary(event('update', 'write', threads=(2, 4))), all_ordered)
    assert expand(global_result.writers, {}) == yes


def test_mutually_exclusive_arms_do_not_feed_each_other():
    arms = choice('if', event_summary(event('then', 'write')), event_summary(event('else', 'write')))
    result = compose(arms, event_summary(event('read', 'read')), ordered)
    assert not any(c.source.event.endpoint in ('then', 'else') and c.target.event.endpoint in ('then', 'else')
                   for c in result.conflicts)
    assert [(c.source.event.endpoint, c.overlap.conditions.arms) for c in result.conflicts] == [
        ('then', (('if', True),)), ('else', (('if', False),))]
    assert not result.entry_reads


def test_rmw_keeps_input_demand_without_self_edge():
    rmw = compose(event_summary(event('atomic', 'read')), event_summary(event('atomic', 'write')), ordered)
    assert rmw.entry_reads and rmw.writers and not rmw.readers and not rmw.conflicts
    result = compose(event_summary(event('producer', 'write')), rmw, ordered)
    assert {c.kind for c in result.conflicts} == {'RAW', 'WAW'}
    assert not result.entry_reads


def test_unknown_geometry_alias_and_order_do_not_kill_old_versions():
    first = event_summary(event('before', 'write'))
    for changed in (replace(event('update', 'write'), box=None), event('update', 'write', view='alias')):
        result = compose(first, event_summary(changed), ordered)
        assert len(result.writers) == 2 and result.conflicts[0].overlap.certainty == 'possible'
    unordered = compose(first, event_summary(event('update', 'write')))
    assert len(unordered.writers) == 2 and unordered.conflicts[0].ordering is None
    # Shared address conflict between disjoint participants is retained, not ordered.
    first = event_summary(event('left', 'write', threads=(0, 2), private=False))
    second = event_summary(event('right', 'write', threads=(2, 4), private=False))
    result = compose(first, second, ordered)
    assert len(result.writers) == 2 and len(result.conflicts) == 1
    assert result.conflicts[0].ordering is None
    # An explicit all-participant completed handoff can establish a replacement.
    result = compose(first, second, all_ordered)
    assert [f.event.endpoint for f in result.writers] == ['right']


def test_thread_overlap_example_uses_address_to_participant_mapping():
    # Finite oracle input for A[t]; no claim that address box x thread range is this map.
    first = sequence((event_summary(event('W1', 'write', t, t+1, (t, t+1), private=False)) for t in range(4)), ordered)
    second = sequence((event_summary(event('W2', 'write', t, t+1, (t, t+1), private=False)) for t in range(2, 6)), ordered)
    result = compose(first, second, ordered)
    assert {(f.box.bounds, f.event.endpoint) for f in result.writers} == {
        (((t, t+1),), 'W1' if t < 2 else 'W2') for t in range(6)}
    assert {(c.kind, c.overlap.box.bounds) for c in result.conflicts} == {('WAW', ((2, 3),)), ('WAW', ((3, 4),))}
    assert all(c.ordering.applicability == 'common_participants' for c in result.conflicts)


def test_shared_same_thread_range_does_not_remove_cross_thread_versions():
    operations = [event('W1', 'write', 0, 1, private=False),
                  event('R', 'read', 0, 1, private=False),
                  event('W2', 'write', 0, 1, private=False)]
    result = sequence(map(event_summary, operations), ordered)
    assert {f.event.endpoint for f in result.writers} == {'W1', 'W2'}
    assert {f.event.endpoint for f in result.first_writes} == {'W1', 'W2'}
    assert result.readers and result.entry_reads  # No cross-thread elimination.
    assert all(c.ordering.applicability == 'common_participants' for c in result.conflicts)
    # W1(t0) can supply a following use(t1), although t1 has passed W2 already.
    trace = [('W1', 1), ('R', 1), ('W2', 1), ('W1', 0), ('use', 1), ('R', 0), ('W2', 0)]
    assert all([name for name, thread in trace if thread == t and name != 'use'] == ['W1', 'R', 'W2']
               for t in (0, 1))
    assert next(name for name, _ in reversed(trace[:4]) if name.startswith('W')) == 'W1'
    for singleton in (False, True):
        known = [replace(e, participants=Participants('threadIdx', Box(((0, 1),)))) for e in operations] if singleton else operations
        result = sequence(map(event_summary, known), ordered if singleton else all_ordered)
        assert [f.event.endpoint for f in result.writers] == ['W2']
        assert [f.event.endpoint for f in result.first_writes] == ['W1']
        assert not result.readers and not result.entry_reads


def test_unknown_or_different_participant_frames_do_not_prove_shared_singleton():
    first = event('before', 'write', threads=(0, 1), private=False)
    for participants in (Participants('threadIdx', None), Participants('other', Box(((0, 1),))),
                         Participants('', Box(((0, 1),)))):
        second = replace(event('after', 'write', threads=(0, 1), private=False), participants=participants)
        result = compose(event_summary(first), event_summary(second), ordered)
        assert len(result.writers) == 2


def test_random_private_state_matches_finite_trace_oracle():
    rng = random.Random(23)
    for _ in range(60):
        events = []
        for index in range(8):
            start, thread = rng.randrange(6), rng.randrange(3)
            guard = Conditions() if rng.randrange(3) == 0 else Conditions((('if', bool(rng.randrange(2))),))
            events.append(event(str(index), rng.choice(('read', 'write')), start, start+rng.randrange(1, 4),
                                (thread, thread+2), condition=guard))
        summary = sequence(map(event_summary, events), ordered)
        # Recursive tree grouping must not change its boundary-state meaning.
        grouped = compose(sequence(map(event_summary, events[:3]), ordered),
                          sequence(map(event_summary, events[3:]), ordered), ordered)
        for arm in (False, True):
            world = {'if': arm}
            writers, readers, demands, firsts = {}, {}, {}, {}
            dependencies = set()
            for e in events:
                if not active(e.conditions, world):
                    continue
                for key in product(points(e.box), points(e.participants.box)):
                    if e.mode == 'read':
                        dependencies.update((writer, e.endpoint, 'RAW', *key) for writer in writers.get(key, ()))
                        readers.setdefault(key, set()).add(e.endpoint)
                        if key not in writers:
                            demands.setdefault(key, set()).add(e.endpoint)
                    else:
                        dependencies.update((writer, e.endpoint, 'WAW', *key) for writer in writers.get(key, ()))
                        dependencies.update((reader, e.endpoint, 'WAR', *key) for reader in readers.get(key, ()))
                        firsts.setdefault(key, {e.endpoint})
                        writers[key] = {e.endpoint}
                        readers.pop(key, None)
            assert expand(summary.writers, world) == writers
            assert expand(summary.readers, world) == readers
            assert expand(summary.entry_reads, world) == demands
            assert expand(summary.first_writes, world) == firsts
            assert expand_conflicts(summary.conflicts, world) == dependencies
            assert expand_conflicts(grouped.conflicts, world) == dependencies
            for name in ('writers', 'readers', 'entry_reads', 'first_writes'):
                assert expand(getattr(grouped, name), world) == expand(getattr(summary, name), world)


def test_choice_cube_difference_and_empty_identity():
    original = Conditions()
    covered = Conditions((('x', True), ('y', False)))
    for x, y in product((False, True), repeat=2):
        world = {'x': x, 'y': y}
        assert sum(active(c, world) for c in original.subtract(covered)) == (not active(covered, world))
    empty = event_summary(event('empty', 'read', 0, 0))
    assert empty == RegionalSummary()
