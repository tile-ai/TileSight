"""Entry-independent summaries: composition, provenance and caller application."""

from dataclasses import replace
from itertools import product
import random

import pytest

pytest.importorskip('tilelang')

from tilesight_for_tilelang.semantics.contracts import SequenceState, SequenceTransfer
from tilesight_for_tilelang.semantics.dependencies.recursive import root_domain
from tilesight_for_tilelang.semantics.dependencies.sequence import apply, compose, summarize, transfer
from test_sequence_transfers import access, cells, operation, sequence, storage


def frontier_points(frontiers):
    return {(int(f.occurrence.source.path[-1]), x[0]) for f in frontiers for x in cells(f.region)}


def snapshot(summary):
    return {
        'entry': frontier_points(summary.entry_reads),
        'first': frontier_points(summary.first_writes),
        'writers': frontier_points(tuple(f for b in summary.state.allocations for f in b.writers)),
        'readers': frontier_points(tuple(f for b in summary.state.allocations for f in b.readers)),
        'edges': {(int(d.source.source.path[-1]), int(d.target.source.path[-1]), d.kind, x[0])
                  for d in summary.dependencies for x in cells(d.intersection)},
    }


def oracle(instructions):
    """Point execution exists only in tests; production never expands elements."""
    expected = {key: set() for key in ('entry', 'first', 'writers', 'readers', 'edges')}
    writers, readers, first = {}, {}, {}
    for index, operands in enumerate(instructions):
        reads = set().union(*(set(range(lo, hi)) for mode, lo, hi in operands if mode == 'read'))
        writes = set().union(*(set(range(lo, hi)) for mode, lo, hi in operands if mode == 'write'))
        for x in reads:
            if x in writers:
                expected['edges'].add((writers[x], index, 'RAW', x))
            else:
                expected['entry'].add((index, x))
        for x in writes:
            if x in writers:
                expected['edges'].add((writers[x], index, 'WAW', x))
            expected['edges'].update((r, index, 'WAR', x) for r in readers.get(x, ()))
            first.setdefault(x, index)
            writers[x], readers[x] = index, set()
        for x in reads - writes:
            readers.setdefault(x, set()).add(index)
    expected['first'] = {(index, x) for x, index in first.items()}
    expected['writers'] = {(index, x) for x, index in writers.items()}
    expected['readers'] = {(index, x) for x, indices in readers.items() for index in indices}
    return expected


def parenthesizations(summaries, context):
    if len(summaries) == 1:
        yield summaries[0]
        return
    for split in range(1, len(summaries)):
        for left in parenthesizations(summaries[:split], context):
            for right in parenthesizations(summaries[split:], context):
                yield compose(left, right, context)


def test_associativity_and_first_write_provenance_exhaustive():
    s, context = storage(size=3), root_domain().expression_context
    choices = [tuple((m, lo, hi) for m in ('read', 'write') if mode in (m, 'rmw'))
               for mode in ('read', 'write', 'rmw') for lo, hi in ((0, 1), (1, 3), (0, 3))]
    for instructions in product(choices, repeat=3):
        nodes = [operation(i, *(access(s, *item) for item in operands))
                 for i, operands in enumerate(instructions)]
        summaries = tuple(summarize(node) for node in nodes)
        expected = oracle(instructions)
        for result in parenthesizations(summaries, context):
            assert result.complete and snapshot(result) == expected
        assert snapshot(transfer(sequence(sequence(nodes[0], nodes[1]), nodes[2]))) == expected


def test_multi_operand_partial_tiles_all_parenthesizations():
    rng, s, context = random.Random(619), storage(size=5), root_domain().expression_context
    for _ in range(32):
        instructions = []
        for _ in range(4):
            operands = []
            for _ in range(rng.randint(1, 4)):
                lo, hi = sorted(rng.sample(range(6), 2))
                operands.append((rng.choice(('read', 'write')), lo, hi))
            instructions.append(operands)
        summaries = tuple(summarize(operation(i, *(access(s, *item) for item in operands)))
                          for i, operands in enumerate(instructions))
        expected = oracle(instructions)
        for result in parenthesizations(summaries, context):
            assert result.complete and snapshot(result) == expected


def test_summary_reused_with_different_callers_without_source_revisit(monkeypatch):
    from tilesight_for_tilelang.semantics.dependencies import sequence as implementation
    s, context = storage(), root_domain().expression_context
    subtree = sequence(operation(1, access(s, 'read')), operation(2, access(s, 'write', 2, 5)))
    summary = summarize(subtree)
    before = snapshot(summary)
    caller_summary = summarize(operation(0, access(s, 'write')))
    caller = caller_summary.state
    def no_visit(*args, **kwargs):
        raise AssertionError('applying a summary re-interpreted its source')
    monkeypatch.setattr(implementation, 'summarize', no_visit)
    empty = apply(summary, SequenceState(), context)
    bound = apply(summary, caller, context)
    combined = apply(summary, caller_summary, context)
    assert snapshot(empty) == before and snapshot(summary) == before
    assert not bound.entry_reads
    # The caller's write is not the subtree's first write.
    assert frontier_points(bound.first_writes) == {(2, x) for x in range(2, 5)}
    # A full caller summary changes the result scope to caller + subtree.
    assert frontier_points(combined.first_writes) == {(0, x) for x in range(8)}
    assert not combined.entry_reads
    assert snapshot(combined)['writers'] == snapshot(bound)['writers']
    assert snapshot(combined)['edges'] == snapshot(bound)['edges']
    assert {(int(d.source.source.path[-1]), int(d.target.source.path[-1]), d.kind)
            for d in bound.dependencies} == {(0, 1, 'RAW'), (0, 2, 'WAW'), (1, 2, 'WAR')}
    assert len(caller.allocations[0].writers) == 1 and not caller.allocations[0].readers


def test_rollback_drops_tentative_first_writes_and_entry_only_for_affected_allocation():
    s, q, context = storage(), storage('Q'), root_domain().expression_context
    unknown = replace(access(s, 'write'), normalized_indices=('unknown',))
    a = summarize(operation(0, unknown))
    b = summarize(sequence(operation(1, access(s, 'read'), access(q, 'read')),
                           operation(2, access(s, 'write'), access(q, 'write'))))
    result = compose(a, b, context)
    assert not result.complete
    assert all(f.region.access.storage.storage_id == 'Q' for f in result.entry_reads + result.first_writes)
    assert frontier_points(result.entry_reads) == {(1, x) for x in range(8)}
    assert frontier_points(result.first_writes) == {(2, x) for x in range(8)}
    assert len(result.unresolved_reads) == 1
    assert result.unresolved_reads[0].region.access.storage.storage_id == 'S'
    # Internal B WAR is independent of its unknown incoming value and survives.
    assert {d.intersection.access.storage.storage_id for d in result.dependencies} == {'S', 'Q'}


def test_identity_and_readonly_scope_requirements():
    s, context = storage(), root_domain().expression_context
    identity = SequenceTransfer(SequenceState())
    reads = summarize(sequence(operation(0, access(s, 'read')), operation(1, access(s, 'read'))))
    assert snapshot(compose(identity, reads, context)) == snapshot(reads)
    assert snapshot(compose(reads, identity, context)) == snapshot(reads)
    assert len(reads.entry_reads) == len(reads.state.allocations[0].readers) == 2
    assert not reads.first_writes
    result = compose(reads, summarize(operation(2, access(s, 'write'))), context)
    assert {(int(d.source.source.path[-1]), d.kind) for d in result.dependencies} == {(0, 'WAR'), (1, 'WAR')}
    assert not result.state.allocations[0].readers


def test_partial_write_first_origin_is_not_last_origin():
    s = storage()
    result = summarize(sequence(operation(0, access(s, 'write', 0, 4)),
                                operation(1, access(s, 'write', 2, 7)),
                                operation(2, access(s, 'write', 5, 8))))
    assert frontier_points(result.first_writes) == ({(0, x) for x in range(4)} |
        {(1, x) for x in range(4, 7)} | {(2, 7)})
    assert frontier_points(result.state.allocations[0].writers) == ({(0, 0), (0, 1)} |
        {(1, x) for x in range(2, 5)} | {(2, x) for x in range(5, 8)})


@pytest.mark.parametrize('global_effect', [False, True])
def test_unknown_is_reported_without_claiming_suffix_recovery(global_effect, monkeypatch):
    """Unknown effects are outside the complete-domain composition contract."""
    from conftest import needs_tilesight
    if needs_tilesight.args[0]:
        pytest.skip('needs pinned TileSight environment')
    from tilesight_for_tilelang import backend
    from tilesight_for_tilelang.semantics.completeness import completeness_payload
    from test_sequence_transfers import project_for_test
    s, context = storage(), root_domain().expression_context
    if global_effect:
        unknown = sequence(operation(0, access(s, 'write')), kind='attribute', name='opaque')
    else:
        unknown = operation(0, replace(access(s, 'write'), normalized_indices=('unknown',)))
    write, read = operation(1, access(s, 'write')), operation(2, access(s, 'read'))
    results = (
        transfer(sequence(unknown, write, read)),
        transfer(sequence(unknown, sequence(write, read))),
        apply(summarize(sequence(write, read)), summarize(unknown), context),
    )
    ts = backend.load()
    calls = []
    def unexpected_analyze(*args, **kwargs):
        calls.append((args, kwargs))
        raise AssertionError('partial summary reached complete analysis')
    monkeypatch.setattr(backend, 'analyze', unexpected_analyze)
    for result in results:
        assert not result.complete
        assert any(unknown.source in gap.sources for gap in result.gaps)
        assert not result.entry_reads  # affected reads are not external inputs
        diagnostic = completeness_payload(result.gaps)
        assert diagnostic['status'] == 'partial'
        assert {'latency', 'timeline'} <= set(diagnostic['unavailable_outputs'])
        assert any(unknown.source.node_id in gap['sources'] for gap in diagnostic['gaps'])
        with pytest.raises(AssertionError, match='partial scope is diagnostic-only'):
            official, *_ = project_for_test([write, read], result, ts)
            backend.analyze(ts, official, backend.arch(ts))
    assert not calls


def test_unknown_write_does_not_leave_a_stale_definite_producer():
    s = storage()
    write = operation(0, access(s, 'write'))
    unknown = operation(1, replace(access(s, 'write'), normalized_indices=('unknown',)))
    read = operation(2, access(s, 'read'))
    for tree in (sequence(write, unknown, read), sequence(write, sequence(unknown, read))):
        result = transfer(tree)
        assert not result.complete and not result.entry_reads and result.unresolved_reads
        assert not result.dependencies
