"""First guaranteed completion belongs to its original wait, not a later drain."""
from dataclasses import replace
import random

import pytest
pytest.importorskip('tilelang')
from tilelang import tvm
from tilesight_for_tilelang.semantics.dependencies.queue_completion import (
    resolve_queue_completions, _Index, _Context, _Unknown)
from tilesight_for_tilelang.semantics.dependencies.queue_streams import rank_queue_streams, COMMIT
from test_queue_streams import ranked, commit, wait, effect_rows
from test_sync_streams import evaluate
from test_sync_facts import collect, frozen_inventory, gemm
from test_recursive_scalar_state import loop
from test_recursive_kernel_context import binding

t = tvm.tirx


def resolved(stmt):
    result = resolve_queue_completions(ranked(stmt))
    assert not result.gaps, [(g.sources, g.reason) for g in result.gaps]
    return result


def triple(cut, **values):
    return tuple(evaluate(v, **values) for v in (cut.committed, cut.before, cut.after))


def associations(result, cut, group, **values):
    matches = []
    for relation in result.relations:
        if relation.cut is not cut:
            continue
        params = dict(values, completed_group=group)
        if evaluate(relation.group, **params) != group:
            continue
        if evaluate(relation.condition, **params):
            matches.append((relation.commit, tuple(
                (a, evaluate(v, **params)) for a, v in relation.source_coordinates)))
    return matches


def test_later_weaker_wait_preserves_first_observer():
    result = resolved(t.SeqStmt([commit(), wait(0), wait(1), wait(0)]))
    a, b, c = result.cuts
    assert [triple(x) for x in (a, b, c)] == [(1, 0, 1), (1, 1, 1), (1, 1, 1)]
    assert len(associations(result, a, 0)) == 1
    assert not associations(result, b, 0) and not associations(result, c, 0)
    assert all(x.cut is a for x in result.relations)


def test_partial_then_drain_has_two_distinct_completion_sources():
    result = resolved(t.SeqStmt([commit(), commit(), wait(1), wait(0)]))
    partial, drain = result.cuts
    assert triple(partial) == (2, 0, 1)
    assert triple(drain) == (2, 1, 2)
    assert len(associations(result, partial, 0)) == 1
    assert not associations(result, partial, 1)
    assert len(associations(result, drain, 1)) == 1
    assert not associations(result, drain, 0)


@pytest.mark.parametrize('n', [1, 2, 7])
def test_fewer_groups_than_wait_limit_is_known_no_completion(n):
    result = resolved(t.SeqStmt([commit(), wait(n)]))
    cut, = result.cuts
    assert triple(cut) == (1, 0, 0)
    assert not result.relations and not cut.witnesses


def test_internal_wait_and_empty_commit_keep_work_owner_identity():
    result = resolved(t.SeqStmt([t.Evaluate(gemm(wait=0)), commit(), wait(0)]))
    first, last = result.cuts
    one, = associations(result, first, 0)
    two, = associations(result, last, 1)
    assert one[0].owner_ids and not two[0].owner_ids
    assert triple(first) == (1, 0, 1) and triple(last) == (2, 1, 2)


def test_wait1_relates_previous_iteration_not_same_round():
    k = t.Var('k', 'int32')
    result = resolved(loop(k, 6, t.SeqStmt([commit(), wait(1)]), start=4))
    cut, = result.cuts
    for iteration in range(4, 10):
        q = iteration-4
        assert triple(cut, k=iteration) == (q+1, max(0, q-1), q)
        matches = associations(result, cut, q-1, k=iteration)
        if iteration == 4:
            assert not matches
        else:
            _, coordinates = matches[0]
            assert len(matches) == 1 and coordinates[0][1] == iteration-1


def test_prime_drain_is_not_lost_across_loop_boundary():
    k = t.Var('k', 'int32')
    result = resolved(t.SeqStmt([commit(), wait(0), loop(k, 4, wait(1))]))
    prime, later = result.cuts
    assert triple(prime) == (1, 0, 1)
    for iteration in range(4):
        assert triple(later, k=iteration) == (1, 1, 1)
    assert all(r.cut is prime for r in result.relations)


def test_same_source_fragments_keep_distinct_fixed_limit_channels():
    k = t.Var('k', 'int32')
    result = resolved(t.SeqStmt([commit(),
        loop(k, 3, t.IfThenElse(t.Or(k == 0, k == 2), wait(k), None)),
        wait(0)]))
    first, weaker, tail = result.cuts
    assert first.wait.source == weaker.wait.source
    assert first.wait.advances != weaker.wait.advances
    assert (first.wait.wait_limit, weaker.wait.wait_limit) == (0, 2)
    assert triple(first, k=0) == (1, 0, 1)
    assert triple(weaker, k=2) == (1, 1, 1)
    assert triple(tail) == (1, 1, 1)
    assert len(associations(result, first, 0, k=0)) == 1
    assert not associations(result, first, 0, k=2)
    assert all(r.cut is first for r in result.relations)


def test_nested_groups_then_one_drain_keep_coordinate_tuple():
    i, j = t.Var('i', 'int32'), t.Var('j', 'int32')
    result = resolved(t.SeqStmt([loop(i, 2, loop(j, 3, commit(), start=-2), start=5), wait(0)]))
    cut, = result.cuts
    assert triple(cut) == (6, 0, 6)
    for group in range(6):
        _, coordinates = associations(result, cut, group)[0]
        assert [v for _, v in coordinates] == [5+group//3, -2+group%3]


def test_coherent_alternative_drain_keeps_guard_and_common_tail():
    bid, tx = t.Var('bid', 'int32'), t.Var('tx', 'int32')
    body = t.SeqStmt([commit(),
        t.IfThenElse(bid < 2, wait(0), wait(1)), wait(0)])
    inventory, participants = collect(binding(bid, 'blockIdx.x', 4,
        binding(tx, 'threadIdx.x', 128, body)))
    result = resolve_queue_completions(rank_queue_streams(inventory, participants))
    assert not result.gaps, [g.reason for g in result.gaps]
    strong, weak, tail = result.cuts
    for b in range(4):
        assert triple(tail, bid=b) == (1, int(b < 2), 1)
        assert bool(associations(result, tail, 0, bid=b)) == (b >= 2)
        assert bool(associations(result, strong, 0, bid=b)) == (b < 2)
        assert not associations(result, weak, 0, bid=b)
    for b in (-1, 4):
        assert not associations(result, strong, 0, bid=b)
        assert not associations(result, tail, 0, bid=b)


def test_both_branch_wait_relations_retain_effective_domains():
    bid, tx = t.Var('bid', 'int32'), t.Var('tx', 'int32')
    body = t.SeqStmt([commit(), commit(),
        t.IfThenElse(bid < 2, wait(0), wait(1))])
    inventory, participants = collect(binding(bid, 'blockIdx.x', 4,
        binding(tx, 'threadIdx.x', 128, body)))
    result = resolve_queue_completions(rank_queue_streams(inventory, participants))
    assert not result.gaps, [g.reason for g in result.gaps]
    strong, weak = result.cuts
    for b in range(-1, 5):
        for group in range(2):
            assert bool(associations(result, strong, group, bid=b)) == (0 <= b < 2)
            assert bool(associations(result, weak, group, bid=b)) == (2 <= b < 4 and group == 0)


def test_completion_and_witness_conditions_retain_target_loop_domain():
    k = t.Var('k', 'int32')
    result = resolved(t.SeqStmt([commit(), wait(0),
        loop(k, 4, t.SeqStmt([commit(), wait(0)]), start=5)]))
    _, cut = result.cuts
    for iteration in (4, 9):
        assert not associations(result, cut, iteration-4, k=iteration)
        assert all(not evaluate(w.condition, k=iteration) for w in cut.witnesses)
    for iteration in range(5, 9):
        assert len(associations(result, cut, iteration-4, k=iteration)) == 1


def test_unknown_prior_wait_retains_lower_bound_but_not_first_attribution():
    n = t.Var('n', 'int32')
    result = resolve_queue_completions(ranked(t.SeqStmt([commit(), wait(n), wait(0)])))
    unknown, drain = result.cuts
    assert unknown.gaps and drain.gaps
    assert triple(drain) == (1, 0, 1)
    assert any(w.completed_prefix is None for w in drain.witnesses)
    assert not result.relations
    assert result.gaps


def test_missing_known_prefix_is_not_assumed_initial_zero():
    streams = ranked(t.SeqStmt([commit(), wait(0), commit(), wait(0)]))
    summary, = streams.summaries
    second_wait = effect_rows(summary)[-1]
    broken = replace(second_wait, cursors=tuple(c for c in second_wait.cursors
        if c.channel == COMMIT))
    changed = replace(summary, endpoints=tuple(broken if r is second_wait else r
        for r in summary.endpoints))
    result = resolve_queue_completions(replace(streams, summaries=(changed,)))
    assert any(g.reason == 'queue_cursor_prefix_missing' for g in result.gaps)
    assert not any(r.cut.wait is broken for r in result.relations)


@pytest.mark.parametrize('seed', range(8))
def test_small_concrete_group_list_oracle(seed):
    rng = random.Random(seed)
    actions = [('commit', None)]
    actions += [('commit', None) if rng.randrange(2) else ('wait', rng.randrange(4))
                for _ in range(7)]
    actions.append(('wait', 0))
    k = t.Var('k', 'int32')
    body = t.SeqStmt([commit() if kind == 'commit' else wait(n) for kind, n in actions])
    result = resolved(loop(k, 4, body))
    summary, = result.streams.summaries
    rows = effect_rows(summary)
    waits = iter(result.cuts)
    cuts = {position: next(waits) for position, (kind, _) in enumerate(actions) if kind == 'wait'}
    groups, completed = [], 0
    for iteration in range(4):
        for position, (kind, n) in enumerate(actions):
            if kind == 'commit':
                groups.append((rows[position], iteration))
            else:
                after = max(completed, max(0, len(groups)-n))
                cut = cuts[position]
                assert triple(cut, k=iteration) == (len(groups), completed, after)
                for g in range(len(groups)):
                    matches = associations(result, cut, g, k=iteration)
                    assert len(matches) == int(completed <= g < after)
                    if matches:
                        commit_row, coords = matches[0]
                        assert commit_row is groups[g][0]
                        assert coords[0][1] == groups[g][1]
                completed = after


def test_billion_round_completion_is_symbolic():
    k = t.Var('k', 'int32')
    result = resolved(loop(k, 10**9, t.SeqStmt([commit(), wait(0)])))
    cut, = result.cuts
    assert len(result.relations) == 1
    for iteration in (0, 123456, 999999999):
        assert triple(cut, k=iteration) == (iteration+1, iteration, iteration+1)
        assert associations(result, cut, iteration, k=iteration)[0][1][0][1] == iteration


def test_interleaved_sources_have_exact_partition_independent_of_query():
    k = t.Var('k', 'int32')
    streams = ranked(loop(k, 4, t.SeqStmt([commit() for _ in range(7)] + [wait(0)])))
    summary, = streams.summaries
    target = effect_rows(summary)[-1]
    index = _Index(streams, summary)
    assert index.partition(_Context(target), COMMIT) == (0, 27)
    # The certificate concerns all source groups, including previous/future
    # rounds; applying it still checks the receiving query's interval.
    assert index.locate(_Context(target), COMMIT, t.IntImm('int64', 27),
                        t.const(True, 'bool'))
    with pytest.raises(_Unknown, match='queue_occurrence_not_covered'):
        index.locate(_Context(target), COMMIT, t.IntImm('int64', 28),
                     t.const(True, 'bool'))


@pytest.mark.parametrize('mode', ['missing', 'duplicate', 'sparse', 'empty'])
def test_incomplete_or_duplicate_family_set_has_no_partition(mode):
    k = t.Var('k', 'int32')
    streams = ranked(loop(k, 4, t.SeqStmt([commit() for _ in range(7)] + [wait(0)])))
    summary, = streams.summaries
    rows = effect_rows(summary)
    commits, target = rows[:-1], rows[-1]
    selected = {'missing': commits[:-1], 'duplicate': commits[:-1] + [commits[0]],
                'sparse': commits[:1], 'empty': []}[mode]
    summary = replace(summary, endpoints=tuple(selected + [target]))
    streams = replace(streams, summaries=(summary,))
    index = _Index(streams, summary)
    assert index.partition(_Context(target), COMMIT) is None


def test_singleton_partition_and_coherent_domain_mismatch():
    streams = ranked(t.SeqStmt([commit(), wait(0)]))
    summary, = streams.summaries
    assert _Index(streams, summary).partition(
        _Context(effect_rows(summary)[-1]), COMMIT) == (0, 0)
    bid, tx = t.Var('bid', 'int32'), t.Var('tx', 'int32')
    inventory, participants = collect(binding(bid, 'blockIdx.x', 4,
        binding(tx, 'threadIdx.x', 128, t.SeqStmt([
            t.IfThenElse(bid < 2, commit(), commit()), wait(0)]))))
    streams = rank_queue_streams(inventory, participants)
    summary, = streams.summaries
    assert _Index(streams, summary).partition(
        _Context(effect_rows(summary)[-1]), COMMIT) is None
    # Exact guarded lookup remains available; no certificate is not a rejection.
    result = resolve_queue_completions(streams)
    assert not result.gaps
    for b in range(4):
        assert len(associations(result, result.cuts[0], 0, bid=b)) == 1


@pytest.mark.parametrize('name', ['gemm', 'gqa', 'gelu', 'sum'])
def test_frozen_completion_preserves_gqa_qk_pv_separation(name):
    inventory, participants = frozen_inventory(name)
    result = resolve_queue_completions(rank_queue_streams(inventory, participants))
    assert not result.gaps, [(g.sources, g.reason) for g in result.gaps]
    assert result.streams.participants.owners is participants.owners
    if name in ('gelu', 'sum'):
        assert not result.cuts and not result.relations
        return
    assert len(result.cuts) == {'gemm': 1, 'gqa': 8}[name]
    for cut in result.cuts:
        axes = [a for a in cut.wait.domain.axes if a.execution == 'temporal']
        if not axes:
            assert triple(cut) in ((1, 0, 1), (128, 127, 128))
            continue
        axis, = axes
        iterations = (0, 31, 127) if name == 'gemm' else (1, 17, 63)
        for iteration in iterations:
            values = {str(axis.variable.name): iteration, 'bx': 0, 'by': 0, 'bz': 0}
            expected = ((iteration+1, iteration, iteration+1) if name == 'gemm' else
                (2*iteration+1, 2*iteration-1, 2*iteration) if cut.wait.wait_limit == 1 else
                (2*iteration+1, 2*iteration, 2*iteration+1))
            assert triple(cut, **values) == expected
            group = expected[1]
            matches = associations(result, cut, group, **values)
            assert len(matches) == 1
            assert matches[0][1][0][1] == iteration
