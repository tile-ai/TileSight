"""Commit and wait coordinates share the tree fold, not a completion model."""
from dataclasses import replace
from itertools import product

import pytest
pytest.importorskip('tilelang')
from tilelang import tvm
from tilesight_for_tilelang.semantics.contracts import QueueChannel
from tilesight_for_tilelang.semantics.dependencies.queue_streams import (
    COMMIT, rank_queue_streams, lookup_queue_cursor, build_queue_ordinal_map)
from test_sync_facts import call, collect, gemm, frozen_inventory, barrier, block
from test_sync_streams import evaluate
from test_recursive_kernel_context import binding
from test_recursive_scalar_state import loop

t = tvm.tirx


def commit():
    return t.Evaluate(call('tl.warpgroup_commit_batch'))


def wait(n=0):
    return t.Evaluate(call('tl.wait_wgmma', n))


def ranked(stmt, threads=128):
    tx = t.Var('tx', 'int32')
    inventory, participants = collect(binding(tx, 'threadIdx.x', threads, stmt))
    return rank_queue_streams(inventory, participants)


def clean(result):
    assert not result.gaps, [g.reason for g in result.gaps]
    assert all(not s.gaps for s in result.summaries), [
        [g.reason for g in s.gaps] for s in result.summaries]
    return result.summaries


def effect_rows(summary):
    return [r for r in summary.endpoints if r.effect is not None and
            r.effect.mechanism == 'wgmma']


def cursor(result, summary, row, channel=COMMIT, **values):
    value, gaps = lookup_queue_cursor(result, summary, row, channel)
    assert not gaps, gaps
    return evaluate(value.value, **values)


def test_consecutive_waits_have_own_ordinals_not_commit_indices():
    k = t.Var('k', 'int32')
    result = ranked(loop(k, 4, t.SeqStmt([commit(), wait(0), wait(1)])))
    summary, = clean(result)
    c, a, b = effect_rows(summary)
    for i in range(4):
        assert cursor(result, summary, c, k=i) == i
        assert cursor(result, summary, a, k=i) == i+1
        assert cursor(result, summary, b, k=i) == i+1
        assert cursor(result, summary, a, a.advances, k=i) == i
        assert cursor(result, summary, b, b.advances, k=i) == i
        assert cursor(result, summary, b, a.advances, k=i) == i+1
    assert a.advances != b.advances
    for row in (a, b):
        view = build_queue_ordinal_map(result, summary, row)
        assert not view.gaps and view.bounds == (0, 3)


def test_empty_commit_and_internal_wait_preserve_effect_order():
    result = ranked(t.SeqStmt([t.Evaluate(gemm(wait=0)), commit(), wait(1)]))
    summary, = clean(result)
    c, a, empty, b = effect_rows(summary)
    assert c.owner_ids and not empty.owner_ids
    assert [cursor(result, summary, r) for r in (c, a, empty, b)] == [0, 1, 1, 2]
    assert [r.wait_limit for r in (a, b)] == [0, 1]
    boundaries = [r for r in summary.endpoints if r.source == c.source]
    assert [r.boundary for r in boundaries] == ['issue_before', 'effect', 'effect', 'issue_after']
    assert cursor(result, summary, boundaries[-1], a.advances) == 1
    assert result.participants is not None  # Original owners remain external.


@pytest.mark.parametrize('limit', [-1, -9])
def test_negative_internal_wait_emits_no_wait_channel(limit):
    result = ranked(t.Evaluate(gemm(wait=limit)))
    summary, = clean(result)
    assert [r.effect.kind for r in effect_rows(summary)] == ['commit']
    assert [c.channel.kind for c in summary.totals] == ['commit']


@pytest.mark.parametrize('limit', [-1, 8, 200])
def test_invalid_explicit_wait_retains_endpoint_and_gap_without_guess(limit):
    result = ranked(t.SeqStmt([commit(), wait(limit), wait(0)]))
    summary, = clean(result)
    _, unknown, known = effect_rows(summary)
    assert unknown.wait_limit is None and unknown.gaps == ('queue_wait_limit_out_of_range',)
    assert known.wait_limit == 0 and not known.gaps
    assert cursor(result, summary, known, unknown.advances) == 1


def test_dynamic_wait_limit_not_specialized_by_loop_or_participant_cell():
    k = t.Var('k', 'int32')
    result = ranked(loop(k, 2, t.SeqStmt([commit(), wait(k)])))
    summary, = clean(result)
    _, unknown = effect_rows(summary)
    assert unknown.wait_limit is None and unknown.gaps == ('queue_wait_limit_not_constant',)
    assert cursor(result, summary, unknown, k=1) == 2


def test_block_and_nested_loop_do_not_reset_queue():
    i, j = t.Var('i', 'int32'), t.Var('j', 'int32')
    result = ranked(t.SeqStmt([commit(),
        loop(i, 3, block([], loop(j, 2, t.SeqStmt([commit(), wait(0)]))), start=4),
        wait(1)]))
    summary, = clean(result)
    prime, c, w, tail = effect_rows(summary)
    assert cursor(result, summary, prime) == 0
    assert cursor(result, summary, tail) == 7
    for x, y in product(range(4, 7), range(2)):
        assert cursor(result, summary, c, i=x, j=y) == 1+(x-4)*2+y
        assert cursor(result, summary, w, i=x, j=y) == 2+(x-4)*2+y
    assert not build_queue_ordinal_map(result, summary, c).gaps


def test_coherent_branches_add_guarded_prefix_not_sibling_sequence():
    bid, tx = t.Var('bid', 'int32'), t.Var('tx', 'int32')
    branch = t.IfThenElse(bid < 2, commit(), t.SeqStmt([commit(), commit()]))
    inventory, part = collect(binding(bid, 'blockIdx.x', 4,
        binding(tx, 'threadIdx.x', 128, t.SeqStmt([branch, wait(0)]))))
    result = rank_queue_streams(inventory, part)
    summary, = clean(result)
    tail = effect_rows(summary)[-1]
    for b in range(4):
        assert cursor(result, summary, tail, bid=b) == (1 if b < 2 else 2)


def test_physical_roles_have_independent_queues_and_owner_references():
    tx = t.Var('tx', 'int32')
    body = t.IfThenElse(tx < 128, t.SeqStmt([commit(), wait(0)]),
                        t.SeqStmt([commit(), commit(), wait(1)]))
    inventory, part = collect(binding(tx, 'threadIdx.x', 256, body))
    result = rank_queue_streams(inventory, part)
    a, b = clean(result)
    assert a.identity.participants != b.identity.participants
    assert cursor(result, a, effect_rows(a)[-1]) == 1
    assert cursor(result, b, effect_rows(b)[-1]) == 2
    assert result.participants.owners is part.owners


def test_fence_and_addressed_arrival_snapshot_without_advancing_group():
    b = barrier(slots=1)
    body = t.SeqStmt([commit(), t.Evaluate(call('tl.warpgroup_arrive')),
        t.Evaluate(call('tirx.ptx_arrive_barrier', b[0])), wait(0)])
    result = ranked(block([b], body))
    summary, = clean(result)
    rows = [r for r in summary.endpoints if r.effect]
    assert [cursor(result, summary, r) for r in rows] == [0, 1, 1, 1]
    assert rows[1].advances is rows[2].advances is None


def test_unowned_or_missing_prefix_is_not_zero():
    result = ranked(t.SeqStmt([commit(), wait()]))
    summary, = clean(result)
    c, w = effect_rows(summary)
    assert lookup_queue_cursor(result, summary, replace(w), COMMIT)[1]
    assert lookup_queue_cursor(result, summary, w, QueueChannel('wait'))[1]
    broken = replace(w, cursors=())
    changed = replace(summary, endpoints=(c, broken))
    bad_result = replace(result, summaries=(changed,))
    assert lookup_queue_cursor(bad_result, changed, broken, COMMIT)[1] == ('queue_cursor_prefix_missing',)
    assert build_queue_ordinal_map(bad_result, changed, broken).gaps


def test_inventory_order_never_defines_issue_order():
    result = ranked(t.SeqStmt([commit(), wait(1), commit(), wait(0)]))
    reverse = rank_queue_streams(replace(result.inventory,
        effects=tuple(reversed(result.inventory.effects))), result.participants)
    a, = clean(result)
    b, = clean(reverse)
    assert [cursor(result, a, r) for r in effect_rows(a)] == [0, 1, 1, 2]
    assert [cursor(reverse, b, r) for r in effect_rows(b)] == [0, 1, 1, 2]


def test_billion_round_queue_uses_finite_families_and_inverse():
    k = t.Var('k', 'int32')
    result = ranked(loop(k, 10**9, t.SeqStmt([commit(), wait(0)])))
    summary, = clean(result)
    c, w = effect_rows(summary)
    assert len(summary.endpoints) == 6
    assert cursor(result, summary, w, k=999_999_999) == 10**9
    view = build_queue_ordinal_map(result, summary, c)
    assert not view.gaps and view.bounds == (0, 999_999_999)


@pytest.mark.parametrize('name', ['gemm', 'gqa', 'gelu', 'sum'])
def test_frozen_queue_counts_preserve_original_owners(name):
    inventory, participants = frozen_inventory(name)
    result = rank_queue_streams(inventory, participants)
    summaries = clean(result)
    assert result.participants.owners is participants.owners
    if name in ('gelu', 'sum'):
        assert not summaries
        return
    assert len(summaries) == {'gemm': 1, 'gqa': 2}[name]
    for summary in summaries:
        total = next(c for c in summary.totals if c.channel == COMMIT)
        assert evaluate(total.value) == 128
        commits = [r for r in effect_rows(summary) if r.effect.kind == 'commit']
        waits = [r for r in effect_rows(summary) if r.effect.kind == 'group_wait']
        assert len(commits) == {'gemm': 1, 'gqa': 4}[name]
        assert all(not build_queue_ordinal_map(result, summary, r).gaps
                   for r in commits + waits)
        if name == 'gqa':
            partial = next(r for r in waits if r.wait_limit == 1)
            axis = next(a for a in partial.domain.axes if a.execution == 'temporal')
            for k in (1, 17, 63):
                bindings = {str(axis.variable.name): k}
                assert cursor(result, summary, partial, **bindings) == 2*k+1
