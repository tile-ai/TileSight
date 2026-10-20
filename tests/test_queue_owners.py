"""Owner completion is AND cells / OR guarded wait-return alternatives."""
from dataclasses import replace
from itertools import product

import pytest
pytest.importorskip('tilelang')
from tilelang import tvm
from tilesight_for_tilelang.semantics.dependencies.queue_owners import join_queue_owners
from tilesight_for_tilelang.semantics.dependencies.queue_completion import resolve_queue_completions
from tilesight_for_tilelang.semantics.dependencies.queue_streams import rank_queue_streams, COMMIT
from tilesight_for_tilelang.semantics.dependencies.participants import _bounds
from test_queue_streams import ranked, commit, wait
from test_sync_facts import collect, frozen_inventory, gemm
from test_recursive_scalar_state import loop
from test_recursive_kernel_context import binding

t = tvm.tirx


def tile():
    return t.Evaluate(gemm(wait=-1))


def build(stmt, threads=128):
    return join_queue_owners(resolve_queue_completions(ranked(stmt, threads)))


def value(expr, bindings):
    if type(expr) is int:
        return expr
    result = t.stmt_functor.substitute(expr, {
        var: t.IntImm(var.dtype, val) for var, val in bindings.items()})
    return int(tvm.arith.Analyzer().simplify(result))


def matching(requirement, cell, source=(), *, parameters=None):
    """Test-only small-domain enumeration; production preserves all binders."""
    bindings = dict(parameters or {})
    bindings.update((v, n) for (_, v), n in zip(requirement.coordinates, source))
    found = []
    for observer in cell.observers:
        coordinates = [(v, range(*_bounds(observer.completion.domain, a)))
                       for a, v in observer.wait_coordinates]
        if observer.group_parameter is not None:
            coordinates.append((observer.group_parameter, range(observer.group_upper_bound)))
        for numbers in product(*(r for _, r in coordinates)):
            local = dict(bindings)
            local.update((v, n) for (v, _), n in zip(coordinates, numbers))
            if value(observer.condition, local):
                found.append((observer, local))
    return found


def completed(requirement, source=(), *, parameters=None, returned=lambda o, b: True):
    return not requirement.partition_gaps and bool(requirement.cells) and all(any(returned(o, b) for o, b in
        matching(requirement, cell, source, parameters=parameters)) for cell in requirement.cells)


def test_two_cells_one_work_owner_and_different_wait_endpoints():
    tx = t.Var('tx', 'int32')
    inventory, participants = collect(binding(tx, 'threadIdx.x', 256,
        t.SeqStmt([tile(), t.IfThenElse(tx < 128, wait(0), wait(0))])))
    result = join_queue_owners(resolve_queue_completions(rank_queue_streams(inventory, participants)))
    assert not result.gaps
    requirement, = result.requirements
    assert requirement.owner is participants.owners[0]
    assert requirement.participants.intervals == ((0, 256),)
    assert [c.participants.intervals for c in requirement.cells] == [((0, 128),), ((128, 256),)]
    assert len({c.observers[0].completion.source for c in requirement.cells}) == 2
    assert result.completions.streams.participants.owners is participants.owners
    assert completed(requirement)
    first = requirement.cells[0].observers[0].completion
    assert not completed(requirement, returned=lambda o, b: o.completion is first)
    assert not completed(requirement, returned=lambda o, b: False)


def test_different_group_ordinals_still_join_same_original_tile():
    tx = t.Var('tx', 'int32')
    inventory, participants = collect(binding(tx, 'threadIdx.x', 256,
        t.SeqStmt([t.IfThenElse(tx < 128, commit(), t.Evaluate(0)),
                   tile(), t.IfThenElse(tx < 128, wait(0), wait(0))])))
    result = join_queue_owners(resolve_queue_completions(rank_queue_streams(inventory, participants)))
    assert not result.gaps
    requirement, = result.requirements
    assert completed(requirement)
    cursors = [next(c.value for c in cell.commits[0].cursors if c.channel == COMMIT)
               for cell in requirement.cells]
    assert [value(c, {}) for c in cursors] == [1, 0]


def test_missing_wait_cell_is_not_dropped_from_required_domain():
    tx = t.Var('tx', 'int32')
    inventory, participants = collect(binding(tx, 'threadIdx.x', 256,
        t.SeqStmt([tile(), t.IfThenElse(tx < 128, wait(0), t.Evaluate(0))])))
    result = join_queue_owners(resolve_queue_completions(rank_queue_streams(inventory, participants)))
    requirement, = result.requirements
    assert len(requirement.cells) == 2 and len(requirement.cells[0].observers) == 1
    assert not requirement.cells[1].observers and not completed(requirement)
    assert 'owner_cell_without_completion_observer' in [g.reason for g in result.gaps]


def test_effective_owner_domain_not_declared_launch_extent():
    tx = t.Var('tx', 'int32')
    inventory, participants = collect(binding(tx, 'threadIdx.x', 256,
        t.IfThenElse(tx >= 128, t.SeqStmt([tile(), wait(0)]), t.Evaluate(0))))
    result = join_queue_owners(resolve_queue_completions(rank_queue_streams(inventory, participants)))
    assert not result.gaps
    requirement, = result.requirements
    assert requirement.participants.axes[0].extent == 256
    assert requirement.participants.intervals == ((128, 256),)
    assert len(requirement.cells) == 1 and completed(requirement)


def test_cross_round_wait_keeps_original_coordinate_and_unobserved_suffix():
    k = t.Var('k', 'int32')
    result = build(loop(k, 5, t.SeqStmt([tile(), wait(1)]), start=4))
    assert not result.gaps
    requirement, = result.requirements
    for source in range(3, 10):
        matches = matching(requirement, requirement.cells[0], (source,))
        assert bool(matches) == (4 <= source < 8)
        for observer, bindings in matches:
            assert bindings[observer.wait_coordinates[0][1]] == source+1
            assert not observer.wait_coordinates[0][1].same_as(requirement.coordinates[0][1])


def test_different_observer_rounds_between_cells_are_not_forced_equal():
    k, tx = t.Var('k', 'int32'), t.Var('tx', 'int32')
    inventory, participants = collect(binding(tx, 'threadIdx.x', 256,
        loop(k, 4, t.SeqStmt([tile(), t.IfThenElse(tx < 128, wait(0), wait(1))]))))
    result = join_queue_owners(resolve_queue_completions(rank_queue_streams(inventory, participants)))
    assert not result.gaps
    requirement, = result.requirements
    for source in range(4):
        assert completed(requirement, (source,)) == (source < 3)
        for index, cell in enumerate(requirement.cells):
            for observer, bindings in matching(requirement, cell, (source,)):
                assert bindings[observer.wait_coordinates[0][1]] == source+index


def test_batched_drain_does_not_require_one_group_per_wait():
    k = t.Var('k', 'int32')
    result = build(t.SeqStmt([loop(k, 4, t.SeqStmt([tile(), tile()])), wait(0)]))
    assert not result.gaps and len(result.requirements) == 2
    for requirement in result.requirements:
        assert requirement.cells[0].observers[0].group_upper_bound == 8
        for source in range(-1, 5):
            assert completed(requirement, (source,)) == (0 <= source < 4)
            if 0 <= source < 4:
                assert len(matching(requirement, requirement.cells[0], (source,))) == 1


def test_per_round_and_batched_observers_can_join_one_owner():
    k, tx = t.Var('k', 'int32'), t.Var('tx', 'int32')
    inventory, participants = collect(binding(tx, 'threadIdx.x', 256, t.SeqStmt([
        loop(k, 5, t.SeqStmt([tile(), t.IfThenElse(tx < 128, wait(0), None)]), start=3),
        t.IfThenElse(tx >= 128, wait(0), None)])))
    result = join_queue_owners(resolve_queue_completions(rank_queue_streams(inventory, participants)))
    assert not result.gaps
    requirement, = result.requirements
    left, right = requirement.cells
    assert left.observers[0].wait_coordinates
    assert not right.observers[0].wait_coordinates
    assert right.observers[0].group_parameter is not None
    for source in range(2, 9):
        assert completed(requirement, (source,)) == (3 <= source < 8)
        assert not completed(requirement, (source,),
                             returned=lambda o, b: o.completion is left.observers[0].completion)


def test_nested_source_axes_with_identical_printed_names_stay_distinct():
    i, j = t.Var('same', 'int32'), t.Var('same', 'int32')
    result = build(t.SeqStmt([loop(i, 2, loop(j, 3, tile(), start=-2), start=5), wait(0)]))
    assert not result.gaps
    requirement, = result.requirements
    assert len(requirement.coordinates) == 2
    assert requirement.coordinates[0][0] is not requirement.coordinates[1][0]
    for a, b in product(range(4, 8), range(-3, 2)):
        assert completed(requirement, (a, b)) == (5 <= a < 7 and -2 <= b < 1)


def test_coherent_alternatives_and_earlier_observer_are_preserved():
    bid, tx = t.Var('bid', 'int32'), t.Var('tx', 'int32')
    inventory, participants = collect(binding(bid, 'blockIdx.x', 4,
        binding(tx, 'threadIdx.x', 128, t.SeqStmt([
            tile(), t.IfThenElse(bid < 2, wait(0), wait(1)), wait(0)]))))
    result = join_queue_owners(resolve_queue_completions(rank_queue_streams(inventory, participants)))
    assert not result.gaps
    requirement, = result.requirements
    assert len(requirement.cells[0].observers) == 2
    for b in range(-1, 5):
        matches = matching(requirement, requirement.cells[0], parameters={bid: b})
        assert len(matches) == int(0 <= b < 4)
        if matches:
            observer, _ = matches[0]
            assert observer.relation.cut is result.completions.cuts[0 if b < 2 else 2]


@pytest.mark.parametrize('mode', ['missing', 'duplicate', 'overlapping'])
def test_physical_partition_defects_remain_visible(mode):
    tx = t.Var('tx', 'int32')
    inventory, participants = collect(binding(tx, 'threadIdx.x', 256,
        t.SeqStmt([tile(), t.IfThenElse(tx < 128, wait(0), wait(0))])))
    completions = resolve_queue_completions(rank_queue_streams(inventory, participants))
    a, b = participants.cells
    cells = {'missing': (a,), 'duplicate': (a, a, b),
             'overlapping': (a, replace(b, participants=replace(b.participants,
                                                       intervals=((64, 256),))))}[mode]
    streams = replace(completions.streams, participants=replace(participants, cells=cells))
    result = join_queue_owners(replace(completions, streams=streams))
    assert any(g.reason == 'owner_participant_partition_incomplete' for g in result.gaps)
    requirement, = result.requirements
    assert requirement.partition_gaps and not completed(requirement)
    if mode != 'missing':
        assert any(g.reason == 'owner_participant_partition_overlaps' for g in result.gaps)


@pytest.mark.parametrize('mode', ['missing_source_axis', 'free_variable'])
def test_unbound_coordinates_do_not_become_unconditional_observers(mode):
    k = t.Var('k', 'int32')
    completions = resolve_queue_completions(ranked(loop(k, 3, t.SeqStmt([tile(), wait(0)]))))
    relation, = completions.relations
    relation = (replace(relation, source_coordinates=()) if mode == 'missing_source_axis'
                else replace(relation, condition=t.And(relation.condition,
                                                       t.Var('alien', 'int32') == 0)))
    result = join_queue_owners(replace(completions, relations=(relation,)))
    requirement, = result.requirements
    assert not requirement.cells[0].observers
    reason = ('owner_completion_source_axes_missing' if mode == 'missing_source_axis'
              else 'owner_completion_free_coordinate')
    assert reason in [g.reason for g in result.gaps]


def test_billion_round_output_is_structural_and_condition_is_not_completion():
    k = t.Var('k', 'int32')
    result = build(loop(k, 10**9, t.SeqStmt([tile(), wait(0)])))
    assert not result.gaps
    requirement, = result.requirements
    cell, = requirement.cells
    observer, = cell.observers
    assert observer.group_parameter is None
    bindings = {requirement.coordinates[0][1]: 999999999,
                observer.wait_coordinates[0][1]: 999999999}
    assert value(observer.condition, bindings) == 1
    assert observer.completion is observer.relation.cut.wait


@pytest.mark.parametrize('name', ['gemm', 'gqa', 'gelu', 'sum'])
def test_frozen_owners_keep_identity_and_real_domains(name):
    inventory, participants = frozen_inventory(name)
    result = join_queue_owners(resolve_queue_completions(rank_queue_streams(inventory, participants)))
    assert not result.gaps, [g.reason for g in result.gaps]
    assert len(result.requirements) == {'gemm': 1, 'gqa': 8, 'gelu': 0, 'sum': 0}[name]
    assert len(participants.owners) == {'gemm': 17, 'gqa': 103, 'gelu': 3, 'sum': 5}[name]
    assert result.completions.streams.participants.owners is participants.owners
    for requirement in result.requirements:
        assert requirement.owner is participants.owners[requirement.owner.owner_id]
        assert len(requirement.cells) == 1 and len(requirement.cells[0].observers) == 1
        assert all(_bounds(requirement.owner.domain, a) == interval
                   for a, interval in zip(requirement.participants.axes,
                                          requirement.participants.intervals))
