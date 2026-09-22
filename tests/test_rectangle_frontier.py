"""Exact overlapping rectangles retain per-cell versions and real ordering."""

import random
from dataclasses import replace
from itertools import product

import pytest

from tests.test_pipeline_access_frontier import fixture
from tilesight_for_tilelang.model.graph.access_frontier import prove_access_frontier


def test_disjoint_writes_jointly_initialize_a_whole_read():
    args = fixture(("write", "write", "read"), rectangles=(((0, 2),), ((2, 4),), ((0, 4),)))
    proof = prove_access_frontier(*args)
    assert proof.applicable and not proof.unresolved
    assert proof.read_versions == (("i2", "access:i2", ("i0", "i1")),)


@pytest.mark.parametrize("entry", [False, True])
def test_uncovered_cells_are_not_hidden_by_other_writes(entry):
    args = fixture(("write", "write", "read"), entry=entry,
                   rectangles=(((0, 1),), ((2, 4),), ((0, 4),)))
    proof = prove_access_frontier(*args)
    assert proof.applicable
    assert bool(proof.unresolved) is not entry
    assert proof.read_versions[-1][2] == tuple(sorted(("i0", "i1", "external_entry" if entry else "unresolved")))


def test_complete_partial_overwrites_replace_initial_version():
    args = fixture(("write", "write", "write", "read"),
                   rectangles=(((0, 4),), ((0, 2),), ((2, 4),), ((0, 4),)))
    proof = prove_access_frontier(*args)
    assert proof.applicable and not proof.unresolved
    assert proof.read_versions[-1][2] == ("i1", "i2")


def test_read_write_does_not_initialize_its_own_unwritten_cells():
    args = fixture(("write", "read_write"), rectangles=(((0, 2),), ((0, 4),)))
    proof = prove_access_frontier(*args)
    assert proof.applicable and proof.unresolved
    assert proof.read_versions[-1][2] == ("i0", "unresolved")


def test_partial_geometry_does_not_add_completion_order():
    p, a, b = fixture(("write", "write", "read"), rectangles=(((0, 4),), ((1, 2),), ((0, 4),)))
    p = replace(p, edges=tuple(replace(e, source_endpoint="start") for e in p.edges))
    proof = prove_access_frontier(p, a, b)
    assert not proof.applicable
    assert any("unordered_access_conflict" in x for x in proof.unresolved)


def test_async_order_callback_gets_original_objects_not_cell_copies():
    p, a, b = fixture(("write", "write", "read"), rectangles=(((0, 4),), ((1, 2),), ((0, 4),)))
    p = replace(p, edges=tuple(replace(e, source_endpoint="start") for e in p.edges))
    seen = []
    def order(before, after):
        assert any(before is x for x in a) and any(after is x for x in a)
        seen.append((before, after))
        return a.index(before) < a.index(after)
    proof = prove_access_frontier(p, a, b, access_precedes=order)
    assert proof.applicable and not proof.unresolved and seen
    assert proof.read_versions[-1][2] == ("i0", "i1")


def test_private_domains_do_not_share_initialization():
    args = fixture(("write", "write", "read"), scope="local", actors=("a", "b", "b"),
                   rectangles=(((0, 4),), ((0, 2),), ((0, 4),)))
    proof = prove_access_frontier(*args)
    assert proof.applicable and proof.unresolved
    assert proof.read_versions[-1][2] == ("i1", "unresolved")


@pytest.mark.parametrize("budget,reason", [({"max_partition_cells": 2}, "cell_budget"),
                                          ({"max_partition_memberships": 6}, "membership_budget")])
def test_partition_budgets_are_explicit(budget, reason):
    args = fixture(("write", "write", "read"), rectangles=(((0, 4),), ((1, 2),), ((0, 4),)))
    proof = prove_access_frontier(*args, **budget)
    assert not proof.applicable and reason in proof.reason
    assert proof.read_versions == ()


def test_partition_budget_is_shared_across_private_domains():
    args = fixture(("write", "write", "read") * 2, scope="local", actors=("a",) * 3 + ("b",) * 3,
                   rectangles=(((0, 4),), ((1, 2),), ((0, 4),)) * 2)
    proof = prove_access_frontier(*args, max_partition_cells=5)
    assert not proof.applicable and proof.reason == "access_partition_cell_budget"


@pytest.mark.parametrize("seed", range(20))
def test_small_overlapping_images_match_coordinate_reference(seed):
    rng = random.Random(seed)
    rectangles = tuple(tuple((start, rng.randrange(start + 1, 6))
                             for start in (rng.randrange(5), rng.randrange(5))) for _ in range(20))
    kinds = tuple(rng.choice(("write", "read", "read_write")) for _ in rectangles)
    p, a, b = fixture(kinds, rectangles=rectangles, entry=seed % 2 == 0)
    expected, state = {}, {}
    for access in a:
        points = tuple(product(*(range(low, high) for low, high in access.intervals)))
        if access.access_kind != "write":
            expected[access.instance_id] = tuple(sorted({state.get(
                point, "external_entry" if access.entry_version else "unresolved") for point in points}))
        if access.access_kind != "read":
            state.update((point, access.instance_id) for point in points)
    proof = prove_access_frontier(p, a, b)
    assert proof.applicable, proof.reason
    assert {i: v for i, _, v in proof.read_versions} == expected
    assert bool(proof.unresolved) == any("unresolved" in v for v in expected.values())
    # Source list order must not replace actual endpoint order.
    shuffled = list(a)
    rng.shuffle(shuffled)
    reordered = prove_access_frontier(p, shuffled, b)
    assert reordered.applicable
    assert {i: v for i, _, v in reordered.read_versions} == expected
