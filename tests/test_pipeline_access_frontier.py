"""Frontier checks against the original dense proof on small finite graphs."""

import random
from dataclasses import replace
from itertools import pairwise
from types import SimpleNamespace

import pytest

from tests.test_source_pipeline_contracts import data_fixture
from tilesight_for_tilelang.contracts.source.access import PipelineAccessInstance
from tilesight_for_tilelang.model.graph.access_frontier import (
    EndpointReachability,
    prove_access_frontier,
)
from tilesight_for_tilelang.model.graph.pipeline_data import (
    _covers,
    _event_reachability,
    _overlap,
    prove_source_pipeline_data,
)
from tilesight_for_tilelang.source_pipeline import (
    PipelineInstance,
    PipelineInstanceEdge,
    SourceEventPhaseProjection,
)


def fixture(kinds, *, scope="shared", actors=None, rectangles=None, entry=False):
    names = tuple(f"i{i}" for i in range(len(kinds)))
    actors = actors or ("a",) * len(kinds)
    rectangles = rectangles or (((0, 1),),) * len(kinds)
    projection = SourceEventPhaseProjection(
        "semantic",
        "schedule",
        "sync",
        tuple(
            PipelineInstance(n, n, n, a, "work", (), (), True)
            for n, a in zip(names, actors)
        ),
        tuple(
            PipelineInstanceEdge(a, "done", b, "source", ()) for a, b in pairwise(names)
        ),
        (),
    )
    accesses = tuple(
        PipelineAccessInstance(
            n, n, "access:" + n, "buffer", actor, kind, rectangle, entry
        )
        for n, actor, kind, rectangle in zip(names, actors, kinds, rectangles)
    )
    return projection, accesses, {"buffer": SimpleNamespace(scope=scope)}


def dense_reference(projection, accesses, buffers, access_precedes=None):
    """Frozen original all-pairs/read-version semantics, for small tests only."""
    precedes = _event_reachability(projection)
    writes = {"write", "read_write", "atomic"}
    private = {"fragment", "scalar_state", "local", "register"}
    reads, unresolved = [], []

    def ordered(a, b):
        return precedes(a.instance_id, b.instance_id) or (
            access_precedes is not None and access_precedes(a, b)
        )

    def same(a, b):
        return a.buffer_id == b.buffer_id and (
            buffers[a.buffer_id].scope not in private
            or a.actor_id == b.actor_id
            or "actor:generic" in {a.actor_id, b.actor_id}
        )

    for read in (
        a for a in accesses if a.access_kind in {"read", "read_write", "atomic"}
    ):
        candidates = [
            w
            for w in accesses
            if w.access_kind in writes
            and w.instance_id != read.instance_id
            and same(w, read)
            and _overlap(w, read)
            and ordered(w, read)
        ]
        covering = [w for w in candidates if _covers(w, read)]
        latest = [
            w
            for w in candidates
            if not any(
                w.instance_id != other.instance_id
                and _covers(other, w)
                and ordered(w, other)
                for other in candidates
            )
        ]
        if not covering and not read.entry_version:
            unresolved.append(
                f"read_version_unresolved:{read.instance_id}:{read.access_id}"
            )
        versions = {w.instance_id for w in latest}
        if not covering:
            versions.add("external_entry" if read.entry_version else "unresolved")
        reads.append((read.instance_id, read.access_id, tuple(sorted(versions))))
    for i, a in enumerate(accesses):
        for b in accesses[i + 1 :]:
            if a.instance_id == b.instance_id or not same(a, b) or not _overlap(a, b):
                continue
            if a.access_kind not in writes and b.access_kind not in writes:
                continue
            if not (ordered(a, b) or ordered(b, a)):
                unresolved.append(
                    f"unordered_access_conflict:{a.instance_id}:{a.access_id}:{b.instance_id}:{b.access_id}"
                )
    return tuple(reads), tuple(sorted(set(unresolved)))


@pytest.mark.parametrize("seed", range(20))
def test_frontier_matches_dense_read_versions_across_kinds_and_private_domains(seed):
    rng = random.Random(seed)
    args = fixture(
        tuple(rng.choice(("read", "write", "read_write", "atomic")) for _ in range(24)),
        scope="local" if seed % 2 else "shared",
        actors=tuple(rng.choice(("a", "b")) for _ in range(24)),
        rectangles=tuple(
            ((value, value + 1),) for value in (rng.randrange(3) for _ in range(24))
        ),
        entry=seed % 3 == 0,
    )
    result = prove_access_frontier(*args)
    assert result.applicable, result
    assert (result.read_versions, result.unresolved) == dense_reference(*args)


@pytest.mark.parametrize(
    "indices, widths",
    [
        (("zero", "zero"), (4, 4)),
        (("zero", "one", "zero"), (1, 1, 1)),
        (("zero", "zero", "zero"), (4, 4, 4)),
    ],
)
def test_matches_existing_source_data_proof(indices, widths):
    _, source, sync, projection = data_fixture(indices, widths=widths)
    dense = prove_source_pipeline_data(source, sync, projection, ())
    result = prove_access_frontier(
        projection,
        dense.accesses,
        {b.id: b for b in source.bundle.semantic.buffers},
    )
    assert result.applicable
    assert result.read_versions == dense.read_versions
    assert result.unresolved == dense.unresolved


def test_partial_overwrite_requests_fallback_without_losing_dense_version_semantics():
    _, source, sync, projection = data_fixture(
        ("zero", "one", "zero"), widths=(4, 1, 4)
    )
    dense = prove_source_pipeline_data(source, sync, projection, ())
    assert dense.read_versions[-1][2] == ("0", "1")
    result = prove_access_frontier(
        projection,
        dense.accesses,
        {b.id: b for b in source.bundle.semantic.buffers},
    )
    assert not result.applicable
    assert result.reason == "non_equal_overlapping_rectangles"
    assert not result.read_versions


@pytest.mark.parametrize(
    "kinds", [("write", "write"), ("write", "read"), ("read", "write")]
)
def test_issue_order_is_not_completion_and_returns_a_real_conflict(kinds):
    projection, accesses, buffers = fixture(kinds, entry=True)
    projection = replace(
        projection, edges=(replace(projection.edges[0], source_endpoint="start"),)
    )
    result = prove_access_frontier(projection, accesses, buffers)
    _, dense_conflicts = dense_reference(projection, accesses, buffers)
    assert not result.applicable
    assert any(w in dense_conflicts for w in result.unresolved)


def test_read_write_excludes_its_own_write_and_checks_both_neighbors():
    projection, accesses, buffers = fixture(("write", "read_write", "write"))
    duplicate = replace(accesses[1], access_id="extra-write", access_kind="write")
    accesses = (*accesses[:2], duplicate, accesses[2])
    result = prove_access_frontier(projection, accesses, buffers)
    assert result.applicable
    assert result.read_versions == (("i1", "access:i1", ("i0",)),)
    for index in (0, 1):
        edges = list(projection.edges)
        edges[index] = replace(edges[index], source_endpoint="start")
        broken = prove_access_frontier(
            replace(projection, edges=tuple(edges)), accesses, buffers
        )
        assert not broken.applicable
        assert broken.unresolved


def test_read_only_entry_and_same_instance_write_do_not_create_a_version():
    args = fixture(("read",) * 4, scope="global", entry=True)
    result = prove_access_frontier(*args)
    assert result.applicable
    assert all(row[2] == ("external_entry",) for row in result.read_versions)
    assert dict(result.statistics)["reachability_queries"] == 0
    args = fixture(("read_write",), scope="global", entry=True)
    result = prove_access_frontier(*args)
    assert result.read_versions == (("i0", "access:i0", ("external_entry",)),)
    args = fixture(("write", "read"), scope="global", entry=True)
    assert prove_access_frontier(*args).read_versions[0][2] == ("i0",)


def test_private_actors_are_distinct_but_generic_with_one_actor_is_one_domain():
    projection, accesses, buffers = fixture(
        ("write", "read"), scope="local", actors=("a", "b")
    )
    result = prove_access_frontier(projection, accesses, buffers)
    assert result.applicable
    assert result.read_versions[0][2] == ("unresolved",)
    accesses = (replace(accesses[0], actor_id="actor:generic"), accesses[1])
    result = prove_access_frontier(projection, accesses, buffers)
    assert result.applicable
    assert (result.read_versions, result.unresolved) == dense_reference(
        projection, accesses, buffers
    )
    assert result.read_versions[0][2] == ("i0",)


def test_generic_aliases_across_multiple_concrete_actors_require_fallback():
    args = fixture(
        ("write", "read", "read"), scope="local", actors=("actor:generic", "a", "b")
    )
    result = prove_access_frontier(*args)
    assert not result.applicable
    assert result.reason == "generic_private_actor_mixed_domain"


@pytest.mark.parametrize(
    "kinds", [("write", "read"), ("read", "write"), ("read_write", "read_write")]
)
def test_single_concrete_actor_generic_accesses_match_original_dense_semantics(kinds):
    args = fixture(kinds, scope="scalar_state", actors=("a", "actor:generic"))
    result = prove_access_frontier(*args)
    assert result.applicable
    assert (result.read_versions, result.unresolved) == dense_reference(*args)


def test_disjoint_multidimensional_tiles_need_no_rectangle_pair_enumeration():
    rectangles = tuple(
        ((row, row + 1), (col, col + 1)) for row in range(20) for col in range(20)
    )
    result = prove_access_frontier(
        *fixture(("write",) * len(rectangles), rectangles=rectangles),
        max_rectangle_pairs=0,
    )
    assert result.applicable
    assert dict(result.statistics)["rectangle_pairs"] == 0


def test_unseparable_disjoint_geometry_uses_bounded_explicit_fallback():
    rectangles = (
        ((0, 3), (0, 1)),
        ((2, 3), (1, 3)),
        ((0, 2), (2, 3)),
        ((0, 1), (1, 2)),
    )
    args = fixture(("write",) * 4, rectangles=rectangles)
    limited = prove_access_frontier(*args, max_rectangle_pairs=0)
    assert not limited.applicable
    assert limited.reason == "access_rectangle_comparison_budget"
    assert prove_access_frontier(*args, max_rectangle_pairs=3).applicable


def test_endpoint_graph_rejects_cycles_and_unknown_endpoints():
    projection, _, _ = fixture(("write", "read"))
    with pytest.raises(ValueError, match="cyclic"):
        EndpointReachability(
            replace(
                projection,
                edges=(
                    *projection.edges,
                    PipelineInstanceEdge("i1", "done", "i0", "bad", ()),
                ),
            )
        )
    with pytest.raises(ValueError, match="unknown"):
        EndpointReachability(
            replace(
                projection,
                edges=(replace(projection.edges[0], source_endpoint="invalid"),),
            )
        )


def test_query_cache_is_bounded_and_visit_budget_is_explicit():
    projection, accesses, buffers = fixture(("write",) * 30)
    reach = EndpointReachability(projection, max_cached_queries=3)
    dense = _event_reachability(projection)
    for i in range(30):
        for j in range(30):
            assert reach.precedes(f"i{i}", f"i{j}") == dense(f"i{i}", f"i{j}")
    assert len(reach.cache) == reach.cache_peak == 3
    result = prove_access_frontier(projection, accesses, buffers, max_query_visits=0)
    assert not result.applicable
    assert result.reason == "endpoint_reachability_visit_budget"


def test_large_repeated_frontier_checks_linear_neighbor_count():
    count = 5000
    args = fixture(tuple("write" if i % 2 == 0 else "read" for i in range(count)))
    result = prove_access_frontier(*args, max_cached_queries=32)
    assert result.applicable
    statistics = dict(result.statistics)
    assert statistics["reachability_queries"] < 2 * count
    assert statistics["reachability_visits"] < 3 * count
    assert statistics["cache_peak"] <= 32
    assert statistics["rectangle_pairs"] == 0


def ordered_access_fixture():
    projection, accesses, buffers = fixture(("read_write",) * 4, entry=True)
    projection = replace(
        projection,
        edges=tuple(
            replace(edge, source_endpoint="start") for edge in projection.edges
        ),
    )
    accesses = tuple(replace(access, access_id="acc") for access in accesses)
    reach = EndpointReachability(projection)

    def access_precedes(a, b):
        return (
            a.access_id == b.access_id == "acc"
            and a.buffer_id == b.buffer_id
            and a.actor_id == b.actor_id
            and a.intervals == b.intervals
            and reach.issue_precedes(a.instance_id, b.instance_id)
        )

    return projection, accesses, buffers, reach, access_precedes


def test_access_specific_order_preserves_versions_without_global_completion_edges():
    projection, accesses, buffers, reach, ordered = ordered_access_fixture()
    assert reach.issue_precedes("i0", "i1")
    assert not reach.precedes("i0", "i1")
    original_edges = projection.edges
    result = prove_access_frontier(
        projection,
        accesses,
        buffers,
        reachability=reach,
        access_precedes=ordered,
    )
    assert result.applicable
    assert (result.read_versions, result.unresolved) == dense_reference(
        projection,
        accesses,
        buffers,
        access_precedes=ordered,
    )
    assert result.read_versions[0][2] == ("external_entry",)
    assert result.read_versions[-1][2] == ("i2",)
    assert projection.edges is original_edges
    assert not reach.precedes("i0", "i1")
    assert dict(result.statistics)["access_order_checks"] > 0
    assert dict(result.statistics)["cache_hits"] > 0


@pytest.mark.parametrize("extra_instance", [0, 1])
def test_same_instance_other_write_does_not_inherit_ordered_access_relation(
    extra_instance,
):
    projection, accesses, buffers, reach, ordered = ordered_access_fixture()
    other = replace(accesses[extra_instance], access_id="ordinary", access_kind="write")
    accesses = (*accesses, other)
    result = prove_access_frontier(
        projection,
        accesses,
        buffers,
        reachability=reach,
        access_precedes=ordered,
    )
    assert not result.applicable
    assert any("ordinary" in witness for witness in result.unresolved)
    _, dense_conflicts = dense_reference(
        projection, accesses, buffers, access_precedes=ordered
    )
    assert dense_conflicts


def test_same_instance_other_read_does_not_inherit_ordered_access_relation():
    projection, accesses, buffers, reach, ordered = ordered_access_fixture()
    other = replace(accesses[1], access_id="ordinary", access_kind="read")
    result = prove_access_frontier(
        projection,
        (*accesses, other),
        buffers,
        reachability=reach,
        access_precedes=ordered,
    )
    assert not result.applicable
    assert result.reason == "unordered_read_frontier"
    assert any("ordinary" in witness for witness in result.unresolved)


def test_access_order_is_only_supplemental_and_has_an_explicit_check_budget():
    projection, accesses, buffers = fixture(("write", "read"))
    assert prove_access_frontier(
        projection,
        accesses,
        buffers,
        access_precedes=lambda a, b: False,
    ).applicable
    projection, accesses, buffers, reach, ordered = ordered_access_fixture()
    result = prove_access_frontier(
        projection,
        accesses,
        buffers,
        reachability=reach,
        access_precedes=ordered,
        max_access_order_checks=0,
    )
    assert not result.applicable
    assert result.reason == "access_order_check_budget"


def test_shared_endpoint_index_checks_exact_projection_identity():
    projection, accesses, buffers = fixture(("write", "read"))
    reach = EndpointReachability(projection)
    with pytest.raises(ValueError, match="projection identity"):
        prove_access_frontier(
            replace(projection), accesses, buffers, reachability=reach
        )


def test_issue_topological_rank_alone_is_not_a_reachability_proof():
    projection, _, _ = fixture(("write", "write"))
    reach = EndpointReachability(replace(projection, edges=()))
    assert reach.rank[("i0", "start")] < reach.rank[("i1", "start")]
    assert not reach.issue_precedes("i0", "i1")
