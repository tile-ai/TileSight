"""Exact shared-view strips retain holes, event identity and completion rules."""

from dataclasses import replace
from itertools import product

import pytest

from tests.test_pipeline_access_frontier import fixture as frontier_fixture
from tests.test_source_pipeline_contracts import data_fixture
from tilesight_for_tilelang.contracts import content_digest
from tilesight_for_tilelang.contracts.schema.semantic import ControlFact, VariableDefinitionFact
from tilesight_for_tilelang.contracts.source.access import access_rectangles
from tilesight_for_tilelang.model.graph.access_frontier import prove_access_frontier
from tilesight_for_tilelang.model.graph.copy_groups import CopyGroups
from tilesight_for_tilelang.model.graph.ordered_async import OrderedAsyncAccessIndex
from tilesight_for_tilelang.model.graph.pipeline_data import (
    _access_rectangles, _covers, _overlap, prove_source_pipeline_data,
)
from tilesight_for_tilelang.model.queries.access_images import sparse_strip_rectangles
from tilesight_for_tilelang.model.values.resolver import WorkloadValueResolver
from tilesight_for_tilelang.model.values.finite_state import FiniteScalarState


def fixture():
    f, source, sync, projection = data_fixture(("stride", "stride"))
    f.axes[0] = replace(f.axes[0], extent=128)
    f.axes.extend(replace(f.axes[0], id=a, kind="serial", extent=n, binding_tag=None)
                  for a, n in (("bk", 5), ("k", 8)))
    f.expr("bk", "var:bk", details={"bound_axis_fact_id": "bk"})
    f.expr("k", "var:k", details={"bound_axis_fact_id": "k"})
    f.expr("four", "intimm", literal=4)
    f.expr("eight", "intimm", literal=8)
    f.expr("slot", "floormod", ("bk", "four"))
    f.expr("lane_base", "mul", ("i", "eight"))
    f.expr("index", "add", ("lane_base", "k"))
    f.accesses[:] = [replace(a, index_root_ids=("slot", "zero", "index"), region_shape=(1, 1, 1))
                    for a in f.accesses]
    f.buffers[0] = replace(f.buffers[0], shape=(4, 1, 1024))
    domain = replace(sync.actor_domains[0], participating_coordinates=tuple((i,) for i in range(128)))
    return f, domain


def image(f, domain, *, bindings=None, scope="dynamic_shared"):
    query = WorkloadValueResolver(f.semantic()).at_axis_values(
        {"axis": 0, "bk": 2, "k": 3} if bindings is None else bindings)
    return sparse_strip_rectangles(f.accesses[0], f.operations[0], query, domain, scope)


def elements(pieces):
    return {point for piece in pieces for point in product(*(range(a, b) for a, b in piece))}


def test_full_actor_not_representative_and_time_instances_stay_separate():
    f, domain = fixture()
    original = content_digest(f.semantic())
    pieces = image(f, domain)
    assert len(pieces) == 128
    assert elements(pieces) == {(2, 0, 8*t + 3) for t in range(128)}
    other = image(f, domain, bindings={"axis": 0, "bk": 3, "k": 4})
    assert elements(other) == {(3, 0, 8*t + 4) for t in range(128)}
    assert not elements(other) & elements(pieces)
    assert content_digest(f.semantic()) == original


def test_irregular_actor_subset_and_overlapping_widths():
    f, domain = fixture()
    domain = replace(domain, participating_coordinates=((0,), (2,), (3,)))
    assert elements(image(f, domain)) == {(2, 0, t*8+3) for t in (0, 2, 3)}
    f.accesses[0] = replace(f.accesses[0], region_shape=(1, 1, 9))
    pieces = image(f, domain)
    assert len(pieces) == 2
    assert elements(pieces) == {(2, 0, x) for t in (0, 2, 3) for x in range(t*8+3, t*8+12)}


@pytest.mark.parametrize("width,offset,shape", [(2, 7, (4, 1, 1024)), (1, -1, (4, 1, 1024)),
                                               (1, 3, (2, 1, 1024))])
def test_full_piece_width_and_all_view_dimensions_are_in_bounds(width, offset, shape):
    f, domain = fixture()
    f.accesses[0] = replace(f.accesses[0], region_shape=(1, 1, width))
    f.buffers[0] = replace(f.buffers[0], shape=shape)
    if offset < 0:
        f.expr("negative_index", "sub", ("index", "one"))
        f.accesses[0] = replace(f.accesses[0], index_root_ids=("slot", "zero", "negative_index"))
        offset = 0
    with pytest.raises(ValueError, match="out_of_bounds"):
        image(f, domain, bindings={"axis": 0, "bk": 2, "k": offset})


def test_last_element_is_in_bounds_and_unknown_extent_is_not_unbounded():
    f, domain = fixture()
    assert image(f, domain, bindings={"axis": 0, "bk": 2, "k": 7})[-1][-1] == (1023, 1024)
    f.buffers[0] = replace(f.buffers[0], shape=(4, 1, "unknown"))
    with pytest.raises(ValueError, match="bounds_unknown"):
        image(f, domain)


@pytest.mark.parametrize("scope", ["global", "local", "register", "fragment"])
def test_sparse_scope_is_narrow(scope):
    f, domain = fixture()
    with pytest.raises(ValueError, match="scope_unsupported"):
        image(f, domain, scope=scope)


@pytest.mark.parametrize("points", [(), ((128,),), ((0, 1),)])
def test_invalid_or_empty_actor_domain(points):
    f, domain = fixture()
    with pytest.raises(ValueError, match="actor_"):
        image(f, replace(domain, participating_coordinates=points))


def test_missing_thread_domain_and_unbound_temporal_coordinate():
    f, domain = fixture()
    with pytest.raises(ValueError, match="actor_domain_missing"):
        image(f, None)
    with pytest.raises(ValueError, match="unbound_temporal"):
        image(f, domain, bindings={"axis": 0, "bk": 2})


def test_two_varying_dimensions_are_not_projected_independently():
    f, domain = fixture()
    f.buffers[0] = replace(f.buffers[0], shape=(128, 1, 1024))
    f.accesses[0] = replace(f.accesses[0], index_root_ids=("i", "zero", "index"))
    with pytest.raises(ValueError, match="single_varying_dimension"):
        image(f, domain)


@pytest.mark.parametrize("kind", ["partial", "unknown", "guard_axis_budget", "overflow"])
def test_guards_and_intermediate_types_do_not_disappear(kind):
    f, domain = fixture()
    if kind == "partial":
        f.expr("mask", "lt", ("i", "eight"))
    elif kind == "unknown":
        f.expr("mask", "var:unknown")
    elif kind == "guard_axis_budget":
        f.axes.append(replace(f.axes[0], id="space", kind="parallel", extent=64, binding_tag=None))
        f.expr("space", "var:s", details={"bound_axis_fact_id": "space"})
        f.expr("bound", "intimm", literal=64)
        f.expr("mask", "lt", ("space", "bound"))
    else:
        f.expr("large", "intimm", literal=2**30)
        f.expr("overflow", "mul", ("large", "four"))
        f.expr("cancelled", "sub", ("overflow", "overflow"))
        f.expr("mask", "eq", ("cancelled", "zero"))
    f.accesses[0] = replace(f.accesses[0], predicate_expr_id="mask")
    with pytest.raises(ValueError, match="guard_|unknown_or_overflow|enumeration_limit"):
        image(f, domain)


def test_address_intermediate_overflow_even_when_cancelled():
    f, domain = fixture()
    f.expr("large", "intimm", literal=2**30)
    f.expr("overflow", "mul", ("large", "four"))
    f.expr("cancel", "sub", ("overflow", "overflow"))
    f.expr("address", "add", ("index", "cancel"))
    f.accesses[0] = replace(f.accesses[0], index_root_ids=("slot", "zero", "address"))
    with pytest.raises(ValueError, match="unknown_or_overflow"):
        image(f, domain)


def test_enclosing_branch_is_checked_for_all_lanes():
    f, domain = fixture()
    f.expr("mask", "lt", ("i", "eight"))
    branch = ControlFact("branch", "branch", f.source, f.occurrence,
        "conditional_branch", "root", condition_expr_id="mask", true_region_id=f.operations[0].region_id)
    semantic = replace(f.semantic(), controls=(branch,))
    query = WorkloadValueResolver(semantic).at_axis_values({"axis": 0, "bk": 2, "k": 3})
    with pytest.raises(ValueError, match="guard_not_uniformly_active"):
        sparse_strip_rectangles(f.accesses[0], f.operations[0], query, domain, "shared")


def test_definition_uses_saved_instance_value_not_current_initializer():
    f, domain = fixture()
    f.region("bind")
    binding = replace(f.operations[0], id="binding", region_id="bind", access_ids=())
    f.operations.append(binding)
    f.definitions.append(VariableDefinitionFact("saved", "saved", f.source, f.occurrence,
        "saved_name", "bind", "k", binding.id, binding.region_id, None))
    f.expr("saved_ref", "var:saved_name", ("k",), definition="saved")
    f.expressions[:] = [replace(e, operand_ids=("lane_base", "saved_ref")) if e.id == "index" else e
                        for e in f.expressions]
    query = WorkloadValueResolver(f.semantic())
    state = FiniteScalarState(query, domain.actor_id, domain.axis_ids, domain.participating_coordinates)
    state.apply(binding, {"k": 3, "bk": 2, "axis": 0})
    at = query.at_axis_values({"k": 7, "bk": 2, "axis": 0}).with_finite_state(state.view())
    pieces = sparse_strip_rectangles(f.accesses[0], f.operations[0], at, domain, "shared")
    assert elements(pieces) == {(2, 0, 8*t+3) for t in range(128)}


def test_data_proof_keeps_original_accesses_and_no_work_or_edges(monkeypatch):
    f, source, sync, projection = data_fixture(("stride", "stride"))
    original = content_digest((f.semantic(), projection))
    proof = prove_source_pipeline_data(source, sync, projection, ())
    assert proof.status == "complete", proof.unresolved
    assert len(proof.accesses) == 2
    assert [a.access_id for a in proof.accesses] == ["0", "1"]
    assert all(len(a.interval_pieces) == 4 for a in proof.accesses)
    assert proof.read_versions == (("1", "1", ("0",)),)
    assert content_digest((f.semantic(), projection)) == original
    # Sparse conflicts must not enter the old rectangle fallback.
    def forbidden(*args):
        raise AssertionError("sparse dense fallback")
    monkeypatch.setattr("tilesight_for_tilelang.model.graph.pipeline_data._prove_dense_access_pairs", forbidden)
    unordered = replace(projection, edges=())
    proof = prove_source_pipeline_data(source, sync, unordered, ())
    assert proof.status == "incomplete"
    assert any("access_frontier_unsupported" in u for u in proof.unresolved)


def strip_access(access, *intervals):
    return replace(access, intervals=(), interval_pieces=tuple((i,) for i in intervals))


def test_multiple_writers_cover_pieces_but_a_missing_piece_is_unresolved():
    projection, accesses, buffers = frontier_fixture(("write", "write", "read"),
        rectangles=(((0, 1),), ((2, 3),), ((0, 3),)))
    read = strip_access(accesses[2], (0, 1), (2, 3))
    result = prove_access_frontier(projection, (*accesses[:2], read), buffers)
    assert result.applicable and not result.unresolved
    assert result.read_versions == (("i2", "access:i2", ("i0", "i1")),)
    missing = prove_access_frontier(projection, (accesses[0], read), buffers)
    assert missing.applicable and any("read_version_unresolved" in u for u in missing.unresolved)


def test_partial_overwrite_and_original_callback_identity():
    projection, accesses, buffers = frontier_fixture(("write", "write", "read"),
        rectangles=(((0, 3),), ((2, 3),), ((0, 3),)))
    read = strip_access(accesses[2], (0, 1), (2, 3))
    originals = (*accesses[:2], read)
    calls = []
    def order(before, after):
        assert any(before is a for a in originals) and any(after is a for a in originals)
        calls.append((before, after))
        return True
    no_edges = replace(projection, edges=())
    result = prove_access_frontier(no_edges, originals, buffers, access_precedes=order)
    assert result.applicable and not result.unresolved and calls
    assert result.read_versions == (("i2", "access:i2", ("i0", "i1")),)


@pytest.mark.parametrize("budget", [dict(max_partition_cells=1), dict(max_partition_memberships=2)])
def test_sparse_budgets_count_real_pieces(budget):
    projection, accesses, buffers = frontier_fixture(("write", "read"))
    accesses = tuple(strip_access(a, (0, 1), (2, 3)) for a in accesses)
    result = prove_access_frontier(projection, accesses, buffers, **budget)
    assert not result.applicable and "budget" in result.reason


def test_read_only_sparse_budget_and_private_contract_rejected():
    projection, accesses, buffers = frontier_fixture(("read",), entry=True)
    sparse = strip_access(accesses[0], (0, 1), (2, 3))
    result = prove_access_frontier(projection, (sparse,), buffers, max_partition_cells=1)
    assert not result.applicable and "budget" in result.reason
    buffers["buffer"].scope = "local"
    assert prove_access_frontier(projection, (sparse,), buffers).reason == "sparse_access_scope_unsupported"


def test_one_copy_token_for_many_pieces_and_publication_required():
    groups = CopyGroups()
    destinations = (("S", ((0, 1),)), ("S", ((8, 9),)))
    groups.issue("one_completion", destinations)
    groups.commit()
    groups.check_accesses((("S", ((1, 8),)),))
    with pytest.raises(ValueError, match="publication"):
        groups.check_accesses((destinations[1],))
    assert groups.wait(0) == ("one_completion",)
    with pytest.raises(ValueError, match="publication"):
        groups.check_accesses((destinations[0],))
    groups.publish()
    groups.check_accesses(destinations)


def test_sparse_contract_not_legacy_scalar_or_ordered_async():
    _, accesses, _ = frontier_fixture(("write", "read"))
    sparse = strip_access(accesses[0], (0, 1), (2, 3))
    scalar = replace(accesses[0], intervals=())
    assert access_rectangles(scalar) == ((),)
    assert content_digest(sparse) != content_digest(scalar)
    assert not OrderedAsyncAccessIndex(()).precedes(sparse, accesses[1])
    for predicate in (_covers, _overlap):
        with pytest.raises(ValueError, match="requires_frontier"):
            predicate(sparse, accesses[1])
    for pieces in [(((0, 1),),), (((0, 2),), ((2, 3),)), (((-1, 0),), ((2, 3),))]:
        with pytest.raises(ValueError):
            replace(scalar, interval_pieces=pieces)


def test_shared_query_retains_single_rectangle_fast_path():
    f, source, sync, projection = data_fixture(("i", "i"))
    query = WorkloadValueResolver(f.semantic()).at_axis_values({"axis": 0})
    assert _access_rectangles(f.accesses[0], f.operations[0], query, sync.actor_domains[0], {}, "shared") == (((0, 4),),)
