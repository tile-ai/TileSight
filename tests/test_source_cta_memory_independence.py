"""Source CTA placement proof: real addresses, bounded enumeration, fail closed."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from tests.test_workload_values import fixture
from tilesight_for_tilelang.contracts.schema.semantic import SemanticAxisFact
from tilesight_for_tilelang.model.graph.cta_memory_independence import prove_cta_memory_independence


def make_source(*, extent=4, width=4, stride=4, offset=0, loops=0):
    f = fixture()
    f.buffers[0] = replace(f.buffers[0], shape=(100000,), role="output")
    axis_source = replace(f.source, details={"axis_min": 0})
    f.axes.append(SemanticAxisFact("bx", "bx", axis_source, f.occurrence, "display_only", extent, "block_binding", binding_tag="blockIdx.x"))
    f.expr("block", "var:any_name", details={"bound_axis_fact_id": "bx"})
    f.expr("stride", "literal", literal=stride)
    f.expr("base", "mul", ("block", "stride"))
    f.expr("offset", "literal", literal=offset)
    f.expr("address", "add", ("base", "offset"))
    f.memory("store", f.region("store"), "write", "address")
    f.accesses[-1] = replace(f.accesses[-1], region_shape=(width,))
    if loops:
        f.axes.append(SemanticAxisFact("inner", "inner", axis_source, f.occurrence, "ignored", loops, "serial"))
        f.accesses[-1] = replace(f.accesses[-1], enclosing_axis_ids=("inner",))
    semantic = f.semantic()
    semantic = replace(semantic, launch=replace(semantic.launch, grid=(extent, 1, 1), block=(1, 1, 1), cluster=None))
    source = SimpleNamespace(bundle=SimpleNamespace(semantic=semantic))
    coordinates = tuple((("bx", i),) for i in range(extent))
    return f, source, coordinates


def prove(source, coordinates, **kwargs):
    return prove_cta_memory_independence(source, cta_coordinates=coordinates, **kwargs)


def update(source, **kwargs):
    return SimpleNamespace(bundle=SimpleNamespace(semantic=replace(source.bundle.semantic, **kwargs)))


def test_disjoint_tiles_skip_address_irrelevant_inner_iterations():
    _, source, coords = make_source(loops=100000)
    proof = prove(source, coords)
    assert proof.status == "complete", proof.reason
    assert proof.access_projection_counts == (("store", "op:store", 4),)
    assert dict(proof.statistics)["projection_points"] == 4
    assert dict(proof.statistics)["rectangle_pair_checks"] == 0
    assert {"store", "op:store", "bx", "address"} <= set(proof.evidence_ids)
    assert "not runtime pointer non-aliasing" in proof.scope
    assert proof.to_payload()["schema"] == "source-cta-memory-independence/v1"


@pytest.mark.parametrize("coordinates", [(), ((("bx", 0),),), ((("bx", 0),),) * 4])
def test_representative_only_missing_or_duplicate_domain_is_rejected(coordinates):
    _, source, _ = make_source()
    assert prove(source, coordinates).reason == "cta_memory_incomplete_explicit_domain"


def test_equal_cross_cta_write_conflict():
    _, source, coords = make_source(stride=0)
    assert "equal_rectangle_conflict" in prove(source, coords).reason


def test_partial_overlap_is_not_mistaken_for_disjoint():
    _, source, coords = make_source(stride=3)
    assert "overlapping_rectangles" in prove(source, coords).reason


def test_cross_cta_read_write_conflict_and_unrelated_readonly_buffer():
    f, source, coords = make_source()
    f.memory("read", f.region("read"), "read", "offset")
    semantic = f.semantic()
    source = update(source, regions=semantic.regions, expressions=semantic.expressions,
                    accesses=semantic.accesses, operations=semantic.operations)
    assert prove(source, coords).status == "unresolved"
    accesses = tuple(replace(a, buffer_id="readonly") if a.id == "read" else a for a in semantic.accesses)
    source = update(source, buffers=(*semantic.buffers, replace(semantic.buffers[0], id="readonly", role="input")), accesses=accesses)
    assert prove(source, coords).status == "complete"


@pytest.mark.parametrize("kind", ["atomic", "unknown"])
def test_atomic_or_unknown_effect_never_gets_independence(kind):
    _, source, coords = make_source()
    source = update(source, accesses=(replace(source.bundle.semantic.accesses[0], access_kind=kind),))
    assert prove(source, coords).reason == "cta_memory_atomic_or_unknown_access"


def test_cluster_unknown_index_and_budget_refuse_proof():
    f, source, coords = make_source()
    assert prove(update(source, launch=replace(source.bundle.semantic.launch, cluster=(2, 1, 1))), coords).reason == "cta_memory_cluster_unsupported"
    f.expr("absent", "var:unbound_runtime_value")
    accesses = (replace(source.bundle.semantic.accesses[0], index_root_ids=("absent",)),)
    assert prove(update(source, expressions=tuple(f.expressions), accesses=accesses), coords).status == "unresolved"
    assert prove(source, coords, max_projection_points=3).reason == "cta_memory_domain_budget"


def test_predicate_relevant_serial_axis_is_enumerated_and_false_tail_skipped():
    f, source, coords = make_source(extent=2, width=1, stride=3, loops=3)
    f.expr("iteration", "var:irrelevant_name", details={"bound_axis_fact_id": "inner"})
    f.expr("index", "add", ("base", "iteration"))
    f.expr("limit", "literal", literal=5)
    f.expr("enabled", "lt", ("index", "limit"))
    access = replace(f.accesses[0], index_root_ids=("index",), predicate_expr_id="enabled")
    source = update(source, expressions=tuple(f.expressions), accesses=(access,))
    proof = prove(source, coords)
    assert proof.status == "complete", proof.reason
    assert proof.access_projection_counts[0][2] == 5
    assert dict(proof.statistics)["projection_points"] == 6


def test_out_of_bounds_and_unknown_buffer_extent_refuse_proof():
    _, source, coords = make_source(offset=-1)
    assert "out_of_bounds" in prove(source, coords).reason
    source = update(source, buffers=(replace(source.bundle.semantic.buffers[0], shape=("runtime",)),))
    assert "unknown_or_out_of_bounds" in prove(source, coords).reason


def test_full_actor_address_image_not_first_lane_only():
    f, source, coords = make_source(width=1, stride=3)
    f.axes.append(SemanticAxisFact("tx", "tx", replace(f.source, details={"axis_min": 0}), f.occurrence, "lane", 4, "thread_binding", binding_tag="threadIdx.x"))
    f.expr("lane", "var:lane", details={"bound_axis_fact_id": "tx"})
    f.expr("lane_address", "add", ("address", "lane"))
    source = update(source, axes=tuple(f.axes), expressions=tuple(f.expressions),
                    accesses=(replace(f.accesses[0], index_root_ids=("lane_address",)),))
    # CTA first lanes are disjoint; their actual four-lane images overlap.
    assert "overlapping_rectangles" in prove(source, coords).reason
    f.expr("two", "literal", literal=2)
    f.expr("active_lane", "lt", ("lane", "two"))
    source = update(source, expressions=tuple(f.expressions),
                    accesses=(replace(source.bundle.semantic.accesses[0], predicate_expr_id="active_lane"),))
    assert prove(source, coords).status == "complete"


def test_matching_same_cta_read_and_write_are_allowed():
    f, source, coords = make_source(width=1)
    f.memory("read", f.region("read"), "read", "address")
    semantic = f.semantic()
    source = update(source, regions=semantic.regions, expressions=semantic.expressions,
                    accesses=semantic.accesses, operations=semantic.operations)
    assert prove(source, coords).status == "complete"


def test_two_dimensional_regular_tiles_have_no_pairwise_scan():
    f, source, coords = make_source(extent=1024, width=1, stride=1)
    f.expr("columns", "literal", literal=32)
    f.expr("row", "floordiv", ("block", "columns"))
    f.expr("column", "floormod", ("block", "columns"))
    source = update(source, expressions=tuple(f.expressions),
                    buffers=(replace(f.buffers[0], shape=(32, 32)),),
                    accesses=(replace(f.accesses[0], index_root_ids=("row", "column"), region_shape=(1, 1)),))
    proof = prove(source, coords)
    assert proof.status == "complete", proof.reason
    assert dict(proof.statistics)["unique_rectangles"] == 1024
    assert dict(proof.statistics)["rectangle_pair_checks"] == 0


def test_incomplete_source_and_same_size_wrong_grid_rejected():
    _, source, coords = make_source()
    assert prove(update(source, coverage_state="partial"), coords).reason == "cta_memory_incomplete_source_coverage"
    assert prove(update(source, launch=replace(source.bundle.semantic.launch, grid=(1, 4, 1))), coords).reason == "cta_memory_launch_dimension_mismatch"
