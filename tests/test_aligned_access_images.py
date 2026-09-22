"""Fused axes are exact joint images, not independent bounding boxes."""

from dataclasses import replace
from itertools import product

import pytest

from tests.test_source_pipeline_contracts import data_fixture
from tilesight_for_tilelang.contracts import content_digest
from tilesight_for_tilelang.model.graph.pipeline_data import prove_source_pipeline_data
from tilesight_for_tilelang.model.queries.access_images import aligned_divmod_rectangle
from tilesight_for_tilelang.model.values.resolver import WorkloadValueResolver


def fused_fixture(start=0, extent=2048, divisor=128, offset=0):
    f, source, sync, projection = data_fixture(("i", "i"), axis_kind="parallel")
    f.axes[0] = replace(f.axes[0], extent=extent,
                        source=replace(f.source, details={"axis_min": start}))
    # Two distinct expression IDs refer to the same lexical axis identity.
    f.expr("j", "var:other_display_name", details={"bound_axis_fact_id": "axis"})
    f.expr("n", "intimm", literal=divisor)
    f.expr("offset", "intimm", literal=offset)
    f.expr("quotient", "floordiv", ("i", "n"))
    f.expr("row", "add", ("offset", "quotient"))
    f.expr("column", "floormod", ("j", "n"))
    f.accesses[:] = [replace(a, index_root_ids=("row", "column"),
                            region_shape=(1, 1)) for a in f.accesses]
    return f, source, sync, projection


def refresh(f, source, sync, projection):
    source.bundle.semantic = f.semantic()
    digest = content_digest(source.bundle.semantic)
    sync = replace(sync, semantic_digest=digest)
    projection = replace(projection, semantic_digest=digest,
                         synchronization_digest=content_digest(sync))
    return source, sync, projection


def image(f, *, domain=None, scope="dynamic_shared", bindings=None):
    query = WorkloadValueResolver(f.semantic()).at_axis_values(bindings or {})
    return aligned_divmod_rectangle(f.accesses[0], f.operations[0], query, domain, scope)


@pytest.mark.parametrize("start,extent,n,offset", [
    (0, 2048, 128, 0), (256, 256, 128, 16), (0, 10_000_000, 128, 0),
    (4, 12, 4, -3), (0, 8, 1, 0),
])
def test_aligned_image_and_existing_data_proof(start, extent, n, offset, monkeypatch):
    f, source, sync, projection = fused_fixture(start, extent, n, offset)
    expected = ((start // n + offset, (start + extent) // n + offset), (0, n))
    assert image(f) == expected
    # The large image must not enumerate the axis or raise the old budget.
    def no_enumeration(*args):
        raise AssertionError("aligned proof must be analytic")
    monkeypatch.setattr("tilesight_for_tilelang.model.graph.pipeline_data.product", no_enumeration)
    source, sync, projection = refresh(f, source, sync, projection)
    proof = prove_source_pipeline_data(source, sync, projection, ())
    assert proof.status == "complete", proof.unresolved
    assert all(a.intervals == expected for a in proof.accesses)
    # Geometry does not create synchronization: issue alone is still invalid.
    unordered = replace(projection, edges=tuple(replace(e, source_endpoint="start") for e in projection.edges))
    proof = prove_source_pipeline_data(source, sync, unordered, ())
    assert proof.status == "incomplete"
    assert any("unordered_access_conflict" in u for u in proof.unresolved)


@pytest.mark.parametrize("n,start_row,rows", product(range(1, 6), range(3), range(1, 4)))
def test_small_images_match_independent_enumeration(n, start_row, rows):
    start, extent = start_row * n, rows * n
    f, *_ = fused_fixture(start, extent, n, 7)
    intervals = image(f)
    assert set(product(*(range(a, b) for a, b in intervals))) == {
        (x // n + 7, x % n) for x in range(start, start + extent)
    }


@pytest.mark.parametrize("start,extent,n", [(1, 8, 4), (0, 7, 4), (-4, 8, 4), (0, 8, -4)])
def test_non_aligned_or_negative_domain_is_not_a_rectangle(start, extent, n):
    f, *_ = fused_fixture(start, extent, n)
    assert image(f) is None


def test_duplicate_names_do_not_merge_distinct_axes():
    f, *_ = fused_fixture()
    f.axes.append(replace(f.axes[0], id="another_axis"))
    f.expressions[:] = [replace(e, source=replace(e.source, details={"bound_axis_fact_id": "another_axis"}))
                        if e.id == "j" else e for e in f.expressions]
    assert image(f) is None


@pytest.mark.parametrize("replacement,args", [("truncdiv", ("i", "n")), ("mul", ("i", "n")), ("cast", ("i",))])
def test_unsupported_algebra_is_not_accepted(replacement, args):
    f, *_ = fused_fixture()
    f.expressions[:] = [replace(e, opcode=replacement, operand_ids=args) if e.id == "quotient" else e for e in f.expressions]
    assert image(f) is None


def test_correlated_third_dimension_and_unknown_mask_are_not_dropped():
    f, *_ = fused_fixture()
    f.accesses[0] = replace(f.accesses[0], index_root_ids=("row", "column", "i"), region_shape=(1, 1, 1))
    assert image(f) is None
    f.accesses[0] = replace(f.accesses[0], index_root_ids=("row", "column"), region_shape=(1, 1), predicate_expr_id="mask")
    f.expr("mask", "lt", ("i", "n"))
    assert image(f) is None


def test_fixed_dimensions_and_bound_time_axis_are_preserved():
    f, *_ = fused_fixture()
    f.axes.append(replace(f.axes[0], id="time", kind="serial", extent=8))
    f.expr("time_ref", "var:time", details={"bound_axis_fact_id": "time"})
    f.expr("time_offset", "mul", ("time_ref", "n"))
    f.expressions[:] = [replace(e, operand_ids=("quotient", "time_offset")) if e.id == "row" else e for e in f.expressions]
    f.accesses[0] = replace(f.accesses[0], index_root_ids=("one", "row", "column"), region_shape=(1, 1, 1))
    assert image(f, bindings={"time": 2}) == ((1, 2), (256, 272), (0, 128))
    assert image(f) is None


def test_bound_representative_thread_does_not_make_a_fixed_dimension():
    f, *_ = fused_fixture()
    f.axes.append(replace(f.axes[0], id="thread", kind="thread_binding", extent=128, binding_tag="threadIdx.x"))
    f.expr("thread_ref", "var:thread", details={"bound_axis_fact_id": "thread"})
    f.accesses[0] = replace(f.accesses[0], index_root_ids=("row", "column", "thread_ref"), region_shape=(1, 1, 1))
    assert image(f, bindings={"thread": 0}) is None


@pytest.mark.parametrize("scope", ["local", "register"])
def test_private_images_keep_existing_proof(scope):
    f, *_ = fused_fixture()
    assert image(f, scope=scope) is None


def test_integer_overflow_is_not_ignored():
    f, *_ = fused_fixture(offset=2**31 - 1)
    assert image(f) is None


@pytest.mark.parametrize("offset", [-7, 0, 8128])
def test_exact_subtract_translation_matches_enumeration(offset):
    f, *_ = fused_fixture(start=8, extent=24, divisor=8, offset=offset)
    f.expressions[:] = [replace(e, opcode="sub", operand_ids=("quotient", "offset"))
                        if e.id == "row" else e for e in f.expressions]
    assert set(product(*(range(a, b) for a, b in image(f)))) == {
        (x // 8 - offset, x % 8) for x in range(8, 32)}


def test_reversed_subtract_is_outside_translation_rule():
    f, *_ = fused_fixture()
    f.expressions[:] = [replace(e, opcode="sub") if e.id == "row" else e for e in f.expressions]
    assert image(f) is None


def test_overflowing_offset_cannot_be_cancelled_by_final_subtract():
    f, *_ = fused_fixture(extent=128, divisor=128, offset=2**31 - 1)
    f.expr("large", "intimm", literal=2**30)
    f.expr("overflow", "mul", ("large", "two"))
    f.expr("cancelled", "sub", ("row", "overflow"))
    f.accesses[0] = replace(f.accesses[0], index_root_ids=("cancelled", "column"))
    assert image(f) is None


def test_fragment_logical_rectangle_does_not_share_versions_between_actors():
    f, source, sync, projection = fused_fixture()
    f.buffers[0] = replace(f.buffers[0], scope="fragment")
    assert image(f, scope="fragment") == ((0, 16), (0, 128))
    source, sync, projection = refresh(f, source, sync, projection)
    assert prove_source_pipeline_data(source, sync, projection, ()).status == "complete"
    other_actor = replace(projection, instances=(projection.instances[0],
                          replace(projection.instances[1], actor_id="other")))
    proof = prove_source_pipeline_data(source, sync, other_actor, ())
    assert proof.status == "incomplete"
    assert any("read_version_unresolved" in u for u in proof.unresolved)


@pytest.mark.parametrize("root", ["row", "column"])
@pytest.mark.parametrize("n,rows", [(1, 4), (4, 3), (128, 64)])
def test_one_component_is_exact_projection_not_access_count(root, n, rows):
    f, source, sync, projection = fused_fixture(extent=n*rows, divisor=n)
    f.accesses[:] = [replace(a, index_root_ids=("one", root), region_shape=(1, 1))
                    for a in f.accesses]
    original_operations = tuple(f.operations)
    expected = {(1, x//n if root == "row" else x%n) for x in range(n*rows)}
    assert set(product(*(range(a, b) for a, b in image(f)))) == expected
    source, sync, projection = refresh(f, source, sync, projection)
    assert prove_source_pipeline_data(source, sync, projection, ()).status == "complete"
    assert source.bundle.semantic.operations == original_operations
    assert source.bundle.semantic.axes[0].extent == n*rows


def test_large_single_component_uses_analytic_image(monkeypatch):
    f, source, sync, projection = fused_fixture(extent=1_048_576)
    f.accesses[:] = [replace(a, index_root_ids=("one", "quotient"), region_shape=(1, 1))
                    for a in f.accesses]
    monkeypatch.setattr("tilesight_for_tilelang.model.graph.pipeline_data.product",
                        lambda *a: pytest.fail("large projection must not enumerate"))
    source, sync, projection = refresh(f, source, sync, projection)
    assert prove_source_pipeline_data(source, sync, projection, ()).status == "complete"


@pytest.mark.parametrize("root", ["row", "column"])
def test_duplicate_components_are_not_cartesian(root):
    f, *_ = fused_fixture()
    f.accesses[0] = replace(f.accesses[0], index_root_ids=(root, root))
    assert image(f) is None
