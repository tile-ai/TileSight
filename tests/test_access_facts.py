"""Operation-local physical accesses, coverage proofs and execution domains."""

from dataclasses import replace

import pytest

from conftest import needs_tilelang, needs_tilesight, example_profile
from tilesight_for_tilelang.errors import Refusal
from tilesight_for_tilelang.semantics.accesses import full_element_coverage, require_full_region, access_payload
from tilesight_for_tilelang.semantics.context import ExpressionContext
from tilesight_for_tilelang.semantics.contracts import SourceBuffer, AccessFact, ParticipationDomain, SourceRef
from tilesight_for_tilelang.semantics.provenance import semantic_nodes


@needs_tilelang
def test_shared_digit_image_preserves_broadcast_and_correlations():
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.accesses import linear_footprint
    t, w = fixture()
    i, j, bx = (t.Var(name, "int32") for name in ("i", "j", "bx"))
    for var, extent in ((i, 256), (j, 4), (bx, 8)):
        w.env.bind_range(var, tvm.ir.Range.from_min_extent(0, extent))
    assert linear_footprint([bx * 4 + i // 64], (32,), [(i, 256, "parallel")], w.env) == 4
    pair = (bx * 256 + i) * 4 + j
    assert linear_footprint([pair // 32, pair % 32 + 32], (256, 64),
                            [(i, 256, "parallel"), (j, 4, "parallel")], w.env) == 1024
    k = t.Var("k", "int32")
    w.env.bind_range(k, tvm.ir.Range.from_min_extent(0, 8))
    assert linear_footprint([k // 2, k % 4], (4, 4), [(k, 8, "parallel")], w.env) == 8
    assert linear_footprint([k // 3], (3,), [(k, 8, "parallel")], w.env) is None
    q = t.Var("q", "int32")
    w.env.bind_range(q, tvm.ir.Range.from_min_extent(0, 12))
    assert linear_footprint([q // 3, q % 4], (4, 4), [(q, 12, "parallel")], w.env) is None


@needs_tilelang
def test_digit_read_keeps_source_domain_and_repeated_write_is_rejected():
    from tilesight_for_tilelang.semantics.structure import extract_structure
    t, w = fixture()
    i = t.Var("i", "int32")
    a, b = t.decl_buffer((4,), "float32", name="a"), t.decl_buffer((256,), "float32", name="b")
    out = []
    w._parallel(extract_structure(t.For(i, 0, 256, t.ForKind.PARALLEL,
                t.BufferStore(b, t.BufferLoad(a, [i // 64]), [i]))), None, out)
    access = out[0][1].accesses[0]
    assert access.executed_elements == 256 and access.footprint_elements == 4
    assert access.participation.logical_lanes == (("i", 256, "parallel"),)
    assert access.normalized_expressions[0].same_as(access.index_expressions[0]) or str(access.normalized_expressions[0]) == str(i // 64)
    from tilesight_for_tilelang.semantics.accesses import validate_program_accesses
    validate_program_accesses([op for _, op in out])
    projected = next(a for _, op in out for a in op.accesses if a.projection is not None)
    assert projected.projection.source_access is access
    assert projected.executed_elements == 256 and projected.footprint_elements == 4
    assert out[0][1].accesses[1].executed_elements == 4
    t, w = fixture()
    with pytest.raises(Refusal, match="ACCESS_REGION_UNSUPPORTED"):
        w._parallel(extract_structure(t.For(i, 0, 256, t.ForKind.PARALLEL,
                    t.BufferStore(a, t.FloatImm("float32", 1), [i // 64]))), None, [])


@needs_tilelang
def test_on_chip_correlated_broadcast_is_full_not_partial():
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.structure import extract_structure
    t, w = fixture()
    r, c = t.Var("r", "int32"), t.Var("c", "int32")
    for var in (r, c):
        w.env.bind_range(var, tvm.ir.Range.from_min_extent(0, 64))
    lanes = [(r, 64, "parallel"), (c, 64, "parallel")]
    assert full_element_coverage([r, c // 2], (64, 32), lanes, w.env, allow_repeated=True)
    assert not full_element_coverage([r, c // 2], (64, 32), lanes, w.env)
    assert not full_element_coverage([r, c // 4], (64, 32), lanes, w.env, allow_repeated=True)
    angle = t.decl_buffer((64, 32), "float32", name="angle", scope="local.fragment")
    pe = t.decl_buffer((64, 64), "float32", name="pe", scope="local.fragment")
    out = []
    statement = t.For(r, 0, 64, t.ForKind.PARALLEL,
                t.For(c, 0, 64, t.ForKind.PARALLEL, t.BufferStore(pe, t.BufferLoad(angle, [r, c // 2]), [r, c])))
    w._parallel(extract_structure(statement), None, out)
    read = next(a for _, op in out for a in op.accesses if a.mode == "read")
    assert read.executed_elements == 4096 and read.footprint_elements == 2048
    assert read.participation.logical_lanes == (("r", 64, "parallel"), ("c", 64, "parallel"))


@needs_tilelang
def test_reduction_write_execution_uses_output_domain_not_reduction_lanes():
    from tilelang import tvm
    t, w = fixture()
    i, j = t.Var("i", "int32"), t.Var("j", "int32")
    for var, extent in ((i, 8), (j, 4)):
        w.env.bind_range(var, tvm.ir.Range.from_min_extent(0, extent))
    target = t.decl_buffer((8,), "float32", name="target", scope="local.fragment")
    logical = w._buf(target)
    access = w._element_access(target, logical.name, "write", [i],
                               [(i, 8, "parallel"), (j, 4, "parallel")], None, logical,
                               proof_lanes=[(i, 8, "parallel")])
    assert access.executed_elements == access.footprint_elements == 8
    assert access.participation.logical_lanes == (("i", 8, "parallel"),)


def test_storage_and_value_identity_are_distinct_and_serializable():
    storage = SourceBuffer("buffer:a", "shared", "fp32", (8,), ("1",), "16")
    fact = AccessFact(storage, "a", "read", ("i",), ("i",), (1,), ParticipationDomain(),
                      "full", "contiguous_address_coverage", 8, 8, (SourceRef(("root",)),))
    newer = replace(fact, value="a__v1", mode="write")
    assert newer.storage is fact.storage and newer.indices == fact.indices
    payload = access_payload(newer)
    assert payload["storage_id"] == "buffer:a" and payload["value"] == "a__v1"
    assert payload["element_offset"] == "16" and payload["sources"] == ["stmt:root"]


def fixture():
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.analyze import _Walker
    t = tvm.tirx
    w = _Walker.__new__(_Walker)
    w.tirx, w.env = t, ExpressionContext({})
    w.thread_var, w.thread_extent, w.thread_select = None, 32, None
    w.loop_stack, w.loop_vars, w.loop_extents, w.grid = [], {}, {}, []
    w.data_vars, w.counter, w.bufs, w.notes = set(), 0, {}, []
    w.names, w.tensors, w.stage_kind = {}, {}, {}
    w.views, w.whole, w.splits, w.split_vars, w.lane_origin = {}, set(), {}, {}, {}
    w._source = SourceRef(("root",))
    return t, w


@needs_tilelang
def test_full_coverage_uses_addresses_not_lane_count():
    from tilelang import tvm
    t, w = fixture()
    i, j = t.Var("i", "int32"), t.Var("j", "int32")
    w.env.bind_range(i, tvm.ir.Range.from_min_extent(0, 8))
    w.env.bind_range(j, tvm.ir.Range.from_min_extent(0, 2))
    assert full_element_coverage([i], (8,), [(i, 8, "parallel")], w.env)
    assert not full_element_coverage([t.IntImm("int32", 0)], (8,), [(i, 8, "parallel")], w.env)
    assert not full_element_coverage([i], (8,), [(i, 8, "parallel"), (j, 2, "parallel")], w.env)
    assert full_element_coverage([i], (8,), [(i, 8, "parallel"), (j, 2, "parallel")], w.env, allow_repeated=True)
    assert full_element_coverage([i // 4, i % 4], (2, 4), [(i, 8, "parallel")], w.env)
    assert not full_element_coverage([i // 4 + 1, i % 4 - 4], (2, 4), [(i, 8, "parallel")], w.env)


@needs_tilelang
def test_on_chip_regions_require_complete_single_slots():
    from tilesight_for_tilelang.semantics.analyze import _Region
    t, w = fixture()
    buffer = t.decl_buffer((8,), "float32", name="a", scope="shared")
    assert w._on_chip(_Region(buffer, (0,), (8,)), "full")[0].shape == (8,)
    for start, extent in ((0, 4), (1, 8)):
        with pytest.raises(Refusal, match="ACCESS_REGION_UNSUPPORTED"):
            w._on_chip(_Region(buffer, (start,), (extent,)), "partial")
    with pytest.raises(Refusal, match="ACCESS_REGION_UNSUPPORTED"):
        require_full_region((0, 0), (2, 8), (2, 8), w.env, stage=True)
    assert require_full_region((1, 0), (1, 8), (2, 8), w.env, stage=True) == "single_slot_full_region"


@needs_tilelang
@pytest.mark.parametrize("begin,extent,offset,modulo", [
    (0, 2, 0, True), (0, 2, 0, False), (1, 2, -1, False),
    (-1, 2, 1, False), (0, 64, 1, True),
])
def test_ring_slot_recognition_survives_finite_range_simplification(begin, extent, offset, modulo):
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.analyze import _Region
    t, w = fixture()
    k = t.Var("k", "int32")
    w.env.bind_range(k, tvm.ir.Range.from_min_extent(begin, extent))
    w.loop_stack = [k]
    buffer = t.decl_buffer((2, 8), "float32", name="ring", scope="shared")
    w.stage_kind[w._name(buffer)] = "ring"
    index = (k+offset) % 2 if modulo else k+offset
    for write in (False, True):
        _, ring = w._on_chip(_Region(buffer, (index, 0), (1, 8)), "ring", write=write)
        assert ring == ("write" if write else "read", offset % 2)


@needs_tilelang
@pytest.mark.parametrize("case", ["upper", "negative", "unknown", "coefficient",
                                 "outer", "same_name", "multiple"])
def test_affine_slot_recognition_does_not_invent_modulo(case):
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.analyze import _Region
    t, w = fixture()
    outer, k, other = (t.Var("k", "int32") for _ in range(3))
    w.loop_stack = [outer, k]
    if case != "unknown":
        w.env.bind_range(k, tvm.ir.Range.from_min_extent(0, 3 if case == "upper" else 2))
    for var in (outer, other):
        w.env.bind_range(var, tvm.ir.Range.from_min_extent(0, 2))
    buffer = t.decl_buffer((4 if case in ("coefficient", "multiple") else 2, 8),
                          "float32", name="ring", scope="shared")
    w.stage_kind[w._name(buffer)] = "ring"
    index = {"upper": k, "negative": k-1, "unknown": k, "coefficient": 2*k,
             "outer": outer, "same_name": other, "multiple": k+outer}[case]
    expected = "ACCESS_REGION_UNSUPPORTED" if case in ("upper", "negative", "unknown") else "RING_INDEX_UNSUPPORTED"
    with pytest.raises(Refusal, match=expected):
        w._on_chip(_Region(buffer, (index, 0), (1, 8)), "ring")


@needs_tilelang
def test_singleton_ring_time_coordinates_do_not_reinterpret_literal_slots():
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.analyze import _Region
    from tilesight_for_tilelang.semantics.structure import extract_structure
    t, w = fixture()
    k, alias = t.Var("k", "int32"), t.Var("slot", "int32")
    w.loop_stack = [k]
    w.loop_sites = [(extract_structure(t.For(k, 1, 1, t.ForKind.SERIAL, t.Evaluate(0))), 1)]
    w.env.bind_range(k, tvm.ir.Range.from_min_extent(1, 1))
    w.env.temporal_vars.add(k)
    w.env.bind_value(alias, (k-1) % 2)
    buffer = t.decl_buffer((2, 8), "float32", name="ring", scope="shared")
    w.stage_kind[w._name(buffer)] = "ring"
    bindings = dict(w.env.vmap)
    for expr, expected in ((k % 2, ("read", 0)), ((k-1) % 2, ("read", 1)),
                           (t.IntImm("int32", 0), None), (alias, ("read", 1))):
        physical = w.env.subst(expr)
        _, ring = w._on_chip(_Region(buffer, (expr, t.IntImm("int32", 0)), (1, 8)), "ring")
        assert ring == expected
        assert tvm.ir.structural_equal(w.env.subst(expr), physical)
        assert w.env.vmap.keys() == bindings.keys()
        assert all(tvm.ir.structural_equal(w.env.vmap[v], value) for v, value in bindings.items())
    assert int(w.env.subst(k == 1).value) == 1


@needs_tilelang
def test_storage_identity_is_data_not_display_name_and_strides_are_not_dropped():
    t, w = fixture()
    a, b = (t.decl_buffer((8,), "float32", name="same") for _ in range(2))
    first, second = w._declared_tensor(a), w._declared_tensor(b)
    assert first.name != second.name and first.origin.storage_id != second.origin.storage_id
    strided = t.decl_buffer((2, 4), "float32", strides=(8, 1), name="strided")
    with pytest.raises(Refusal, match="ACCESS_LAYOUT_UNSUPPORTED"):
        w._check_storage_layout(strided)
    shifted = t.decl_buffer((8,), "float32", data=a.data, elem_offset=4, name="shifted")
    with pytest.raises(Refusal, match="ACCESS_ALIAS_UNSUPPORTED"):
        w._declared_tensor(shifted)


@needs_tilelang
def test_mask_does_not_create_a_global_old_value_read():
    from tilesight_for_tilelang.semantics.structure import extract_structure
    t, w = fixture()
    i = t.Var("i", "int32")
    a = t.decl_buffer((8,), "float32", name="a")
    store = t.BufferStore(a, t.FloatImm("float32", 1), [i])
    tree = extract_structure(t.For(i, 0, 8, t.ForKind.PARALLEL, t.IfThenElse(i < 4, store, None)))
    stores = []
    w._flatten(tree, None, [], stores)
    assert len(stores) == 1 and isinstance(stores[0].value, t.FloatImm)
    assert stores[0].predicate is not None
    with pytest.raises(Refusal, match="TARGET_ACCESS_PREDICATE_UNSUPPORTED"):
        w._parallel(tree, None, [])


@needs_tilelang
def test_global_update_separates_load_compute_store_accesses():
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.structure import extract_structure
    t, w = fixture()
    i = t.Var("i", "int32")
    a, b = (t.decl_buffer((8,), "float32", name=name) for name in ("a", "b"))
    statement = t.For(i, 0, 8, t.ForKind.PARALLEL, t.BufferStore(b, t.BufferLoad(a, [i]) + 1, [i]))
    output = []
    w._parallel(extract_structure(statement), None, output)
    load, compute, store = [op for _, op in output]
    assert [op.kind for _, op in output] == ["load", "elementwise", "store"]
    assert [(a.mode, a.storage.synthetic) for a in load.accesses] == [("read", False), ("write", True)]
    assert all(a.storage.synthetic for a in compute.accesses)
    assert [(a.mode, a.storage.synthetic) for a in store.accesses] == [("read", True), ("write", False)]
    assert load.accesses[0].executed_elements == 8
    assert load.accesses[0].participation.logical_lanes == (("i", 8, "parallel"),)
    assert load.accesses[0].participation.physical_threads == (0, 32)


@needs_tilelang
def test_two_global_views_in_one_expression_have_distinct_live_values():
    from tilesight_for_tilelang.semantics.structure import extract_structure
    t, w = fixture()
    i = t.Var("i", "int32")
    a, b = t.decl_buffer((16,), "float32", name="a"), t.decl_buffer((8,), "float32", name="b")
    value = t.BufferLoad(a, [i]) + t.BufferLoad(a, [i + 8])
    output = []
    w._parallel(extract_structure(t.For(i, 0, 8, t.ForKind.PARALLEL, t.BufferStore(b, value, [i]))), None, output)
    first, second, compute, _store = [op for _, op in output]
    assert first.dst != second.dst and compute.inputs == (first.dst, second.dst)
    assert first.accesses[0].storage.storage_id == second.accesses[0].storage.storage_id
    assert first.accesses[0].normalized_indices != second.accesses[0].normalized_indices


@needs_tilelang
def test_partial_write_and_unmasked_excess_lanes_are_not_complete_tiles():
    from tilesight_for_tilelang.semantics.structure import extract_structure
    t, w = fixture()
    i = t.Var("i", "int32")
    target = t.decl_buffer((8,), "float32", name="partial", scope="local.fragment")
    with pytest.raises(Refusal, match="ACCESS_REGION_UNSUPPORTED"):
        w._parallel(extract_structure(t.For(i, 0, 4, t.ForKind.PARALLEL,
                    t.BufferStore(target, t.FloatImm("float32", 1), [i]))), None, [])
    target = t.decl_buffer((7,), "float32", name="tail")
    with pytest.raises(Refusal, match="TARGET_ACCESS_PREDICATE_UNSUPPORTED"):
        w._parallel(extract_structure(t.For(i, 0, 8, t.ForKind.PARALLEL,
                    t.BufferStore(target, t.FloatImm("float32", 1), [i]))), None, [])


@needs_tilelang
def test_full_contiguous_reshape_keeps_two_real_storage_operands():
    from tilelang import tvm
    t, w = fixture()
    a = t.decl_buffer((2, 4), "float32", name="a", scope="shared")
    b = t.decl_buffer((8,), "float32", name="b", scope="local.fragment")
    def region(buffer):
        return t.call_intrin("handle", tvm.ir.Op.get("tl.tileop.region"),
                            t.BufferLoad(buffer, [0] * len(buffer.shape)), 1, *buffer.shape)
    call = t.call_intrin("handle", tvm.ir.Op.get("tl.tileop.copy"), region(a), region(b))
    output = []
    w._copy(call, "tl.tileop.copy", None, output)
    op = output[0][1]
    assert op.kind == "move" and [access.extents for access in op.accesses] == [(2, 4), (8,)]
    assert not any(access.storage.synthetic for access in op.accesses)


@needs_tilelang
@pytest.mark.parametrize("case", ["cancel_oob", "unit_oob", "tail", "diagonal", "correlated"])
def test_global_projection_cannot_invent_a_rectangular_footprint(case):
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.structure import extract_structure
    t, w = fixture()
    i, bx = t.Var("i", "int32"), t.Var("bx", "int32")
    choices = {"cancel_oob": ((2, 4), [i // 4 + 1, i % 4 - 4]),
               "unit_oob": ((1, 8), [1, i]), "tail": ((9,), [bx * 8 + i]),
               "diagonal": ((8, 8), [i, i]), "correlated": ((4, 4), [i // 2, i % 4])}
    shape, indices = choices[case]
    w.grid = [(bx, "bx", 2)]
    w.env.bind_range(bx, tvm.ir.Range.from_min_extent(0, 2))
    a, b = t.decl_buffer(shape, "float32", name="a"), t.decl_buffer((8,), "float32", name="b")
    statement = t.For(i, 0, 8, t.ForKind.PARALLEL, t.BufferStore(b, t.BufferLoad(a, indices), [i]))
    with pytest.raises(Refusal, match="ACCESS_REGION_UNSUPPORTED|TARGET_ACCESS_PREDICATE_UNSUPPORTED"):
        w._parallel(extract_structure(statement), None, [])


@needs_tilelang
def test_every_load_declaration_is_checked_before_duplicate_elimination():
    from tilesight_for_tilelang.semantics.structure import extract_structure
    t, w = fixture()
    i = t.Var("i", "int32")
    a = t.decl_buffer((8,), "float32", name="a")
    alias = t.decl_buffer((8,), "float32", data=a.data, strides=(2,), name="alias")
    b = t.decl_buffer((8,), "float32", name="b")
    value = t.BufferLoad(a, [i]) + t.BufferLoad(alias, [i])
    with pytest.raises(Refusal, match="ACCESS_LAYOUT_UNSUPPORTED"):
        w._parallel(extract_structure(t.For(i, 0, 8, t.ForKind.PARALLEL, t.BufferStore(b, value, [i]))), None, [])


@needs_tilelang
def test_synthetic_storage_never_reuses_source_storage_in_either_order():
    t, w = fixture()
    real = t.decl_buffer((8,), "float32", scope="shared", name="a__reg")
    original = w._buf(real)
    hidden = w._hidden("a__reg", (8,), "float32")
    assert original.name != hidden.name and not original.origin.synthetic and hidden.origin.synthetic
    second_hidden = w._hidden("later", (8,), "float32")
    later = w._buf(t.decl_buffer((8,), "float32", scope="shared", name="later"))
    assert later.name != second_hidden.name and later.origin.data is not None
    assert w._hidden("a__reg", (8,), "float32") is hidden


@needs_tilelang
def test_private_lane_scalar_requires_a_single_valid_element():
    from tilesight_for_tilelang.semantics.contracts import Buf
    t, w = fixture()
    logical = Buf("value", "register", (8,), "fp32")
    for shape, index in (((2,), 1), ((1,), 1)):
        buffer = t.decl_buffer(shape, "float32", scope="local.var")
        with pytest.raises(Refusal, match="ACCESS_REGION_UNSUPPORTED"):
            w._element_access(buffer, "value", "write", [t.IntImm("int32", index)], [], None, logical)


@needs_tilelang
def test_original_and_resolved_index_objects_survive_lexical_binding():
    from tilesight_for_tilelang.semantics.structure import extract_structure
    t, w = fixture()
    i, j = t.Var("i", "int32"), t.Var("j", "int32")
    a, b = (t.decl_buffer((8,), "float32", name=name) for name in ("a", "b"))
    body = t.SeqStmt([t.Bind(j, i), t.BufferStore(b, t.BufferLoad(a, [j]), [j])])
    output = []
    w._parallel(extract_structure(t.For(i, 0, 8, t.ForKind.PARALLEL, body)), None, output)
    load, _compute, store = [op for _, op in output]
    for access in (load.accesses[0], store.accesses[-1]):
        assert access.indices == ("j",) and access.normalized_indices == ("i",)
        assert access.index_expressions[0].same_as(j) and access.normalized_expressions[0].same_as(i)
        assert access.participation.lane_bindings[0][0].same_as(i)


@needs_tilelang
def test_private_lane_cache_rejects_changed_participation():
    from tilesight_for_tilelang.semantics.structure import extract_structure
    t, w = fixture()
    i, j = t.Var("i", "int32"), t.Var("j", "int32")
    value = t.decl_buffer((1,), "float32", name="scalar", scope="local.var")
    first = t.For(i, 0, 8, t.ForKind.PARALLEL, t.BufferStore(value, t.FloatImm("float32", 1), [0]))
    second = t.For(j, 0, 4, t.ForKind.PARALLEL, t.BufferStore(value, t.FloatImm("float32", 2), [0]))
    w._parallel(extract_structure(first), None, [])
    with pytest.raises(Refusal, match="ACCESS_PARTICIPATION_UNSUPPORTED"):
        w._parallel(extract_structure(second), None, [])


@needs_tilelang
@pytest.mark.parametrize("form", ["load", "store", "branch"])
def test_proved_guard_is_retained_not_discarded(form):
    from tilesight_for_tilelang.semantics.structure import extract_structure
    t, w = fixture()
    i = t.Var("i", "int32")
    a, b = (t.decl_buffer((8,), "float32", name=name) for name in ("a", "b"))
    load = t.BufferLoad(a, [i], predicate=i < 8) if form == "load" else t.BufferLoad(a, [i])
    store = t.BufferStore(b, load, [i], predicate=i < 8) if form == "store" else t.BufferStore(b, load, [i])
    body = t.IfThenElse(i < 8, store, None) if form == "branch" else store
    output = []
    w._parallel(extract_structure(t.For(i, 0, 8, t.ForKind.PARALLEL, body)), None, output)
    access = output[-1][1].accesses[-1] if form == "store" else output[0][1].accesses[0]
    assert access.predicate == "i < 8"
    assert access.predicate_expressions and bool(access.predicate_expressions[0])
    assert access.participation.guard_facts


@needs_tilelang
def test_implicit_and_explicit_dense_strides_share_an_access_identity():
    from tilesight_for_tilelang.semantics.structure import extract_structure
    t, w = fixture()
    i = t.Var("i", "int32")
    a = t.decl_buffer((8,), "float32", name="a")
    alias = t.decl_buffer((8,), "float32", data=a.data, strides=(1,), name="alias")
    b = t.decl_buffer((8,), "float32", name="b")
    value = t.BufferLoad(a, [i]) + t.BufferLoad(alias, [i])
    output = []
    w._parallel(extract_structure(t.For(i, 0, 8, t.ForKind.PARALLEL, t.BufferStore(b, value, [i]))), None, output)
    assert [op.kind for _, op in output] == ["load", "elementwise", "store"]
    assert len(output[1][1].inputs) == 1


@needs_tilesight
@pytest.mark.parametrize("name", ["gemm", "gemm_pipelined", "gqa", "gelu", "sum"])
def test_examples_have_operation_local_access_facts(name):
    from tilesight_for_tilelang.semantics.contracts import Op
    profile = example_profile(name)
    assert profile.status == "complete"
    for op in semantic_nodes(profile.program.items):
        if not isinstance(op, Op) or op.kind == "barrier":
            continue
        assert op.accesses, op.name
        assert all(access.sources and access.proof for access in op.accesses), op.name
