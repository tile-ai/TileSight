"""Selected access facts reach mapped operands without enlarging their image."""
from collections import OrderedDict
from dataclasses import replace

import pytest

from conftest import needs_tilelang, needs_tilesight
from test_access_facts import fixture
from test_vocabulary_adapter import collect, nodes, forbid_old_visitor
from tilesight_for_tilelang.errors import Refusal
from tilesight_for_tilelang.semantics.accesses import validate_program_accesses, require_mapped_read
from tilesight_for_tilelang.semantics.target import mapped_input_descriptor

pytestmark = needs_tilelang


def selected_fixture(*, row_first=None, same_name=False, broadcast_shape=False, unit_axis=None):
    from tilelang import tvm
    t, w = fixture()
    forbid_old_visitor(w)
    i, j, k = (t.Var(n, "int32") for n in ("i", "j", "k"))
    w.env.bind_range(k, tvm.ir.Range.from_min_extent(3, 5))
    shape = (8, 4) if broadcast_shape else (8,) if row_first is not None else (8, 16)
    if unit_axis is not None:
        shape = (1, 8) if unit_axis == 0 else (8, 1)
    s = t.decl_buffer(shape, "float32", name="s", scope="shared")
    y = t.decl_buffer((8, 4), "float32", name="y", scope="local.fragment")
    if broadcast_shape:
        value = t.BufferLoad(s, [i, 0]) + t.FloatImm("float32", 1)
    elif row_first is not None:
        full_indices = [i] if unit_axis is None else [0, i] if unit_axis == 0 else [i, 0]
        full, selected = t.BufferLoad(s, full_indices), t.BufferLoad(s, [0] * len(shape))
        value = full + selected if row_first else selected + full
    else:
        other = t.decl_buffer(shape, "float32", name="s", scope="shared") if same_name else s
        value = t.BufferLoad(s, [i, k]) + t.BufferLoad(other, [i, k + 1])
    statement = t.For(i, 0, 8, t.ForKind.PARALLEL,
                     t.For(j, 0, 4, t.ForKind.PARALLEL, t.BufferStore(y, value, [i, j])))
    _, source = collect(w, statement)
    operations = [source.originals[source.products[id(p)]] for n in nodes(source.root) for p in n.products]
    return t, w, source, operations


def test_selected_symbolic_reads_keep_distinct_maps_and_counts():
    _, w, source, operations = selected_fixture()
    op, = operations
    reads = [a for a in op.accesses if a.mode == "read"]
    assert len(reads) == 2 and len(op.inputs) == 1
    assert op.mapped_inputs == op.inputs and not op.row_inputs
    for read in reads:
        assert read.coverage == "selected"
        assert read.footprint_elements == 8 and read.executed_elements == 32
        assert read.storage.shape == (8, 16)
        assert read.storage.data is not None and read.sources
        assert "k" in read.normalized_indices[1]
    assert reads[0].normalized_indices != reads[1].normalized_indices
    assert w.bufs[op.inputs[0]].shape == (8, 16)
    validate_program_accesses(operations)
    descriptor = mapped_input_descriptor(op, op.inputs[0])
    assert len(descriptor["accesses"]) == 2
    assert all(a["footprint_elements"] == 8 for a in descriptor["accesses"])


@pytest.mark.parametrize("row_first", [True, False])
def test_selected_map_overrides_row_shortcut_in_both_orders(row_first):
    _, _, _, operations = selected_fixture(row_first=row_first)
    op, = operations
    assert len(op.inputs) == 1 and op.mapped_inputs == op.inputs
    assert not op.row_inputs
    reads = [a for a in op.accesses if a.mode == "read"]
    assert len(reads) == 2
    assert {a.coverage for a in reads} == {"full", "selected"}
    assert {a.footprint_elements for a in reads} == {1, 8}
    validate_program_accesses(operations)


def test_same_named_storages_are_not_merged():
    _, _, _, operations = selected_fixture(same_name=True)
    op, = operations
    reads = [a for a in op.accesses if a.mode == "read"]
    assert len(op.inputs) == len(op.mapped_inputs) == 2
    assert reads[0].storage.storage_id != reads[1].storage.storage_id
    assert not reads[0].storage.data.same_as(reads[1].storage.data)


def test_single_selected_read_is_mapped_even_when_shapes_broadcast():
    _, w, _, operations = selected_fixture(broadcast_shape=True)
    op, = operations
    assert w.bufs[op.inputs[0]].shape == w.bufs[op.output].shape == (8, 4)
    assert op.mapped_inputs == op.inputs and not op.row_inputs
    read, = [a for a in op.accesses if a.mode == "read"]
    assert read.coverage == "selected" and read.footprint_elements == 8
    assert read.executed_elements == 32


@pytest.mark.parametrize("fault", ["write", "rank", "count", "footprint", "private", "lanes"])
def test_selected_export_requires_its_retained_contract(fault):
    _, _, _, operations = selected_fixture()
    read = operations[0].accesses[0]
    if fault == "write": read = replace(read, mode="write")
    if fault == "rank": read = replace(read, normalized_expressions=())
    if fault == "count": read = replace(read, executed_elements=0)
    if fault == "footprint": read = replace(read, footprint_elements=128)
    if fault == "private": read = replace(read, storage=replace(read.storage, scope="local"))
    if fault == "lanes": read = replace(read, participation=replace(read.participation, lane_bindings=()))
    with pytest.raises(Refusal, match="TARGET_ACCESS_PROJECTION_UNSUPPORTED"):
        require_mapped_read(read)


def test_partial_write_does_not_gain_full_initialization():
    from tilelang import tvm
    t, w = fixture()
    i = t.Var("i", "int32")
    w.env.bind_range(i, tvm.ir.Range.from_min_extent(0, 4))
    s = t.decl_buffer((8,), "float32", name="s", scope="shared")
    logical = w._buf(s)
    with pytest.raises(Refusal, match="ACCESS_REGION_UNSUPPORTED"):
        w._element_access(s, logical.name, "write", [i], [(i, 4, "parallel")], None, logical)


@pytest.mark.parametrize("shape,indices", [((1, 8), (0, "i")), ((8, 1), ("i", 0))])
def test_selected_unit_axis_projection_keeps_physical_map(shape, indices):
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.contracts import Op
    t, w = fixture()
    i = t.Var("i", "int32")
    w.env.bind_range(i, tvm.ir.Range.from_min_extent(0, 4))
    s = t.decl_buffer(shape, "float32", name="s", scope="shared")
    logical = w._buf(s)
    coords = [i if c == "i" else t.IntImm("int32", c) for c in indices]
    read = w._element_access(s, logical.name, "read", coords, [(i, 4, "parallel")], None, logical)
    op = Op("elementwise", "use", inputs=(logical.name,), mapped_inputs=(logical.name,), accesses=(read,))
    descriptor = mapped_input_descriptor(op, logical.name, operand_shape=logical.shape)
    payload, = descriptor["accesses"]
    assert payload["storage_shape"] == list(shape)
    assert payload["operand_shape"] == (8,) and payload["operand_indices"] == ("i",)
    assert read.footprint_elements == read.executed_elements == 4
    with pytest.raises(Refusal, match="TARGET_ACCESS_PROJECTION_UNSUPPORTED"):
        mapped_input_descriptor(op, logical.name, operand_shape=(4, 2))
    bad = list(coords)
    bad[shape.index(1)] = t.IntImm("int32", 1)
    with pytest.raises(Refusal, match="TARGET_ACCESS_PREDICATE_UNSUPPORTED"):
        w._element_access(s, logical.name, "read", bad, [(i, 4, "parallel")], None, logical)


def test_all_unit_axes_keep_existing_full_access():
    t, w = fixture()
    s = t.decl_buffer((1, 1), "float32", name="s", scope="shared")
    logical = w._buf(s)
    read = w._element_access(s, logical.name, "read", [t.IntImm("int32", 0)] * 2, [], None, logical)
    assert logical.shape == (1,) and read.coverage == "full"
    assert read.footprint_elements == read.executed_elements == 1


@needs_tilesight
@pytest.mark.parametrize("row_first", [True, False])
@pytest.mark.parametrize("unit_axis", [0, 1])
def test_official_mixed_full_selected_maps_both_project_unit_axes(row_first, unit_axis):
    from tilesight_for_tilelang import backend
    from tilesight_for_tilelang.emit import emit_program
    from tilesight_for_tilelang.semantics.contracts import Program
    _, w, _, operations = selected_fixture(row_first=row_first, unit_axis=unit_axis)
    neutral = Program(OrderedDict(cta=1), 32, {}, w.bufs, operations, (), False,
                      source_events=tuple(w._events().events),
                      source_product_bindings=w._events().bindings(operations))
    emitted = emit_program(neutral, backend.load().sight, residency=1)
    site, = list(emitted.program.op_sites())
    operand, = site.op.spec.operands
    assert operand.access == "affine"
    descriptor = dict(operand.index_map)
    assert descriptor["declared_shape"] == (8,)
    maps = [dict(a) for a in descriptor["accesses"]]
    assert len(maps) == 2 and {m["coverage"] for m in maps} == {"full", "selected"}
    assert {m["operand_indices"] for m in maps} == {("i",), ("0",)}
    assert all(m["operand_shape"] == (8,) for m in maps)
    assert all(m["storage_shape"] == ((1, 8) if unit_axis == 0 else (8, 1)) for m in maps)
    assert {m["footprint_elements"] for m in maps} == {1, 8}


@needs_tilesight
def test_official_program_consumes_selected_operand_without_added_copy():
    from tilesight_for_tilelang import backend
    from tilesight_for_tilelang.emit import emit_program
    from tilesight_for_tilelang.semantics.contracts import Program
    _, w, _, operations = selected_fixture()
    neutral = Program(OrderedDict(cta=1), 32, {}, w.bufs, operations, (), False,
                      source_events=tuple(w._events().events),
                      source_product_bindings=w._events().bindings(operations))
    ts = backend.load()
    emitted = emit_program(neutral, ts.sight, residency=1)
    sites = list(emitted.program.op_sites())
    assert len(sites) == 1  # selection is not an extra move/load
    operand, = sites[0].op.spec.operands
    assert operand.name == operations[0].inputs[0]
    assert operand.access == "affine" and operand.shape == (8, 4)
    mapping = dict(operand.index_map)
    assert mapping["declared_shape"] == (8, 16)
    maps = [dict(access) for access in mapping["accesses"]]
    assert len(maps) == 2
    assert all(m["storage_shape"] == (8, 16) and m["storage_id"] == "buffer:s" for m in maps)
    assert {m["normalized_indices"] for m in maps} == {("i", "k"), ("i", "k + 1")}
    result = backend.analyze(ts, emitted.program, backend.arch(ts))
    assert sum(o.executed_flops for o in result.ops.values()) == 32
    assert result.launch("main").kernel_body_s > 0
