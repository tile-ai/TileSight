"""Block access declarations must not masquerade as host execution."""
import importlib.util

import pytest

pytestmark = pytest.mark.skipif(importlib.util.find_spec("tilelang") is None,
                                reason="requires real CPU TileLang")


@pytest.fixture
def parts():
    from tilelang import tvm
    t = tvm.tirx
    input_buffer = t.decl_buffer((8,), "int32", name="input")
    load = t.BufferLoad(input_buffer, [0])
    region = t.BufferRegion(input_buffer, [tvm.ir.Range.from_min_extent(load, 1)])
    axis = t.IterVar(tvm.ir.Range.from_min_extent(0, 1), t.Var("bx", "int32"),
                     t.IterVar.ThreadIndex, "blockIdx.x")
    launch = t.AttrStmt(axis, "thread_extent", 1, t.Evaluate(0))
    return tvm, t, load, region, launch


@pytest.mark.parametrize("field", ["reads", "writes", "both"])
def test_declarations_do_not_execute_loads(parts, field):
    tvm, t, load, region, launch = parts
    from tilesight_for_tilelang.model.frontend.capture_selection import middle_launch_path
    block = t.SBlock([], [region] if field != "writes" else [],
                     [region] if field != "reads" else [], "root", launch)
    prim = t.PrimFunc([], t.SBlockRealize([], True, block))
    original = tvm.ir.save_json(prim)
    assert middle_launch_path(prim) == "body.stmt[0].stmt[0]"
    assert tvm.ir.save_json(prim) == original


@pytest.mark.parametrize("use", ["bind", "alloc_shape", "alloc_stride", "alloc_offset",
                                 "init", "annotation", "nested_annotation", "iter_domain", "match_source"])
def test_same_expression_in_executed_or_retained_field_is_not_removed(parts, use):
    tvm, t, load, region, launch = parts
    from tilesight_for_tilelang.model.frontend.capture_selection import middle_launch_path
    kw = {}
    body = launch
    if use == "bind":
        body = t.SeqStmt([t.Bind(t.Var("host_value", "int32"), load), launch])
    elif use == "alloc_shape":
        kw["alloc_buffers"] = [t.decl_buffer((load,), "float32")]
    elif use == "alloc_stride":
        kw["alloc_buffers"] = [t.decl_buffer((8,), "float32", strides=[load])]
    elif use == "alloc_offset":
        kw["alloc_buffers"] = [t.decl_buffer((8,), "float32", elem_offset=load)]
    elif use == "init":
        kw["init"] = t.Evaluate(t.call_extern("int32", "side_effect", load))
    elif use == "annotation":
        kw["annotations"] = {"test_value": load}
    elif use == "nested_annotation":
        kw["annotations"] = {"test_value": {"nested": [load]}}
    elif use == "match_source":
        kw["match_buffers"] = [t.MatchBufferRegion(t.decl_buffer((1,), "int32"), region)]
    axes = [t.IterVar(tvm.ir.Range.from_min_extent(0, load), t.Var("i", "int32"),
                      t.IterVar.DataPar, "")] if use == "iter_domain" else []
    block = t.SBlock(axes, [region], [], "root", body, **kw)
    with pytest.raises(ValueError, match="MIDDLE_OUTSIDE_EXECUTION_UNSUPPORTED"):
        middle_launch_path(t.PrimFunc([], block))


@pytest.mark.parametrize("use", ["two_launches", "if", "loop"])
def test_block_declarations_do_not_relax_launch_structure(parts, use):
    tvm, t, _, region, launch = parts
    from tilesight_for_tilelang.model.frontend.capture_selection import middle_launch_path
    body = {"two_launches": lambda: t.SeqStmt([launch, launch]),
            "if": lambda: t.IfThenElse(t.Var("condition", "bool"), launch, None),
            "loop": lambda: t.For(t.Var("i", "int32"), 0, 2, t.ForKind.SERIAL, launch)}[use]()
    with pytest.raises(ValueError, match="MIDDLE_LAUNCH_(SCOPE|CONTROL)_UNSUPPORTED"):
        middle_launch_path(t.PrimFunc([], t.SBlock([], [region], [], "root", body)))
