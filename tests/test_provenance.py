"""Source occurrences survive semantic normalization without affecting costs."""

from collections import OrderedDict
from dataclasses import replace
from types import SimpleNamespace

import pytest

from conftest import example_profile, needs_tilelang, needs_tilesight
from tilesight_for_tilelang.api import _program_payload
from tilesight_for_tilelang.semantics.contracts import (Buf, InitialWrite, LoopN, Op, Program, SourceRef,
    SourceBuffer, ParticipationDomain, AccessFact)
from tilesight_for_tilelang.errors import Refusal
from tilesight_for_tilelang.semantics.provenance import semantic_nodes, source_union
from tilesight_for_tilelang.semantics.structure import extract_structure
from tilesight_for_tilelang.semantics.program import _reroll, _ssa, _structure


def src(name):
    return SourceRef(("root", name))


def declared_op(kind, name, **kwargs):
    """Explicit full-value accesses for these synthetic provenance fixtures."""
    op = Op(kind, name, **kwargs)
    reads = list(op.inputs) + ([op.src] if isinstance(op.src, str) else [])
    if op.accumulate and op.output:
        reads.append(op.output)
    writes = [op.output] if op.output else [op.dst] if isinstance(op.dst, str) else []
    op.accesses = tuple(AccessFact(SourceBuffer("fixture:" + value, "register", "fp32", (32,)),
                                  value, mode, ("i",), ("i",), (32,), ParticipationDomain(),
                                  "full", "fixture_full_value", 32, 32,
                                  initialization_excluded=op.initialization if mode == "read" and value == op.output else None)
                        for mode, values in (("read", reads), ("write", writes)) for value in values)
    return op


def test_provenance_is_ordered_evidence_not_semantic_equality():
    a, b = src("a"), src("b")
    assert source_union((a, b), (replace(a, span="different"),)) == (a, b)
    assert Op("load", "a", sources=(a,)) == Op("load", "a", sources=(b,))
    assert LoopN("k", 2, 1, sources=(a,)) == LoopN("k", 2, 1, transformation_sources=(b,))
    program = Program(OrderedDict(x=1), 32, {}, {}, [], (), False)
    assert replace(program, transformation_sources=(a,)) == program


def test_removed_barrier_retained_even_when_another_op_has_same_source():
    source = src("shared_site")
    kept = Op("elementwise", "work", sources=(source,))
    removed = Op("barrier", "sync", barrier=("sync", 0), sources=(source,))
    ledger = []
    assert _reroll([removed, kept], "consumer", {}, [], ledger) == [kept]
    assert ledger == [source]


def test_role_loop_merge_keeps_loop_and_barrier_sources():
    b = Buf("a", "smem", (32,), "fp32", base="a")
    load = declared_op("load", "load", dst="a", sources=(src("load"),))
    use = declared_op("elementwise", "use", inputs=("a",), sources=(src("use"),))
    first = LoopN("k", 3, 1, body=[load], sources=(src("producer_loop"),))
    second = LoopN("j", 3, 1, body=[use], sources=(src("consumer_loop"),))
    removed = Op("barrier", "initial", barrier=("arrive", 1), sources=(src("initial"),))
    from tilesight_for_tilelang.semantics.collector import EventCollector
    collector = EventCollector()
    walker = SimpleNamespace(bufs={"a": b}, notes=[], _events=lambda: collector)
    items, _ = _structure([((0, 32), removed), ((0, 32), first), ((32, 64), second)], walker)
    assert items[0].sources == (src("producer_loop"), src("consumer_loop"))
    assert items[0].transformation_sources == (src("initial"),)
    assert walker.transformation_sources == [src("initial")]
    assert load.sources == (src("load"),) and use.sources == (src("use"),)


def test_reroll_keeps_folded_sites_without_assigning_them_to_body_ops():
    buffers = {n: Buf(n, "register", (32,), "fp32", base=n) for n in ("a", "b", "c", "d")}
    buffers["a"].slots = 2
    def gemm(name, output, offset):
        return declared_op("gemm", name, inputs=("a", "b"), output=output,
                  ring=("write", offset), sources=(src(name),))
    ahead, behind = gemm("ahead", "c", 1), gemm("behind", "d", 0)
    peeled, drained = gemm("peeled", "c", 1), gemm("drained", "d", 0)
    loop = LoopN("k", 2, 2, body=[ahead, behind], sources=(src("loop"),))
    ledger = []
    assert _reroll([peeled, loop, drained], "consumer", buffers, [], ledger) == [loop]
    assert loop.trips == 3
    assert loop.transformation_sources == (src("peeled"), src("drained"))
    assert ahead.sources == (src("ahead"),)


def test_ssa_and_json_preserve_source_ids():
    first, second = (declared_op("elementwise", n, output="x", sources=(src(n),)) for n in ("one", "two"))
    loop = LoopN("k", 2, 1, body=[first, second], sources=(src("loop"),))
    program = Program(OrderedDict(x=1), 32, {}, {"x": Buf("x", "register", (32,), "fp32")},
                      [loop], (), False, transformation_sources=(src("removed"),))
    _ssa(program.items, program.buffers)
    assert second.output == "x__v1" and second.sources == (src("two"),)
    payload = _program_payload(program)
    assert payload["items"][0]["body"][1]["sources"] == ["stmt:root/two"]
    assert payload["transformation_sources"] == ["stmt:root/removed"]


def test_first_write_is_per_operation_through_ssa_and_json():
    owner = src("loop")
    first, second = (declared_op("gemm", name, inputs=("a", "b"), output="x", accumulate=True,
                        initialization=InitialWrite(owner, "k == 0")) for name in ("first", "second"))
    loop = LoopN("k", 2, 1, body=[first, second], sources=(owner,))
    buffers = {n: Buf(n, "register", (32,), "fp32") for n in ("a", "b", "x")}
    program = Program(OrderedDict(x=1), 32, {}, buffers, [loop], (), False)
    with pytest.raises(Refusal, match="TARGET_STATE_VERSION_UNSUPPORTED"):
        _ssa(program.items, buffers)
    payload = _program_payload(program)
    assert all(op["initialization"]["loop"] == owner.node_id for op in payload["items"][0]["body"])
    assert first.initialization is not second.initialization


def test_reroll_rejects_unproved_first_write_relocation():
    buffers = {n: Buf(n, "register", (32,), "fp32", base=n) for n in ("a", "b", "c", "d")}
    buffers["a"].slots = 2
    ahead = declared_op("gemm", "ahead", inputs=("a", "b"), output="c", ring=("write", 1),
               initialization=InitialWrite(src("loop"), "k == 0"))
    behind = declared_op("gemm", "behind", inputs=("a", "b"), output="d", ring=("write", 0))
    loop = LoopN("k", 2, 2, body=[ahead, behind])
    with pytest.raises(Refusal, match="PIPELINE_INITIALIZATION_UNSUPPORTED"):
        _reroll([loop], "consumer", buffers, [])


@needs_tilelang
def test_shared_tir_object_has_distinct_occurrence_sources():
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.context import ExpressionContext
    from tilesight_for_tilelang.semantics.analyze import _Walker
    t = tvm.tirx
    shared = t.Evaluate(1)
    walker = _Walker.__new__(_Walker)
    walker.tirx = t
    walker.env = ExpressionContext({})
    walker._evaluate = lambda value, actor, out: out.append((actor, Op("elementwise", str(len(out)))))
    result = []
    walker._stmt(extract_structure(t.SeqStmt([shared, shared])), None, result)
    assert [op.sources[0].node_id for _, op in result] == ["stmt:root/item:0", "stmt:root/item:1"]


@needs_tilelang
def test_parallel_store_source_is_not_outer_loop():
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.context import ExpressionContext
    from tilesight_for_tilelang.semantics.analyze import _Walker
    t = tvm.tirx
    i = t.Var("i", "int32")
    output = t.decl_buffer((8,), "float32", scope="local")
    store = t.BufferStore(output, t.FloatImm("float32", 1), [i])
    walker = _Walker.__new__(_Walker)
    walker.tirx, walker.env = t, ExpressionContext({})
    walker._elementwise = lambda store, value, lanes, actor, out: out.extend(
        [(actor, Op("load", "load")), (actor, Op("store", "store"))])
    result = []
    walker._parallel(extract_structure(t.For(i, 0, 8, t.ForKind.PARALLEL, store)), None, result)
    assert all(op.sources == (src("body"),) for _, op in result)


@needs_tilesight
@pytest.mark.parametrize("name", ["gemm", "gemm_pipelined", "gqa", "gelu", "sum"])
def test_all_example_provenance_belongs_to_captured_snapshot(name):
    profile = example_profile(name)
    assert profile.status == "complete"
    tree = extract_structure(profile.capture.planned.body)
    def ids(node):
        yield node.source.node_id
        for _, child in node.children:
            yield from ids(child)
    valid = set(ids(tree))
    for node in semantic_nodes(profile.program.items):
        assert node.sources, node
        assert {s.node_id for s in node.sources} <= valid
        assert {s.node_id for s in getattr(node, "transformation_sources", ())} <= valid
    assert {s.node_id for s in profile.program.transformation_sources} <= valid
