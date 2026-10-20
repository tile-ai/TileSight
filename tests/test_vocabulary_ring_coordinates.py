"""Ring vocabulary consumes shared finite-width coordinate interpretation."""
import pytest

from conftest import needs_tilelang
from test_access_facts import fixture
from test_vocabulary_adapter import collect, region, nodes, forbid_old_visitor
from tilesight_for_tilelang.errors import Refusal

pytestmark = needs_tilelang


def test_literal_peeled_slots_remain_compatible():
    from tilesight_for_tilelang.semantics.analyze import _Region
    t, w = fixture()
    buffer = t.decl_buffer((3, 8), "float32", name="s", scope="shared")
    w.stage_kind[w._name(buffer)] = "ring"
    for index in (0, t.IntImm("int32", 0)):
        _, ring = w._on_chip(_Region(buffer, (index, 0), (1, 8)), "peeled")
        assert ring is None


@pytest.mark.parametrize("form,begin,count,offset", [
    ("plain", 0, 128, 0), ("roundtrip", 0, 128, 0),
    ("wide", 0, 128, 1), ("roundtrip", 5, 1, -1),
    ("unsigned", 0, 128, 0),
])
def test_recursive_copy_retains_symbolic_ring_and_source_coordinate(form, begin, count, offset):
    from tilelang import tvm
    t, w = fixture()
    k = t.Var("k", "int32")
    numerator = k
    if form == "roundtrip":
        numerator = t.Cast("int32", t.Cast("int64", k))
    elif form == "wide":
        numerator = t.Cast("int64", k)
    elif form == "unsigned":
        numerator = t.Cast("uint32", k)
    index = (numerator + offset) % 3
    a = t.decl_buffer((8,), "float32", name="a")
    s = t.decl_buffer((3, 8), "float32", name="s", scope="shared")
    w.stage_kind[w._name(s)] = "ring"
    call = t.call_intrin("handle", tvm.ir.Op.get("tl.tileop.copy"),
        region(t, a), region(t, s, [index, 0], [1, 8]))
    forbid_old_visitor(w)
    _, result = collect(w, t.For(k, begin, count, t.ForKind.SERIAL, t.Evaluate(call)))
    leaf = next(n for n in nodes(result.root) if n.products)
    product, = leaf.products
    assert product.kind == "load" and product.ring == ("write", offset % 3)
    assert product.accesses[1].executed_elements == 8
    event = result.event_for(leaf.source, product)
    assert event.owning_loops[0].variable.same_as(k)
    write = product.accesses[1]
    assert tvm.ir.structural_equal(write.index_expressions[0], index)
    variables = []
    t.stmt_functor.post_order_visit(write.normalized_expressions[0],
        lambda n: variables.append(n) if isinstance(n, t.Var) else None)
    assert any(v.same_as(k) for v in variables)


@pytest.mark.parametrize("form", [
    "narrow", "signedness", "floating", "unknown_range", "cancelled_overflow",
    "alias_overflow", "content_index_overflow", "wrong_axis", "coefficient", "no_loop",
])
def test_ring_does_not_erase_uninterpreted_arithmetic_or_axis_identity(form):
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.analyze import _Region
    t, w = fixture()
    k, outer = t.Var("k", "int32"), t.Var("k", "int32")
    if form != "unknown_range":
        w.env.bind_range(k, tvm.ir.Range.from_min_extent(-2 if form == "signedness" else 0, 300))
    w.env.bind_range(outer, tvm.ir.Range.from_min_extent(0, 300))
    w.env.temporal_vars.add(k)
    w.loop_stack = [] if form == "no_loop" else [outer, k]
    value = k
    if form in ("narrow", "unknown_range"):
        value = t.Cast("int8", k)
    elif form == "signedness":
        value = t.Cast("uint32", k)
    elif form == "floating":
        value = t.Cast("int32", t.Cast("float32", k))
    elif form in ("cancelled_overflow", "alias_overflow"):
        value = (k + t.IntImm("int32", 2147483647)) - t.IntImm("int32", 2147483647)
        if form == "alias_overflow":
            alias = t.Var("alias", "int32")
            w.env.bind_value(alias, value)
            value = alias
    elif form == "content_index_overflow":
        known = t.decl_buffer((1,), "int32", name="known")
        w.env.contents[known.data] = ((1,), ("fill", 0))
        bad_index = ((k + t.IntImm("int32", 2147483647))
                     - t.IntImm("int32", 2147483647)) - k
        value = k + t.BufferLoad(known, [bad_index])
    elif form == "wrong_axis":
        value = outer
    elif form == "coefficient":
        value = k * 2
    buffer = t.decl_buffer((3, 8), "float32", name="s", scope="shared")
    w.stage_kind[w._name(buffer)] = "ring"
    with pytest.raises(Refusal, match="RING_INDEX_UNSUPPORTED"):
        w._on_chip(_Region(buffer, (value % 3, t.IntImm("int32", 0)), (1, 8)), "ring")
