"""Real store vocabulary products keep invocation identities through projection."""
from dataclasses import replace

import pytest

from conftest import needs_tilelang, needs_tilesight
from test_access_facts import fixture
from test_vocabulary_adapter import collect, nodes, forbid_old_visitor, launch
from tilesight_for_tilelang.semantics.dependencies.ordinary_input import interpret_ordinary

pytestmark = needs_tilelang


def store_fixture(start=0):
    t, w = fixture()
    i = t.Var("i", "int32")
    a = t.decl_buffer((start + 16,), "float32", name="a")
    b = t.decl_buffer((start + 16,), "float32", name="b")
    forbid_old_visitor(w)
    _, source = collect(w, t.For(i, start, 16, t.ForKind.PARALLEL,
        t.BufferStore(b, t.BufferLoad(a, [i]) + t.FloatImm("float32", 1), [i])))
    return w, source


@pytest.mark.parametrize("start", [0, 4])
def test_real_store_group_preserves_products_work_and_dependencies(start):
    _, source = store_fixture(start)
    leaf = next(n for n in nodes(source.root) if n.products)
    result = interpret_ordinary(source)
    assert not result.gaps, result.gaps
    assert result.summary.local_complete
    keys = tuple(source.products[id(p)] for p in leaf.products)
    assert [r.key for r in result.products] == list(keys)
    assert all(r.original is p for r, p in zip(result.products, leaf.products))
    owners = result.summary.owners
    assert [o.product_key for o in owners] == list(keys)
    assert [o.product_index for o in owners] == [0, 1, 2]
    assert all(not o.domain.axes for o in owners)
    edges = [e for c in result.summary.cells for case in c.summary.cases
             for e in case.transfer.dependencies]
    assert {(e.source.product_key, e.target.product_key, e.kind) for e in edges} == {
        (keys[0], keys[1], "RAW"), (keys[1], keys[2], "RAW")}
    for owner, original in zip(owners, leaf.products):
        assert owner.product.ops == original.ops
        assert [a.executed_elements for a in owner.product.accesses] == [
            a.executed_elements for a in original.accesses]


@pytest.mark.parametrize("mutation", ["async", "effects", "ordinal", "reduction", "missing_tail"])
def test_store_group_does_not_widen_admission(mutation):
    _, source = store_fixture()
    leaf = next(n for n in nodes(source.root) if n.products)
    if mutation in ("async", "reduction"):
        old = leaf.products[0]
        new = replace(old, **({"engine": "tma"} if mutation == "async" else {"kind": "reduce"}))
        def rewrite(node):
            return replace(node, products=tuple(new if p is old else p for p in node.products),
                children=tuple((r, rewrite(c)) for r, c in node.children))
        key = source.products[id(old)]
        source = replace(source, root=rewrite(source.root),
                         products={**source.products, id(new): key},
                         originals={**source.originals, key: new})
    elif mutation == "ordinal":
        old = leaf.products[-1]
        key = source.products[id(old)]
        wrong = (key[0], 10)
        source = replace(source, products={**source.products, id(old): wrong},
                         originals={**source.originals, wrong: old})
    elif mutation == "missing_tail":
        def truncate(node):
            return replace(node, products=node.products[:-1] if node is leaf else node.products,
                children=tuple((r, truncate(c)) for r, c in node.children))
        source = replace(source, root=truncate(source.root))
    else:
        event = source.event_for(leaf.source, leaf.products[0])
        source = replace(source, events={**source.events,
            leaf.source: [replace(event, effects=("unknown",))]})
    result = interpret_ordinary(source)
    assert result.gaps and not result.products


def test_same_source_in_disjoint_invocations_keeps_event_identity():
    t, w = fixture()
    i, bx = t.Var("i", "int32"), t.Var("bx", "int32")
    a = t.decl_buffer((16,), "float32", name="a")
    b = t.decl_buffer((16,), "float32", name="b")
    loop = t.For(i, 0, 16, t.ForKind.PARALLEL,
                 t.BufferStore(b, t.BufferLoad(a, [i]) + t.FloatImm("float32", 1), [i]))
    _, source = collect(w, launch(t, bx, "blockIdx.x", 4, t.IfThenElse(bx != 2, loop, None)))
    leaves = [n for n in nodes(source.root) if n.products]
    assert len(leaves) == 2 and leaves[0].source == leaves[1].source
    result = interpret_ordinary(source)
    assert not result.gaps, result.gaps
    # Root-level CTA case export is a later structured-body slice. This slice
    # must retain that gap while preserving exact per-invocation dependencies.
    assert {g.reason for c in result.summary.cells for g in c.summary.gaps} == {"case_cover_not_exact"}
    assert len({p.key for p in result.products}) == 6
    edges = [e for c in result.summary.cells for case in c.summary.cases
             for e in case.transfer.dependencies]
    assert len(edges) == 4
    assert all(e.source.product_key[0] == e.target.product_key[0] for e in edges)
    assert len({e.source.operation_key for e in edges}) == 4
    loops = [n for n in nodes(source.root) if n.kind == "loop"]
    assert len(loops) == 2
    for loop in loops:
        one = interpret_ordinary(replace(source, root=loop))
        assert not one.gaps and one.summary.local_complete
        assert len({p.key[0] for p in one.products}) == 1


def test_nested_element_axes_are_consumed_once():
    t, w = fixture()
    i, j = t.Var("i", "int32"), t.Var("j", "int32")
    a = t.decl_buffer((2, 8), "float32", name="a")
    b = t.decl_buffer((2, 8), "float32", name="b")
    _, source = collect(w, t.For(i, 0, 2, t.ForKind.PARALLEL,
        t.For(j, 0, 8, t.ForKind.PARALLEL,
            t.BufferStore(b, t.BufferLoad(a, [i, j]) + t.FloatImm("float32", 1), [i, j]))))
    result = interpret_ordinary(source)
    assert not result.gaps, result.gaps
    assert result.summary.local_complete
    assert all([a.extent for a in p.consumed_axes] == [2, 8] for p in result.products)
    assert all(not o.domain.axes for o in result.summary.owners)
    assert result.products[0].original.accesses[0].executed_elements == 16


def test_temporal_coordinates_remain_symbolic_outside_element_group():
    t, w = fixture()
    i, k = t.Var("i", "int32"), t.Var("k", "int32")
    a = t.decl_buffer((48,), "float32", name="a")
    b = t.decl_buffer((48,), "float32", name="b")
    index = k * 16 + i
    _, source = collect(w, t.For(k, 0, 3, t.ForKind.SERIAL,
        t.For(i, 0, 16, t.ForKind.PARALLEL,
            t.BufferStore(b, t.BufferLoad(a, [index]) + t.FloatImm("float32", 1), [index]))),
        classify_loop=lambda node, domain: "temporal"
            if node.attribute("loop_var").same_as(k) else "parallel_element")
    result = interpret_ordinary(source)
    assert not result.gaps, result.gaps
    assert len(result.products) == 3
    assert {g.reason for c in result.summary.cells for case in c.summary.cases
            for g in case.transfer.gaps} == {
                "varying_loop_region_not_closed", "allocation_transfer_already_unresolved"}
    body = source.root.children[0][1]
    local = interpret_ordinary(replace(source, root=body))
    assert local.summary.local_complete and not local.gaps
    assert all(len(p.consumed_axes) == 1 and p.consumed_axes[0].variable.same_as(i)
               for p in result.products)
    assert all(any(a.execution == "temporal" and a.variable.same_as(k) for a in o.domain.axes)
               for o in result.summary.owners)
    assert result.products[0].original.accesses[0].executed_elements == 16


@needs_tilesight
def test_target_mapping_does_not_borrow_another_same_source_invocation():
    from collections import OrderedDict
    from tilesight_for_tilelang import backend
    from tilesight_for_tilelang.emit import emit_program
    from tilesight_for_tilelang.semantics.contracts import Program
    from tilesight_for_tilelang.semantics.dependencies.ordinary_projection import project_ordinary
    from test_ordinary_wiring import builder_fixture
    t, w = fixture()
    bx, i = t.Var("bx", "int32"), t.Var("i", "int32")
    a, b = [t.decl_buffer((16,), "float32", name=name) for name in ("a", "b")]
    loop = t.For(i, 0, 16, t.ForKind.PARALLEL,
        t.BufferStore(b, t.BufferLoad(a, [i]) + t.FloatImm("float32", 1), [i]))
    _, source = collect(w, launch(t, bx, "blockIdx.x", 4, t.IfThenElse(bx != 2, loop, None)))
    items = [p for products in w._events()._products.values() for p in products]
    neutral = Program(OrderedDict([("bx", 4)]), 32, w.tensors, w.bufs, items, (), False,
                      source_events=tuple(w._events().events),
                      source_product_bindings=w._events().bindings(items))
    ts = backend.load()
    # A target identity fixture, not a claimed translation of the conditional:
    # both local groups are deliberately present in one real official Sequence.
    emitted = emit_program(neutral, ts.sight, residency=1)
    products = builder_fixture(neutral, emitted)
    loops = [n for n in nodes(source.root) if n.kind == "loop"]
    for loop in loops:
        data = interpret_ordinary(replace(source, root=loop))
        assert data.summary.local_complete
        selected = replace(neutral, ordinary_interpretation=data)
        result = project_ordinary(selected, emitted, ts.sight, products)
        assert not result.gaps and len(result.consumed) == 2
        event, = {p.key[0] for p in data.products}
        assert all(c.source_key[0] == c.target_key[0] == event for c in result.consumed)
        missing = replace(selected, source_product_bindings=tuple(
            b for b in selected.source_product_bindings if b.event_id != event))
        failed = project_ordinary(missing, emitted, ts.sight, products)
        assert failed.gaps and not failed.consumed
        assert 'ordinary_actual_endpoint_missing' in failed.gaps


def neutral_fixture():
    from collections import OrderedDict
    from tilesight_for_tilelang.semantics.contracts import Program
    w, source = store_fixture()
    items = [p for products in w._events()._products.values() for p in products]
    return Program(OrderedDict([("cta", 1)]), 32, w.tensors, w.bufs, items, (), False,
        source_events=tuple(w._events().events),
        source_product_bindings=w._events().bindings(items),
        ordinary_interpretation=interpret_ordinary(source))


@needs_tilesight
@pytest.mark.parametrize("mutation", [None, "ordinal", "missing", "reverse", "source_events"])
def test_real_official_sequence_consumes_exact_products(mutation):
    from tilesight_for_tilelang import backend
    from tilesight_for_tilelang.emit import emit_program
    from tilesight_for_tilelang.semantics.dependencies.ordinary_projection import project_ordinary
    from test_ordinary_wiring import builder_fixture
    neutral = neutral_fixture()
    ts = backend.load()
    emitted = emit_program(neutral, ts.sight, residency=1)
    assert not emitted.ordinary.gaps, emitted.ordinary.gaps
    assert [(c.source_key[1], c.target_key[1]) for c in emitted.ordinary.consumed] == [(0, 1), (1, 2)]
    products = builder_fixture(neutral, emitted)
    if mutation == "ordinal":
        neutral = replace(neutral, source_product_bindings=tuple(
            replace(b, product_index=b.product_index + 10) for b in neutral.source_product_bindings))
    elif mutation == "missing":
        products.clear()
    elif mutation == "source_events":
        neutral = replace(neutral, source_events=())
    elif mutation == "reverse":
        launch, = emitted.program.launches
        emitted = replace(emitted, program=replace(emitted.program, launches=(
            replace(launch, body=replace(launch.body, children=tuple(reversed(launch.body.children)))),)))
    result = project_ordinary(neutral, emitted, ts.sight, products)
    if mutation:
        assert result.gaps and not result.consumed
        expected = {'ordinal': 'source_ordinal_missing', 'source_events': 'source_ordinal_missing',
                    'missing': 'builder_site_missing', 'reverse': 'ordinary_sequence_order_reversed'}[mutation]
        assert any(g.endswith(expected) for g in result.gaps), result.gaps
    else:
        assert not result.gaps and len(result.consumed) == 2
        old = emit_program(replace(neutral, ordinary_interpretation=None), ts.sight, residency=1)
        a, b = [backend.analyze(ts, e.program, backend.arch(ts)) for e in (old, emitted)]
        assert a.launch("main").kernel_body_s == b.launch("main").kernel_body_s > 0
