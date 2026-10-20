"""Loop correspondence requires retained construction and emission identities."""
from dataclasses import replace
from types import SimpleNamespace

import pytest

from conftest import needs_tilelang, needs_tilesight
from tilesight_for_tilelang.semantics.contracts import (
    AxisRelation, ExecutionAxis, IterationSelection,
    LoopEmission, LoopN, LoopOccurrence, Op, SourceLoop, SourceRef,
)
from tilesight_for_tilelang.semantics.dependencies.ordinary_coordinates import loop_coordinates, ordinal_families
from tilesight_for_tilelang.semantics.dependencies.ordinary_order import (
    ExecutionIndex, Frame, LoopSite, Position, execution_index,
)


def fixture():
    op = Op("elementwise", "source_op")
    node = LoopN("builder_id", 3, None, body=[op])
    node._start = 5
    origin = SourceLoop(SourceRef(("actual_source",)), object(), 5, 3)
    neutral = SimpleNamespace(loop_occurrences=(LoopOccurrence(origin, node),))
    emitted = SimpleNamespace(loop_emissions=(LoopEmission(node, "main", "builder_id"),))
    scope = ("body",)
    site = LoopSite("main", scope, "builder_id", 3, True, object())
    position = Position("main", "actual_id", (Frame("loop", scope, "body", 3),))
    index = ExecutionIndex({("main", "actual_id"): position}, {("main", scope): site})
    return neutral, emitted, index, {"actual_id": (op, "tile_operation")}


def test_retained_occurrence_maps_nonzero_start_to_public_loop():
    n, e, i, products = fixture()
    result = loop_coordinates(n, e, i, products)
    assert not result.gaps
    binding, = result.bindings.values()
    assert (binding.start, binding.extent) == (5, 3)
    assert binding.source is n.loop_occurrences[0].source
    assert binding.target is i.loops["main", ("body",)]


@pytest.mark.parametrize("mutation", [
    "same_name_new_node", "duplicate_source", "missing_emission", "duplicate_emission",
    "parents", "launch", "trip_count", "start", "transformed", "window",
    "missing_product", "alien_product", "wrong_section",
])
def test_mismatched_or_transformed_loop_is_not_bound(mutation):
    n, e, i, products = fixture()
    origin, = n.loop_occurrences
    node = origin.neutral
    if mutation == "same_name_new_node":
        e.loop_emissions = (replace(e.loop_emissions[0], neutral=replace(node)),)
    elif mutation == "duplicate_source":
        n.loop_occurrences *= 2
    elif mutation == "missing_emission":
        e.loop_emissions = ()
    elif mutation == "duplicate_emission":
        e.loop_emissions *= 2
    elif mutation == "parents":
        e.loop_emissions = (replace(e.loop_emissions[0], parents=(("outer", "body"),)),)
    elif mutation == "launch":
        e.loop_emissions = (replace(e.loop_emissions[0], launch="other"),)
    elif mutation == "trip_count":
        node.trips = 4
    elif mutation == "start":
        node._start = 6
    elif mutation == "transformed":
        node.transformation_sources = (SourceRef(("peeled",)),)
    elif mutation == "window":
        node.body[0].window = 1
    elif mutation == "missing_product":
        products.clear()
    elif mutation == "alien_product":
        products["actual_id"] = (replace(node.body[0]), "tile_operation")
    elif mutation == "wrong_section":
        old = i.sites["main", "actual_id"]
        i.sites["main", "actual_id"] = replace(old, frames=(replace(old.frames[0], position="prologue"),))
    result = loop_coordinates(n, e, i, products)
    assert not result.bindings and result.gaps


def test_duplicate_actual_scope_cannot_reuse_single_submission():
    n, e, i, products = fixture()
    original = i.loops["main", ("body",)]
    i.loops["main", ("elsewhere",)] = replace(original, scope=("elsewhere",))
    result = loop_coordinates(n, e, i, products)
    assert not result.bindings
    assert set(result.gaps.values()) == {"ordinary_loop_occurrence_not_unique"}


def test_reused_product_identity_cannot_hide_a_missing_section_or_occurrence():
    n, e, i, products = fixture()
    node = n.loop_occurrences[0].neutral
    node.epilogue = list(node.body)
    assert not loop_coordinates(n, e, i, products).bindings
    node.epilogue = []
    node.body *= 2
    assert not loop_coordinates(n, e, i, products).bindings


def test_empty_members_are_a_valid_empty_correspondence_not_a_global_gap():
    n, e, i, products = fixture()
    n.loop_occurrences[0].neutral.body.clear()
    i.sites.clear()
    products.clear()
    result = loop_coordinates(n, e, i, products)
    assert not result.gaps and len(result.bindings) == 1


def round_fixture():
    n, e, i, products = fixture()
    coordinates = loop_coordinates(n, e, i, products)
    origin = n.loop_occurrences[0].source
    axis = ExecutionAxis(origin.source, origin.variable, 5, 3, "temporal")
    edge = SimpleNamespace(
        source=SimpleNamespace(iterations=(IterationSelection(axis, (5, 7)),)),
        target=SimpleNamespace(iterations=(IterationSelection(axis, (6, 8)),)),
        axis_relations=(AxisRelation(axis, axis, 1, (6, 8)),))
    site = i.sites["main", "actual_id"]
    return coordinates, edge, site, axis


def test_relative_source_coordinates_become_ordinals_not_concrete_unrolling():
    coordinates, edge, site, _axis = round_fixture()
    result = ordinal_families(edge, site, site, coordinates)
    assert not result.gap
    assert result.source == {("body",): (0, 2)}
    assert result.target == {("body",): (1, 3)}
    assert result.equations[("body",)].delta == 1
    assert result.equations[("body",)].target_interval == (1, 3)


@pytest.mark.parametrize("mutation", [
    "new_variable", "new_source", "axis_extent", "selection_outside",
    "missing", "duplicate", "target_outside", "implied_source_outside", "repeated_equation",
])
def test_round_projection_does_not_clip_or_guess_missing_coordinates(mutation):
    coordinates, edge, site, axis = round_fixture()
    if mutation in ("new_variable", "new_source", "axis_extent"):
        changes = {"new_variable": {"variable": object()},
                   "new_source": {"source": SourceRef(("alien",))},
                   "axis_extent": {"extent": 4}}[mutation]
        edge.source.iterations = (IterationSelection(replace(axis, **changes), (5, 7)),)
    elif mutation == "selection_outside":
        edge.source.iterations = (IterationSelection(axis, (4, 7)),)
    elif mutation == "missing":
        edge.source.iterations = ()
    elif mutation == "duplicate":
        edge.source.iterations *= 2
    elif mutation == "target_outside":
        edge.axis_relations = (AxisRelation(axis, axis, 1, (6, 9)),)
    elif mutation == "implied_source_outside":
        edge.axis_relations = (AxisRelation(axis, axis, 1, (5, 8)),)
    elif mutation == "repeated_equation":
        edge.axis_relations *= 2
    result = ordinal_families(edge, site, site, coordinates)
    assert result.gap and not result.source and not result.target and not result.equations


def test_equal_selections_without_equation_stay_independent():
    coordinates, edge, site, axis = round_fixture()
    edge.source.iterations = edge.target.iterations = (IterationSelection(axis, (5, 8)),)
    edge.axis_relations = ()
    result = ordinal_families(edge, site, site, coordinates)
    assert not result.gap and not result.equations


def test_empty_selection_still_validates_later_invalid_equation():
    coordinates, edge, site, axis = round_fixture()
    edge.source.iterations = (IterationSelection(axis, (5, 5)),)
    edge.axis_relations = (AxisRelation(axis, axis, 1, (5, 8)),)
    assert ordinal_families(edge, site, site, coordinates).gap == "ordinary_axis_relation_source_outside_axis"


def test_nested_loop_bindings_validate_ancestor_sections_and_all_sites():
    n, e, i, products = fixture()
    inner = n.loop_occurrences[0].neutral
    outer = LoopN("outer", 2, None, body=[inner])
    outer._start = 9
    outer_source = SourceLoop(SourceRef(("outer_source",)), object(), 9, 2)
    n.loop_occurrences += (LoopOccurrence(outer_source, outer),)
    e.loop_emissions = (
        replace(e.loop_emissions[0], parents=(("outer", "body"),)),
        LoopEmission(outer, "main", "outer"),
    )
    scope, nested_scope = ("body",), ("body", "body")
    frame = Frame("loop", scope, "body", 2)
    inner_site = replace(i.loops["main", scope], scope=nested_scope, frames=(frame,))
    i.loops.clear()
    i.loops["main", scope] = LoopSite("main", scope, "outer", 2, True, object())
    i.loops["main", nested_scope] = inner_site
    i.sites["main", "actual_id"] = Position("main", "actual_id", (
        frame, Frame("loop", nested_scope, "body", 3)))
    result = loop_coordinates(n, e, i, products)
    assert len(result.bindings) == 2 and not result.gaps
    i.sites["main", "unknown"] = replace(i.sites["main", "actual_id"], operation="unknown")
    result = loop_coordinates(n, e, i, products)
    assert not result.bindings and set(result.gaps.values()) == {"ordinary_loop_members_not_preserved"}


@needs_tilelang
def test_source_loop_record_is_created_at_actual_walker_construction():
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.analyze import _Walker
    from tilesight_for_tilelang.semantics.context import ExpressionContext
    from tilesight_for_tilelang.semantics.structure import extract_structure

    t = tvm.tirx
    k = t.Var("k", "int32")
    source = extract_structure(t.For(k, 5, 3, t.ForKind.SERIAL, t.Evaluate(k)))
    walker = _Walker.__new__(_Walker)
    walker.tirx, walker.env = t, ExpressionContext({})
    walker.data_vars, walker.loop_vars, walker.loop_extents = {}, {}, {}
    walker.counter, walker.loop_stack = 0, []
    walker._element_nest = lambda _loop: False
    walker._slot_select = lambda *args: False
    observed = []

    def collect(_tree, actor, out):
        observed.append(walker.source_loop_context[-1])
        out.append((actor, Op("elementwise", "work")))

    walker._stmt = collect
    out = []
    walker._for(source, None, out)
    origin, = walker.loop_occurrences
    assert origin.neutral is out[0][1]
    assert origin.source is observed[0]
    assert origin.source.variable.same_as(k)
    assert (origin.source.start, origin.source.extent) == (5, 3)
    assert not walker.source_loop_context


@needs_tilesight
@pytest.mark.parametrize("nested", [False, True])
def test_public_emission_records_match_actual_builder_loop_tree(nested):
    from collections import OrderedDict
    from tilesight_for_tilelang import backend
    from tilesight_for_tilelang.emit import emit_program
    from tilesight_for_tilelang.semantics.contracts import Buf, Program

    ts = backend.load()
    op = Op("elementwise", "fill", output="x", ops=(("mov", 1.0, "cuda"),))
    inner = LoopN("k", 3, None, body=[op])
    inner._start = 5
    origins = [LoopOccurrence(SourceLoop(SourceRef(("k",)), object(), 5, 3), inner)]
    root = inner
    if nested:
        root = LoopN("outer", 2, None, body=[inner])
        root._start = 9
        origins.append(LoopOccurrence(SourceLoop(SourceRef(("outer",)), object(), 9, 2), root))
    neutral = Program(OrderedDict(x=1), 128, {}, {"x": Buf("x", "register", (128,), "fp32")},
                      [root], (), False, loop_occurrences=tuple(origins))
    emitted = emit_program(neutral, ts.sight, residency=1)
    actual = execution_index(emitted.program, ts.sight)
    products = {site.op.op_id: (op, "tile_operation") for site in emitted.program.op_sites()}
    result = loop_coordinates(neutral, emitted, actual, products)
    assert not result.gaps and len(result.bindings) == len(origins)
    assert all(any(record.neutral is origin.neutral for record in emitted.loop_emissions)
               for origin in origins)
