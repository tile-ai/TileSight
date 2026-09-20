"""Finite source visits, independently counted; no timing or kernel-family rules."""
from dataclasses import replace
import json

import pytest

from tests.test_source_synchronization import ProtocolFixture
from tilesight_for_tilelang.model.graph.synchronization import build_source_synchronization_plan
from tilesight_for_tilelang.contracts.source.synchronization import SourceSynchronizationPlan
from tilesight_for_tilelang.model.values.iteration import ContextualLoopBounds
from tilesight_for_tilelang.vnext_schema import (
    BufferAccessFact, ControlFact, SemanticAxisFact, SemanticLoopFact,
    SemanticRegionFact, ValueExpressionFact,
)


def expression(f, name, opcode, operands=(), *, axis=None):
    item = ValueExpressionFact(name, name,
        replace(f.source, details={"bound_axis_fact_id": axis}) if axis else f.source,
        f.occ, "value", opcode, "int32",
        "reference" if axis else "compute", operands)
    f.exprs.append(item)
    return name


def wrap(f, parent, name, count, *, root=None, kind="serial"):
    """Wrap the parent's existing children in a typed loop, preserving identity."""
    axis = SemanticAxisFact("axis:" + name, "axis:" + name,
        replace(f.source, details={"axis_min": 0}), f.occ, "same_display_name", count, kind)
    old = next(r for r in f.regions if r.id == parent)
    f.regions = [replace(r, child_ids=(name,)) if r.id == parent else
                 replace(r, parent_id=name) if r.id in old.child_ids else r for r in f.regions]
    f.regions.append(SemanticRegionFact(name, name, f.source, f.occ, "loop", parent,
                                      child_ids=old.child_ids, loop_axis_id=axis.id))
    loop = SemanticLoopFact("loop:" + name, "loop:" + name, f.source, f.occ, name,
                            axis.id, "finite", None if root else count, trip_count_expr_id=root)
    f.semantic = replace(f.semantic, axes=(*f.semantic.axes, axis), loops=(*f.semantic.loops, loop))
    return axis.id


def nested_fixture():
    f = ProtocolFixture()
    outer = wrap(f, "side0", "outer", 3)
    expression(f, "outer_value", "var:ignored", axis=outer)
    middle = wrap(f, "outer", "middle", 3, root="outer_value")
    expression(f, "middle_value", "var:ignored", axis=middle)
    one = f.literal(1)
    expression(f, "inner_count", "add", ("middle_value", one))
    inner = wrap(f, "middle", "inner", 3, root="inner_count")
    return f, (outer, middle, inner)


def test_three_nested_loops_use_identity_and_zero_body_is_not_fabricated():
    f, (outer, middle, inner) = nested_fixture()
    result = build_source_synchronization_plan(f.source_dag())
    assert result.finite_expansion_complete
    assert result.synchronization_status == "complete"
    visits = result.loop_visits
    assert [(v.region_id, v.trip_count) for v in visits] == [
        ("outer", 3), ("middle", 0), ("middle", 1), ("inner", 1),
        ("middle", 2), ("inner", 1), ("inner", 2),
    ]
    coordinates = [dict(a.iteration_coordinates) for a in result.actions if a.source_fact_id == f.ops[0].id]
    assert [(c[outer], c[middle], c[inner]) for c in coordinates] == [
        (1, 0, 0), (2, 0, 0), (2, 1, 0), (2, 1, 1),
    ]
    assert all(v.executed_iterations == v.trip_count for v in visits)
    assert SourceSynchronizationPlan.from_payload(json.loads(json.dumps(result.payload()))) == result


def add_break(f, parent, *, target, identity="tl.loop_break"):
    control_id, region_id = "exit:" + parent, "exit_region:" + parent
    f.controls.append(ControlFact(control_id, control_id, f.source, f.occ,
        "persistent_break", region_id, loop_region_id=target, control_identity=identity))
    f.regions = [replace(r, child_ids=(*r.child_ids, region_id)) if r.id == parent else r for r in f.regions]
    f.regions.append(SemanticRegionFact(region_id, region_id, f.source, f.occ,
        "operation", parent, control_id=control_id))
    f.semantic = replace(f.semantic, loops=tuple(
        replace(loop, exit_control_ids=(*loop.exit_control_ids, control_id))
        if loop.region_id == target else loop for loop in f.semantic.loops))


def test_inner_break_does_not_exit_outer_or_another_actor():
    f = ProtocolFixture()
    outer = wrap(f, "side0", "outer", 3)
    inner = wrap(f, "outer", "inner", 4)
    add_break(f, "inner", target="inner")
    result = build_source_synchronization_plan(f.source_dag())
    assert result.synchronization_status == "complete"
    assert [(v.region_id, v.executed_iterations) for v in result.loop_visits] == [
        ("outer", 3), ("inner", 1), ("inner", 1), ("inner", 1)]
    assert all(v.exit_iteration_coordinate == 0 for v in result.loop_visits if v.region_id == "inner")
    assert len([a for a in result.actions if a.source_fact_id == f.ops[0].id]) == 3
    assert len([a for a in result.actions if a.source_fact_id == f.ops[1].id]) == 1


def test_break_on_entry_is_an_entered_not_completed_work_iteration():
    f = ProtocolFixture()
    wrap(f, "side0", "loop", 4)
    add_break(f, "loop", target="loop")
    f.regions = [replace(r, child_ids=tuple(reversed(r.child_ids))) if r.id == "loop" else r for r in f.regions]
    result = build_source_synchronization_plan(f.source_dag())
    assert result.loop_visits[0].executed_iterations == 1
    assert not any(a.source_fact_id == f.ops[0].id for a in result.actions)


def test_unknown_conditional_break_is_not_silently_unconditional():
    f = ProtocolFixture()
    wrap(f, "side0", "loop", 4)
    add_break(f, "loop", target="loop", identity="tl.break_loop_if")
    result = build_source_synchronization_plan(f.source_dag())
    assert not result.finite_expansion_complete
    assert any("conditional_loop_exit_protocol_unsupported" in reason for reason in result.unresolved)


def test_budget_bounds_empty_nested_loops_as_well_as_events():
    f, _ = nested_fixture()
    f.regions = [replace(r, child_ids=()) if r.id == "inner" else
                 replace(r, child_ids=(*r.child_ids, "op_region0")) if r.id == "side0" else
                 replace(r, parent_id="side0") if r.id == "op_region0" else r for r in f.regions]
    result = build_source_synchronization_plan(f.source_dag(), max_events=5)
    assert not result.finite_expansion_complete
    assert any("finite_synchronization_iteration_limit" in x or
               "finite_synchronization_loop_visit_limit" in x for x in result.unresolved)


def test_unresolved_count_is_not_replaced_by_a_bound():
    f = ProtocolFixture()
    expression(f, "input_value", "var:missing", axis="unknown_input_axis")
    wrap(f, "side0", "loop", 8, root="input_value")
    result = build_source_synchronization_plan(f.source_dag())
    assert not result.finite_expansion_complete
    assert any("contextual_loop_count_unresolved" in x for x in result.unresolved)


def test_fixed_loops_keep_optional_visit_records_empty():
    f = ProtocolFixture()
    wrap(f, "side0", "fixed", 2)
    result = build_source_synchronization_plan(f.source_dag())
    assert result.finite_expansion_complete
    assert result.loop_visits == ()
    assert "loop_visits" not in result.payload()
    assert "quantity_context_digest" not in result.payload()
    assert SourceSynchronizationPlan.from_payload(result.payload()) == result


@pytest.mark.parametrize("coordinates, expected", [({"cta_x": 0, "cta_y": 0}, 1),
                                                   ({"cta_x": 1, "cta_y": 2}, 4)])
def test_cta_axes_are_coordinates_not_temporal_iterations(coordinates, expected):
    f = ProtocolFixture()
    axes = tuple(SemanticAxisFact(name, name, replace(f.source, details={"axis_min": 0}),
        f.occ, "same_name", size, "block_binding", binding_tag=tag)
        for name, size, tag in (("cta_x", 2, "blockIdx.x"), ("cta_y", 3, "blockIdx.y")))
    f.semantic = replace(f.semantic, axes=(*f.semantic.axes, *axes))
    expression(f, "x", "var:display", axis="cta_x")
    expression(f, "y", "var:display", axis="cta_y")
    expression(f, "xy", "add", ("x", "y"))
    expression(f, "count", "add", ("xy", f.literal(1)))
    wrap(f, "side0", "loop", "count", root="count")
    result = build_source_synchronization_plan(f.source_dag(), cta_coordinates=coordinates)
    assert result.finite_expansion_complete
    assert result.loop_visits[0].trip_count == expected
    assert result.loop_visits[0].cta_coordinates == tuple(sorted(coordinates.items()))
    assert result.loop_visits[0].outer_iterations == ()


def test_spatial_axis_is_not_an_event_loop():
    f = ProtocolFixture()
    wrap(f, "side0", "spatial", 1024, kind="parallel")
    result = build_source_synchronization_plan(f.source_dag())
    assert result.finite_expansion_complete
    assert len([a for a in result.actions if a.source_fact_id == f.ops[0].id]) == 1
    assert result.loop_visits == ()


def test_bounds_latch_at_entry_and_state_survives_reentry():
    f = ProtocolFixture()
    counter = replace(f.semantic.buffers[0], id="counter", stable_id="counter",
                      shape=(1,), dtype="int32", scope="local")
    f.semantic = replace(f.semantic, buffers=(*f.semantic.buffers, counter))
    zero, one, two = f.literal(0), f.literal(1), f.literal(2)
    f.accesses.append(BufferAccessFact("counter_read", "counter_read", f.source, f.occ,
        counter.id, "read", (zero,), region_shape=(1,)))
    f.exprs.append(ValueExpressionFact("current_count", "current_count", f.source, f.occ,
        "value", "buffer.load", "int32", "load", access_leaf_id="counter_read"))
    expression(f, "increment", "add", ("current_count", one))

    def write(name, value):
        f.append(0, name, "scalar.store", operation=True)
        aid = "access:" + name
        f.accesses.append(BufferAccessFact(aid, aid, f.source, f.occ, counter.id,
            "write", (zero,), region_shape=(1,), value_root_id=value))
        f.ops[-1] = replace(f.ops[-1], call_identity=None, primitive_payload=None,
                            access_ids=(aid,))

    write("update_count", "increment")
    wrap(f, "side0", "outer", 3)
    wrap(f, "outer", "inner", 16, root="current_count")
    write("initialize_count", two)
    f.regions = [replace(r, child_ids=tuple(reversed(r.child_ids))) if r.id == "side0" else r for r in f.regions]
    result = build_source_synchronization_plan(f.source_dag())
    assert result.finite_expansion_complete, result.unresolved
    visits = [v for v in result.loop_visits if v.region_id == "inner"]
    assert [v.trip_count for v in visits] == [2, 4, 8]
    assert [v.executed_iterations for v in visits] == [2, 4, 8]
    assert [v.state_sequence for v in visits] == [1, 3, 7]
    assert result.state_writes[-1].value == 16
    assert len([a for a in result.actions if a.source_fact_id == "update_count"]) == 14


def normalized_fixture(monkeypatch):
    from tests.test_source_pipeline_quantity_context import _quantity_fixture, _prepare_quantities
    monkeypatch.setattr("tilesight_for_tilelang.vnext_codec.require_valid_vnext_bundle", lambda b: None)
    _, source = _quantity_fixture()
    return _prepare_quantities(source, monkeypatch)[0]


def test_normalized_context_keeps_original_root_and_rejects_deleted_or_changed_record(monkeypatch):
    source = normalized_fixture(monkeypatch)
    assert source.bundle.semantic.loops[0].trip_count_expr_id is None
    axis = next(a for a in source.bundle.semantic.axes if a.id == "work_axis")
    assert axis.source.details["extent_expr_id"] == "count"
    bounds = ContextualLoopBounds(source)
    assert bounds.expression_roots == ("count",)
    context = source.quantity_context
    record = next(r for r in context.resolutions if r.fact_id == axis.id)
    with pytest.raises(ValueError, match="extent_record_missing"):
        ContextualLoopBounds(replace(source, quantity_context=replace(context,
            resolutions=tuple(r for r in context.resolutions if r is not record))))
    for modified in (replace(record, selected_value=7), replace(record, region_id="root"),
                     replace(record, expression_id="one")):
        with pytest.raises(ValueError, match="extent_record_mismatch"):
            ContextualLoopBounds(replace(source, quantity_context=replace(context,
                resolutions=tuple(modified if r is record else r for r in context.resolutions))))
    with pytest.raises(ValueError, match="context_stale"):
        ContextualLoopBounds(replace(source, quantity_context=replace(context, model_digest="old")))
    with pytest.raises(ValueError, match="context_missing"):
        ContextualLoopBounds(replace(source, quantity_context=None))


def test_fixed_normalized_axis_needs_no_quantity_resolution(monkeypatch):
    from tests.test_source_pipeline_quantity_context import _quantity_fixture, _prepare_quantities
    monkeypatch.setattr("tilesight_for_tilelang.vnext_codec.require_valid_vnext_bundle", lambda b: None)
    _, raw = _quantity_fixture()
    semantic = replace(raw.bundle.semantic,
        axes=tuple(replace(a, extent=2, source=replace(a.source, details={"axis_min": 0}))
                   if a.id == "work_axis" else a for a in raw.bundle.semantic.axes),
        loops=tuple(replace(loop, trip_count=2, trip_count_expr_id=None) for loop in raw.bundle.semantic.loops))
    bound, _, _ = _prepare_quantities(replace(raw, bundle=replace(raw.bundle, semantic=semantic)), monkeypatch)
    assert not any(r.fact_id == "work_axis" for r in bound.quantity_context.resolutions)
    assert ContextualLoopBounds(bound).expression_roots == ()


def test_context_dependent_start_keeps_existing_frontend_rejection(monkeypatch):
    from tests.test_source_pipeline_quantity_context import _quantity_fixture, _prepare_quantities
    from tilesight_for_tilelang.model.values.resolver import SourceValueError
    monkeypatch.setattr("tilesight_for_tilelang.vnext_codec.require_valid_vnext_bundle", lambda b: None)
    _, raw = _quantity_fixture()
    semantic = replace(raw.bundle.semantic, axes=tuple(
        replace(a, source=replace(a.source, details={
            **dict(a.source.details), "axis_min": "bx", "axis_min_expr_id": "bx",
        })) if a.id == "work_axis" else a for a in raw.bundle.semantic.axes))
    with pytest.raises(SourceValueError, match="loop origin must be exact"):
        _prepare_quantities(replace(raw, bundle=replace(raw.bundle, semantic=semantic)), monkeypatch)
