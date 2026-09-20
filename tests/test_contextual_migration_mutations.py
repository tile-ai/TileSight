"""Stage C mutations must change execution, not merely invalidate a digest."""
from dataclasses import replace

from tests.test_contextual_loop_execution import add_break, expression, wrap
from tests.test_source_synchronization import ProtocolFixture
from tilesight_for_tilelang.model.graph.synchronization import build_source_synchronization_plan
from tilesight_for_tilelang.vnext_schema import (
    ControlFact, SemanticRegionFact, validate_no_topology_duplication,
)


def _operation_coordinates(plan, operation, axis):
    assert plan.finite_expansion_complete, plan.unresolved
    assert plan.synchronization_status == "complete", plan.unresolved
    return [dict(action.iteration_coordinates)[axis] for action in plan.actions
            if action.source_fact_id == operation]


def test_changed_loop_range_is_reexpanded_into_actual_work_occurrences():
    f = ProtocolFixture()
    bound = f.literal(2)
    axis = wrap(f, "side0", "assignments", 2, root=bound)
    original = build_source_synchronization_plan(f.source_dag())
    assert _operation_coordinates(original, f.ops[0].id, axis) == [0, 1]
    assert [(v.trip_count, v.executed_iterations) for v in original.loop_visits] == [(2, 2)]

    # A consistent source edit changes both the value root and the axis extent;
    # no old plan is passed to the new expansion.
    f.exprs = [replace(e, literal=3) if e.id == bound else e for e in f.exprs]
    f.semantic = replace(f.semantic, axes=tuple(
        replace(a, extent=3) if a.id == axis else a for a in f.semantic.axes))
    changed = build_source_synchronization_plan(f.source_dag())
    assert _operation_coordinates(changed, f.ops[0].id, axis) == [0, 1, 2]
    assert [(v.trip_count, v.executed_iterations) for v in changed.loop_visits] == [(3, 3)]
    assert len([a for a in changed.actions if a.source_fact_id == f.ops[1].id]) == 1


def test_changed_assignment_guard_changes_break_and_completed_work_counts():
    f = ProtocolFixture()
    axis = wrap(f, "side0", "assignments", 4, root=f.literal(4))
    expression(f, "assignment_index", "var:not_a_name_binding", axis=axis)
    limit = f.literal(2)
    expression(f, "out_of_range", "ge", ("assignment_index", limit))
    add_break(f, "assignments", target="assignments")
    exit_region = "exit_region:assignments"
    f.regions = [
        replace(r, child_ids=("guard", "op_region0")) if r.id == "assignments" else
        replace(r, parent_id="exit_true") if r.id == exit_region else r
        for r in f.regions
    ]
    f.regions.extend((
        SemanticRegionFact("guard", "guard", f.source, f.occ, "branch", "assignments",
                           child_ids=("exit_true",), control_id="guard_control"),
        SemanticRegionFact("exit_true", "exit_true", f.source, f.occ, "sequence", "guard",
                           child_ids=(exit_region,)),
    ))
    f.controls.append(ControlFact("guard_control", "guard_control", f.source, f.occ,
        "conditional_branch", "guard", condition_expr_id="out_of_range", true_region_id="exit_true"))

    original = build_source_synchronization_plan(f.source_dag())
    assert _operation_coordinates(original, f.ops[0].id, axis) == [0, 1]
    assert [(v.executed_iterations, v.exit_iteration_coordinate) for v in original.loop_visits] == [(3, 2)]

    f.exprs = [replace(e, literal=3) if e.id == limit else e for e in f.exprs]
    changed = build_source_synchronization_plan(f.source_dag())
    assert _operation_coordinates(changed, f.ops[0].id, axis) == [0, 1, 2]
    assert [(v.executed_iterations, v.exit_iteration_coordinate) for v in changed.loop_visits] == [(4, 3)]
    # Entering the break iteration does not fabricate a work occurrence, and
    # the other actor is not terminated by this actor's exit.
    assert len([a for a in changed.actions if a.source_fact_id == f.ops[1].id]) == 1


def test_broken_parent_child_relation_is_rejected_by_structure_validation():
    f = ProtocolFixture()
    semantic = f.source_dag().bundle.semantic
    baseline = validate_no_topology_duplication(semantic, None)
    assert baseline.diagnostics == ()
    changed = replace(semantic, regions=tuple(
        replace(r, parent_id=semantic.root_region_id) if r.id == "op_region0" else r
        for r in semantic.regions))
    report = validate_no_topology_duplication(changed, None)
    assert "VNEXT_REGION_PARENT_MISMATCH" in {d.code for d in report.diagnostics}
    assert any(d.code == "VNEXT_REGION_PARENT_MISMATCH" and d.details["region_id"] == "op_region0"
               for d in report.diagnostics)
