"""Same-walk coverage: an absent event is not evidence of an inactive operation."""
from dataclasses import replace
import json

import pytest

from tests.test_contextual_loop_execution import add_break, expression, wrap
from tests.test_source_synchronization import ProtocolFixture
from tilesight_for_tilelang.contracts.source.synchronization import SourceSynchronizationPlan
from tilesight_for_tilelang.model.graph.pipeline import (
    complete_source_phase_instances, project_source_event_phases,
)
from tilesight_for_tilelang.model.graph.synchronization import build_source_synchronization_plan
from tilesight_for_tilelang.model.graph.pipeline_data import prove_source_pipeline_data
from tilesight_for_tilelang.vnext_schema import ControlFact, ResolvedDependency, SemanticRegionFact


def branch(f, parent, condition):
    """Place the parent's existing subtree under a real conditional true arm."""
    previous = next(r for r in f.regions if r.id == parent)
    f.regions = [replace(r, child_ids=("choose",)) if r.id == parent else
                 replace(r, parent_id="chosen") if r.id in previous.child_ids else r
                 for r in f.regions]
    f.regions.extend((
        SemanticRegionFact("choose", "choose", f.source, f.occ, "branch", parent,
                           child_ids=("chosen",), control_id="choice"),
        SemanticRegionFact("chosen", "chosen", f.source, f.occ, "sequence", "choose",
                           child_ids=previous.child_ids),
    ))
    f.controls.append(ControlFact("choice", "choice", f.source, f.occ,
                                  "conditional_branch", "choose",
                                  condition_expr_id=condition, true_region_id="chosen"))


def conditional_fixture(*, sometimes=False):
    f = ProtocolFixture()
    # An expression root deliberately exercises contextual execution, even
    # though this outer bound is fixed. The branch depends on its actual index.
    axis = wrap(f, "side0", "outer", 2, root=f.literal(2))
    expression(f, "iteration", "var:arbitrary", axis=axis)
    expression(f, "condition", "eq", ("iteration", f.literal(1 if sometimes else 3)))
    branch(f, "outer", "condition")
    source = f.source_dag()
    source.graph = replace(source.graph, dependencies=())
    return f, source


def complete(source, sync=None):
    sync = sync or build_source_synchronization_plan(source)
    projection = project_source_event_phases(source, sync)
    projection, coverage = complete_source_phase_instances(source, sync, projection)
    return sync, projection, {c.phase_id: c for c in coverage}


def test_contextual_unselected_subtree_has_no_default_work_and_roundtrips():
    f, source = conditional_fixture()
    sync, projection, coverage = complete(source)
    phase = "phase:" + f.ops[0].id
    assert coverage[phase].disposition == "contextual_inactive"
    assert not any(n.source_phase_id == phase for n in projection.instances)
    assert not any(region == "op_region0" for _, region in sync.entered_regions)
    assert [dict(s.iteration_coordinates)["axis:outer"] for s in sync.inactive_region_visits] == [0, 1]
    assert {s.reason for s in sync.inactive_region_visits} == {"unselected_branch"}
    assert SourceSynchronizationPlan.from_payload(json.loads(json.dumps(sync.payload()))) == sync


def test_a_skip_in_one_iteration_cannot_hide_missing_action_in_another():
    f, source = conditional_fixture(sometimes=True)
    sync, projection, coverage = complete(source)
    phase = "phase:" + f.ops[0].id
    assert coverage[phase].disposition == "event_instances"
    assert len([n for n in projection.instances if n.source_phase_id == phase]) == 1
    assert any(region == "op_region0" for _, region in sync.entered_regions)
    assert sync.inactive_region_visits
    action_ids = {a.id for a in sync.actions if a.phase_id == phase}
    event_ids = {e.event_id for e in sync.events if e.source_phase_id == phase}
    changed = replace(sync,
        actions=tuple(a for a in sync.actions if a.id not in action_ids),
        events=tuple(e for e in sync.events if e.event_id not in event_ids),
        constraints=tuple(c for c in sync.constraints if c.source_event_id not in event_ids
                          and c.target_event_id not in event_ids),
        state_points=tuple(p for p in sync.state_points if p.action_id not in action_ids))
    with pytest.raises(ValueError, match="active_operation_missing_events"):
        complete(source, changed)


def test_missing_skip_and_partial_participant_skip_do_not_prove_whole_actor_inactive():
    _, source = conditional_fixture()
    sync = build_source_synchronization_plan(source)
    for skips in ((), tuple(replace(s, participant_coordinates=s.participant_coordinates[:1])
                            for s in sync.inactive_region_visits)):
        with pytest.raises(ValueError, match="active_operation_missing_events"):
            complete(source, replace(sync, inactive_region_visits=skips))


def test_skip_cannot_be_moved_to_another_control_scope_or_cta():
    _, source = conditional_fixture()
    sync = build_source_synchronization_plan(source)
    changed = replace(sync, inactive_region_visits=tuple(
        replace(s, region_ids=("side1",)) for s in sync.inactive_region_visits))
    with pytest.raises(ValueError, match="invalid source scope"):
        complete(source, changed)
    changed = replace(sync, inactive_region_visits=tuple(
        replace(s, cta_coordinates=(("not_a_cta_axis", 1),)) for s in sync.inactive_region_visits))
    with pytest.raises(ValueError, match="inactive region identity"):
        SourceSynchronizationPlan.from_payload(changed.payload())


def test_stale_source_and_projection_are_rejected_at_coverage_boundary():
    _, source = conditional_fixture()
    sync = build_source_synchronization_plan(source)
    projection = project_source_event_phases(source, sync)
    with pytest.raises(ValueError, match="coverage source/projection identity"):
        complete_source_phase_instances(source, sync, replace(projection, synchronization_digest="stale"))
    source.bundle.semantic = replace(source.bundle.semantic, kernel_id="different source")
    with pytest.raises(ValueError, match="coverage source/projection identity"):
        complete_source_phase_instances(source, sync, projection)


def test_contextual_zero_loop_records_body_skip_not_one_work_occurrence():
    f = ProtocolFixture()
    wrap(f, "side0", "zero", 0, root=f.literal(0))
    sync, projection, coverage = complete(f.source_dag())
    phase = "phase:" + f.ops[0].id
    assert coverage[phase].disposition == "contextual_inactive"
    assert not any(n.source_phase_id == phase for n in projection.instances)
    skip = next(s for s in sync.inactive_region_visits if s.reason == "zero_trip")
    assert sync.loop_visits[skip.loop_visit_index].trip_count == 0


def test_data_requirement_is_inactive_only_when_phase_coverage_proves_it():
    f, source = conditional_fixture()
    source.graph = replace(source.graph, dependencies=(ResolvedDependency(
        "inactive_requirement", "phase:" + f.ops[0].id, "phase:" + f.ops[1].id,
        "read_after_write", (f.ops[0].id, f.ops[1].id)),))
    sync, projection, coverage = complete(source)
    proof = prove_source_pipeline_data(source, sync, projection, tuple(coverage.values()))
    # The fixture's other actor accesses need not prove a complete real kernel;
    # this assertion isolates consumption of the actual inactive source edge.
    assert ("inactive_requirement", "inactive_instance_requirement") in proof.static_dependency_dispositions


def test_break_records_each_remaining_sibling_without_exiting_outer_loop():
    f = ProtocolFixture()
    outer = wrap(f, "side0", "outer", 2)
    wrap(f, "outer", "inner", 3)
    # The inner loop contains a nested sequence with a break followed by op0.
    # A second op in the inner suffix is skipped, but an outer suffix executes.
    original = next(r for r in f.regions if r.id == "inner")
    f.regions = [replace(r, child_ids=("nested",)) if r.id == "inner" else
                 replace(r, parent_id="nested") if r.id in original.child_ids else r for r in f.regions]
    f.regions.append(SemanticRegionFact("nested", "nested", f.source, f.occ,
                                      "sequence", "inner", child_ids=original.child_ids))
    add_break(f, "nested", target="inner")
    f.regions = [replace(r, child_ids=tuple(reversed(r.child_ids))) if r.id == "nested" else r for r in f.regions]
    f.append(0, "inner_suffix", None, operation=True)
    f.append(0, "outer_suffix", None, operation=True)
    f.regions = [replace(r, child_ids=tuple(c for c in r.child_ids if c not in {"r:inner_suffix", "r:outer_suffix"}))
                 if r.id == "side0" else
                 replace(r, child_ids=(*r.child_ids, "r:inner_suffix")) if r.id == "inner" else
                 replace(r, child_ids=(*r.child_ids, "r:outer_suffix")) if r.id == "outer" else
                 replace(r, parent_id="inner") if r.id == "r:inner_suffix" else
                 replace(r, parent_id="outer") if r.id == "r:outer_suffix" else r for r in f.regions]
    source = f.source_dag()
    sync, _, coverage = complete(source)
    assert coverage["phase:" + f.ops[0].id].disposition == "contextual_inactive"
    assert coverage["phase:inner_suffix"].disposition == "contextual_inactive"
    assert coverage["phase:outer_suffix"].disposition == "event_instances"
    assert [dict(a.iteration_coordinates)[outer] for a in sync.actions if a.source_fact_id == "outer_suffix"] == [0, 1]
    assert [s.omitted_iteration_range for s in sync.inactive_region_visits
            if s.omitted_iteration_range is not None] == [(1, 3), (1, 3)]


def test_fixed_path_payload_does_not_gain_empty_contextual_coverage_fields():
    sync = build_source_synchronization_plan(ProtocolFixture().source_dag())
    assert sync.entered_regions == sync.inactive_region_visits == ()
    assert "entered_regions" not in sync.payload()
    assert "inactive_region_visits" not in sync.payload()
    assert SourceSynchronizationPlan.from_payload(sync.payload()) == sync


def test_budget_incomplete_walk_cannot_publish_inactive_coverage():
    _, source = conditional_fixture()
    sync = build_source_synchronization_plan(source, max_events=1)
    assert not sync.finite_expansion_complete
    with pytest.raises(ValueError, match="complete finite"):
        complete(source, sync)
