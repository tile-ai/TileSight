"""Finite CTA classes retain source programs, not just equal trip counts."""

from dataclasses import asdict, replace
from types import SimpleNamespace

import pytest

from tests.test_workload_values import fixture
from tilesight_for_tilelang.contracts import content_digest
from tilesight_for_tilelang.model.graph.cta_execution import (
    partition_source_cta_execution,
)
from tilesight_for_tilelang.model.values.resolver import WorkloadValueResolver
from tilesight_for_tilelang.vnext_schema import (
    ControlFact,
    SemanticAxisFact,
    SemanticLoopFact,
)


@pytest.mark.parametrize('role', ['synchronization', 'synchronization_attribute'])
def test_block_dependent_sync_attribute_remains_a_sync_rejection(role):
    from tilesight_for_tilelang.vnext_schema import PrimitiveArgument, PrimitiveCallPayload
    source, _ = source_fixture()
    op = source.bundle.semantic.operations[0]
    payload = op.primitive_payload or PrimitiveCallPayload('test', 'test', ())
    changed = replace(op, primitive_payload=replace(payload, arguments=(
        PrimitiveArgument('policy', role, ('var:block',)),)))
    source.bundle.semantic = replace(source.bundle.semantic,
        operations=(changed, *source.bundle.semantic.operations[1:]))
    result = partition_source_cta_execution(source)
    assert result.status == 'incomplete'
    assert any('block_dependent_synchronization_value' in e for e in result.unresolved)


def source_fixture(*, grid=4, outer=3, inner=2, limit=9, parity=False, state=False):
    f = fixture()
    for name, value in (
        ("zero", 0),
        ("one", 1),
        ("two", 2),
        ("grid", grid),
        ("limit", limit),
    ):
        f.expr(name, "literal", literal=value)
    loops = []
    for name, parent, kind, extent in (
        ("block", "root", "block_binding", grid),
        ("outer", "block", "serial", outer),
    ):
        f.region(name, parent, "loop")
        f.axes.append(
            SemanticAxisFact(
                name,
                name,
                replace(f.source, details={"axis_min": 0}),
                f.occurrence,
                name,
                extent,
                kind,
            )
        )
        f.regions[-1] = replace(f.regions[-1], loop_axis_id=name)
        loops.append(
            SemanticLoopFact(
                "loop:" + name,
                "loop:" + name,
                f.source,
                f.occurrence,
                name,
                name,
                "finite",
                extent,
            )
        )
        f.expr("var:" + name, "var:" + name, details={"bound_axis_fact_id": name})
    f.region("guard", "outer", "branch")
    f.region("active", "guard", "sequence")
    f.region("inner", "active", "loop")
    f.axes.append(
        SemanticAxisFact(
            "inner",
            "inner",
            replace(f.source, details={"axis_min": 0}),
            f.occurrence,
            "inner",
            inner,
            "serial",
        )
    )
    f.regions[-1] = replace(f.regions[-1], loop_axis_id="inner")
    loops.append(
        SemanticLoopFact(
            "loop:inner",
            "loop:inner",
            f.source,
            f.occurrence,
            "inner",
            "inner",
            "finite",
            inner,
        )
    )
    f.expr("scaled", "mul", ("grid", "var:outer"))
    f.expr("tile", "add", ("scaled", "var:block"))
    if parity:
        f.expr("sum", "add", ("var:outer", "var:block"))
        f.expr("parity", "floormod", ("sum", "two"))
        f.expr("guard-expr", "eq", ("parity", "zero"))
    else:
        f.expr("guard-expr", "lt", ("tile", "limit"))
    controls = [
        ControlFact(
            "guard-control",
            "guard-control",
            f.source,
            f.occurrence,
            "conditional_branch",
            "guard",
            condition_expr_id="guard-expr",
            true_region_id="active",
        )
    ]
    f.memory("work", f.region("work", "inner"), "write", "tile", "one")
    if state:
        f.buffers.append(
            replace(
                f.buffers[0],
                id="state",
                stable_id="state",
                scope="local",
                role="workspace",
                shape=(1,),
            )
        )
        f.memory("init", f.region("init"), "write", "zero", "zero")
        f.accesses[-1] = replace(f.accesses[-1], buffer_id="state")
        value = f.memory("state-read", f.region("state-read", "inner"), "read", "zero")
        f.accesses[-1] = replace(f.accesses[-1], buffer_id="state")
        f.expr("increment", "add", (value, "one"))
        f.memory("update", f.region("update", "inner"), "write", "zero", "increment")
        f.accesses[-1] = replace(f.accesses[-1], buffer_id="state")
        controls.append(
            ControlFact(
                "token",
                "token",
                f.source,
                f.occurrence,
                "wait",
                "state-read",
                token_expr_ids=(value,),
            )
        )
        f.regions[0] = replace(f.regions[0], child_ids=("init", "block"))
    op_regions = {operation.region_id: operation.id for operation in f.operations}
    control_regions = {control.region_id: control.id for control in controls}
    f.regions[:] = [
        replace(
            region,
            operation_id=op_regions.get(region.id),
            control_id=control_regions.get(region.id),
        )
        for region in f.regions
    ]
    semantic = replace(f.semantic(), loops=tuple(loops), controls=tuple(controls))
    source = SimpleNamespace(
        bundle=SimpleNamespace(semantic=semantic), graph={"source": "fixture"}
    )
    return source, f


def test_tail_partition_covers_grid_and_records_complete_selected_programs():
    source, _ = source_fixture()
    result = partition_source_cta_execution(source)
    assert result.status == result.coverage_status == "complete"
    assert result.cta_count == 4
    assert tuple(g.member_count for g in result.groups) == (1, 3)
    assert [g.control_selection_counts for g in result.groups] == [
        (("guard-control", 3, 0),),
        (("guard-control", 2, 1),),
    ]
    assert {
        member for group in result.groups for member in group.member_coordinates
    } == {(("block", value),) for value in range(4)}
    assert all(
        g.representative_coordinates == g.member_coordinates[0] for g in result.groups
    )
    assert result.constant_time_axis_bounds == (("outer", 0, 3), ("inner", 0, 2))
    assert all(g.program_fragments for g in result.groups)
    assert "tile" in result.block_dependent_address_expression_ids
    assert result.work_context_status == "block_invariant_declared_work_quantities"
    assert result.cache_context_status == "not_proved"
    assert content_digest(asdict(result))


def test_equal_loop_counts_with_different_selected_coordinates_do_not_merge():
    source, _ = source_fixture(grid=2, outer=2, parity=True)
    result = partition_source_cta_execution(source)
    assert result.status == "complete"
    assert len(result.groups) == 2
    assert (
        result.groups[0].control_selection_counts
        == result.groups[1].control_selection_counts
    )
    assert result.groups[0].execution_signature != result.groups[1].execution_signature
    assert result.groups[0].control_selections != result.groups[1].control_selections


def test_zero_work_ctas_are_members_and_false_branch_has_no_update_fragment():
    source, _ = source_fixture(grid=4, outer=1, limit=1, state=True)
    before = content_digest(source.bundle.semantic)
    result = partition_source_cta_execution(source)
    assert result.status == "complete", result.unresolved
    active, inactive = result.groups
    assert (active.member_count, inactive.member_count) == (1, 3)
    assert not any(region == "active" for region, _, _ in inactive.program_fragments)
    assert any(region == "active" for region, _, _ in active.program_fragments)
    assert set(result.state_update_access_ids) == {"init", "update"}
    assert "state retained across loops" in result.scope
    assert content_digest(source.bundle.semantic) == before


def test_large_inner_loop_is_symbolic_and_does_not_expand_event_instances():
    source, _ = source_fixture(inner=100_000_000)
    result = partition_source_cta_execution(source, max_skeleton_steps=100)
    assert result.status == "complete"
    assert dict(result.statistics)["skeleton_region_visits"] < 100
    assert ("inner", 0, 100_000_000) in result.constant_time_axis_bounds


def test_dynamic_work_quantity_does_not_masquerade_as_context_equivalence():
    source, _ = source_fixture()
    semantic = source.bundle.semantic
    access = replace(
        semantic.accesses[0],
        source=replace(
            semantic.accesses[0].source,
            details={"region_shape_expr_ids": ("var:block",)},
        ),
    )
    source.bundle.semantic = replace(semantic, accesses=(access,))
    result = partition_source_cta_execution(source)
    assert result.status == "complete"
    assert tuple(g.member_count for g in result.groups) == (1, 3)
    assert result.work_context_status == "requires_member_work_proof"
    assert result.block_dependent_work_expression_ids == ("var:block",)


@pytest.mark.parametrize(
    "mode", ["sync", "state", "self_init", "unknown_guard", "dynamic_loop"]
)
def test_unproved_structural_values_return_incomplete(mode):
    source, f = source_fixture(state=True)
    semantic = source.bundle.semantic
    if mode == "sync":
        semantic = replace(
            semantic,
            controls=tuple(
                replace(c, token_expr_ids=("var:block",)) if c.id == "token" else c
                for c in semantic.controls
            ),
        )
    elif mode in {"state", "self_init"}:
        root = "var:block" if mode == "state" else "increment"
        semantic = replace(
            semantic,
            accesses=tuple(
                replace(a, value_root_id=root) if a.id == "init" else a
                for a in semantic.accesses
            ),
        )
    elif mode == "unknown_guard":
        f.expr("unknown", "var:missing")
        semantic = replace(
            semantic,
            expressions=tuple(f.expressions),
            controls=tuple(
                replace(c, condition_expr_id="unknown")
                if c.id == "guard-control"
                else c
                for c in semantic.controls
            ),
        )
    else:
        semantic = replace(
            semantic,
            loops=tuple(
                replace(l, trip_count=None, trip_count_expr_id="var:block")
                if l.axis_id == "inner"
                else l
                for l in semantic.loops
            ),
        )
    source.bundle.semantic = semantic
    result = partition_source_cta_execution(source)
    assert result.status == "incomplete", mode
    assert result.unresolved
    assert not result.groups


def test_domain_and_skeleton_budgets_report_incomplete():
    source, _ = source_fixture()
    assert (
        "cta_domain_enumeration_limit"
        in partition_source_cta_execution(source, max_ctas=2).unresolved
    )
    assert (
        "cta_control_skeleton_limit"
        in partition_source_cta_execution(source, max_skeleton_steps=1).unresolved
    )


def test_source_and_input_context_identity_are_preserved():
    source, _ = source_fixture()
    result = partition_source_cta_execution(source)
    assert result.semantic_digest == content_digest(source.bundle.semantic)
    assert result.schedule_digest == content_digest(source.graph)
    assert result.grid_digest == content_digest(result.grid_axis_domains)
    resolver = WorkloadValueResolver(source.bundle.semantic, {"provided": 7})
    bound = partition_source_cta_execution(source, resolver=resolver)
    assert bound.context_digest != result.context_digest
    with pytest.raises(ValueError, match="source identity"):
        partition_source_cta_execution(
            source, resolver=WorkloadValueResolver(replace(source.bundle.semantic))
        )
