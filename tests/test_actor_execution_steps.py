"""Actor-private state follows source order without duplicating generic Work."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from tests.test_sibling_thread_partitions import sibling_fixture
from tilesight_for_tilelang.model.graph.actor_execution import actor_execution_steps
from tilesight_for_tilelang.model.graph.partition import (
    infer_warp_specialized_partitions, ordered_actor_fragments, partition_thread_coordinates,
)


def test_nested_refinement_keeps_all_fragments_in_the_same_actor():
    semantic = sibling_fixture(((0, 32), (0, 32), (32, 64)))
    expr, region = semantic.expressions[0], semantic.regions[0]
    expressions = (*semantic.expressions,
        replace(expr, id="sixteen", stable_id="sixteen", opcode="literal", literal=16,
                expression_class="literal", operand_ids=()),
        replace(expr, id="half", stable_id="half", opcode="lt", literal=None,
                expression_class="compute", operand_ids=("lane", "sixteen")))
    regions = tuple(replace(r, child_ids=("nested",)) if r.id == "side0" else
                    replace(r, parent_id="yes") if r.id == "op_region0" else r
                    for r in semantic.regions) + (
        replace(region, id="nested", stable_id="nested", kind="branch", parent_id="side0",
                child_ids=("yes", "no"), control_id="nested_control"),
        replace(region, id="yes", stable_id="yes", kind="sequence", parent_id="nested",
                child_ids=("op_region0",)),
        replace(region, id="no", stable_id="no", kind="sequence", parent_id="nested", child_ids=()))
    control = replace(semantic.controls[0], id="nested_control", stable_id="nested_control",
                      region_id="nested", condition_expr_id="half", true_region_id="yes", false_region_id="no")
    semantic = replace(semantic, expressions=expressions, regions=regions,
                       controls=(*semantic.controls, control))
    parts = infer_warp_specialized_partitions(semantic)
    assert len(parts) == 3
    assert tuple(p.region_id for p in ordered_actor_fragments(semantic, parts)[0]) == ("side0", "side1")
    for i, left in enumerate(parts):
        for right in parts[i + 1:]:
            if left.actor_key != right.actor_key:
                assert not set(partition_thread_coordinates(semantic, left)[1]) & set(
                    partition_thread_coordinates(semantic, right)[1])


def state_source(update="constant", fragments=2):
    """Real TIR parser fixture only; no claim of a runnable GPU kernel."""
    pytest.importorskip("tilelang")
    from tvm import tirx
    from tilesight_for_tilelang.model.analysis import build_source_dag
    from tilesight_for_tilelang.model.values.analysis import prepare_source_values

    state = tirx.decl_buffer((1,), "int32", name="state", scope="local")
    shared = tirx.decl_buffer((32,), "float32", name="exchange", scope="shared")
    output = tirx.decl_buffer((32,), "float32", name="output")
    tx, bx, i = (tirx.Var(name, "int32") for name in ("tx", "bx", "i"))
    statements = [tirx.IfThenElse(tx < 32, tirx.BufferStore(state, tirx.const(1), [0]), None)]
    for n in range(fragments - 1):
        value = tirx.const(n + 2) if update == "constant" else state[0] + 1
        statements.extend((
            tirx.BufferStore(state, value, [0]),
            tirx.IfThenElse(tx < 32, tirx.For(i, 0, state[0], tirx.ForKind.SERIAL,
                tirx.BufferStore(shared, tirx.Cast("float32", i), [tx])), None)))
    statements.append(tirx.IfThenElse(tx >= 32,
        tirx.BufferStore(output, shared[tx - 32], [tx - 32]), None))
    body = tirx.SeqStmt(statements)
    for axis, extent, tag in ((tx, 64, "threadIdx.x"), (bx, 1, "blockIdx.x")):
        body = tirx.For(axis, 0, extent, tirx.ForKind.THREAD_BINDING, body,
            thread_binding=tirx.IterVar(None, axis, tirx.IterVar.ThreadIndex, tag))
    prim = tirx.PrimFunc([output.data], body, buffer_map={output.data: output})
    source = build_source_dag(prim, kernel_id="actor-state-test", target_arch="sm_90")
    # Incremental finite-state evaluation is tested at its own public module
    # boundary; static prepare_source_values cannot yet fold this recurrence.
    return prepare_source_values(source, {})[:2] if update == "constant" else (source, {})


@pytest.mark.parametrize("update,fragments,expected", [
    ("constant", 2, [2]), ("constant", 3, [2, 3]),
    ("increment", 2, [2]), ("increment", 3, [2, 3]),
])
def test_finite_consumers_apply_intervening_updates_once(update, fragments, expected):
    from tilesight_for_tilelang.model.graph.synchronization import build_source_synchronization_plan
    from tilesight_for_tilelang.model.work.source import project_source_work
    from tilesight_for_tilelang.model.work.cta_census import count_source_cta_work

    source, bindings = state_source(update, fragments)
    original = repr(source.bundle.semantic)
    sync = build_source_synchronization_plan(source)
    assert sync.synchronization_status == "complete", sync.unresolved
    assert [v.trip_count for v in sync.loop_visits] == expected
    assert [v.executed_iterations for v in sync.loop_visits] == expected
    producer = sync.loop_visits[0].actor_id
    assert [w.value for w in sync.state_writes if w.actor_id == producer] == [1, *expected]
    for visit in sync.loop_visits:
        before = [w for w in sync.state_writes if w.actor_id == producer
                  and w.sequence <= visit.state_sequence]
        assert before[-1].value == visit.trip_count
    axes = tuple(a.id for a in source.bundle.semantic.axes if a.kind in {"serial", "unrolled"})
    work = project_source_work(source, parameter_bindings=bindings,
        finite_region_axis_ids=axes, lift_periodic_axes=False)
    census = count_source_cta_work(source, work=work)
    if update == "increment":
        # Work shape projection still needs static quantities. Do not forge a
        # resolved shape to present finite synchronization as end-to-end support.
        from tilesight_for_tilelang.model.values.analysis import prepare_source_values
        from tilesight_for_tilelang.model.values.resolver import SourceValueError
        with pytest.raises(SourceValueError):
            prepare_source_values(source, {})
        assert census.status == "incomplete"
        assert any("unresolved_work_quantity:" in r for r in census.unresolved)
        assert repr(source.bundle.semantic) == original
        return
    assert census.status == "complete", census.unresolved
    assert dict(census.statistics)["iterations"] == sum(expected)
    generic = {p.id for p in source.graph.phases if p.actor_id == "actor:generic"}
    assert generic
    generic_regions = {r for p in source.graph.phases if p.id in generic for r in p.semantic_region_ids}
    generic_ops = {o.id for o in source.bundle.semantic.operations if o.region_id in generic_regions}
    for operation in generic_ops:
        writes = [w for w in sync.state_writes if w.source_fact_id == operation]
        assert len(writes) == len({w.actor_id for w in writes}) == 2
    for row in census.ctas:
        assert all(count == 1 for phase, count in row.phase_counts if phase in generic)
    assert repr(source.bundle.semantic) == original


def test_view_rejects_unhandled_outer_time_loop():
    semantic = sibling_fixture(((0, 32), (0, 32), (32, 64)))
    axis = replace(semantic.axes[-1], kind="serial", binding_tag=None)
    semantic = replace(semantic, axes=(*semantic.axes[:-1], axis))
    state = SimpleNamespace(definition_ids=set(), buffer_ids=set(), by_operation={})
    with pytest.raises(ValueError, match="ancestor_loop_unhandled"):
        actor_execution_steps(semantic, SimpleNamespace(phases=()), ("side0", "side1"), state=state)


@pytest.mark.parametrize("wrapper_kind", ["branch", "loop"])
def test_tracked_generic_write_cannot_skip_its_control_context(wrapper_kind):
    from tilesight_for_tilelang.model.values.finite_state import FiniteScalarState
    from tilesight_for_tilelang.model.values.resolver import WorkloadValueResolver

    source, _ = state_source()
    semantic = source.bundle.semantic
    generic_regions = {r for p in source.graph.phases if p.actor_id == "actor:generic"
                       for r in p.semantic_region_ids}
    (operation,) = [o for o in semantic.operations if o.region_id in generic_regions]
    leaf = next(r for r in semantic.regions if r.id == operation.region_id)
    wrapper = replace(leaf, id="audit-wrapper", stable_id="audit-wrapper", kind=wrapper_kind,
                      operation_id=None, child_ids=(leaf.id,), control_id=None, loop_axis_id=None)
    regions = tuple(replace(r, parent_id=wrapper.id) if r.id == leaf.id else
                    replace(r, child_ids=tuple(wrapper.id if c == leaf.id else c for c in r.child_ids))
                    if r.id == leaf.parent_id else r for r in semantic.regions)
    if wrapper_kind == "branch":
        control = replace(semantic.controls[0], id="audit-control", stable_id="audit-control",
                          region_id=wrapper.id, true_region_id=leaf.id, false_region_id=None)
        wrapper = replace(wrapper, control_id=control.id)
        semantic = replace(semantic, controls=(*semantic.controls, control))
    else:
        axis = replace(next(a for a in semantic.axes if a.kind == "serial"),
                       id="audit-axis", stable_id="audit-axis")
        wrapper = replace(wrapper, loop_axis_id=axis.id)
        semantic = replace(semantic, axes=(*semantic.axes, axis))
    semantic = replace(semantic, regions=(*regions, wrapper))
    groups = ordered_actor_fragments(semantic, infer_warp_specialized_partitions(semantic))
    group = next(g for g in groups if len(g) > 1)
    resolver = WorkloadValueResolver(semantic)
    axes, members = partition_thread_coordinates(semantic, group[0], resolver)
    state = FiniteScalarState(resolver, group[0].actor_key, axes, members)
    with pytest.raises(ValueError, match="actor_execution_ancestor_(guard|loop)_unhandled"):
        actor_execution_steps(semantic, source.graph, tuple(p.region_id for p in group), state=state)
