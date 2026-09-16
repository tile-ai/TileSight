"""Finite scalar state retains source order, actor identity and old views."""
from dataclasses import replace
import json
import pytest

from tests.test_workload_values import fixture
from tilesight_for_tilelang.contracts.schema.semantic import ControlFact, SemanticAxisFact, VariableDefinitionFact
from tilesight_for_tilelang.model.values.finite_state import FiniteScalarState
from tilesight_for_tilelang.model.values.resolver import WorkloadValueResolver


def state_fixture():
    f = fixture()
    f.buffers[0] = replace(f.buffers[0], name="arbitrary_integer", shape=(1,), scope="local", source=f.source)
    f.expr("zero", "literal", literal=0)
    f.expr("one", "literal", literal=1)
    f.expr("three", "literal", literal=3)
    f.memory("init", f.region("init"), "write", "zero", "zero")
    read = f.memory("current", f.region("load"), "read", "zero")
    f.expr("next", "add", (read, "one"))
    f.expr("slot", "floormod", (read, "three"))
    f.memory("update", f.region("update"), "write", "zero", "next")
    control = ControlFact("use", "use", f.source, f.occurrence, "wait", "load", token_expr_ids=("slot",))
    semantic = replace(f.semantic(), controls=(control,))
    return f, semantic, WorkloadValueResolver(semantic)


def test_nested_iteration_updates_keep_before_views_and_actor_isolation():
    _, semantic, resolver = state_fixture()
    first, second = (FiniteScalarState(resolver, actor) for actor in ("a", "b"))
    init, _, update = semantic.operations
    first.apply(init, {})
    second.apply(init, {})
    views, slots = [], []
    for _outer in range(3):
        for _inner in range(4):
            view = first.view()
            views.append(view)
            slots.append(resolver.with_finite_state(view).evaluate("slot", "load").exact)
            first.apply(update, {})
    assert slots == [0, 1, 2] * 4
    assert [resolver.with_finite_state(v).evaluate("value:current", "load").exact for v in views] == list(range(12))
    assert resolver.with_finite_state(second.view()).evaluate("value:current", "load").exact == 0
    assert len(first.writes) == 13  # Sparse deltas, no copied per-event state maps.


def test_unknown_update_does_not_fall_back_to_earlier_literal_store():
    f, _, _ = state_fixture()
    f.expr("missing", "var:missing_runtime_value")
    f.accesses[-1] = replace(f.accesses[-1], value_root_id="missing")
    semantic = replace(f.semantic(), controls=(ControlFact("use", "use", f.source, f.occurrence, "wait", "load", token_expr_ids=("slot",)),))
    resolver = WorkloadValueResolver(semantic)
    state = FiniteScalarState(resolver, "actor")
    state.apply(semantic.operations[0], {})
    before = state.view()
    state.apply(semantic.operations[-1], {})
    assert resolver.with_finite_state(before).evaluate("slot", "load").exact == 0
    assert resolver.with_finite_state(state.view()).evaluate("slot", "load").exact is None


def test_uninitialized_state_and_unexecuted_branch_remain_distinct():
    _, semantic, resolver = state_fixture()
    state = FiniteScalarState(resolver, "actor")
    assert resolver.with_finite_state(state.view()).evaluate("value:current", "load").reason == "uninitialized_finite_scalar_state"
    state.apply(semantic.operations[0], {})
    # An inactive branch never calls apply; the enclosing loop does not reset.
    for enabled in (True, False, True, False):
        if enabled:
            state.apply(semantic.operations[-1], {})
    assert resolver.with_finite_state(state.view()).evaluate("value:current", "load").exact == 2


def test_let_binding_keeps_definition_time_value_after_later_mutation():
    f, _, _ = state_fixture()
    f.region("bind")
    bind = replace(f.operations[0], id="bind", region_id="bind", access_ids=())
    f.operations.append(bind)
    definition = VariableDefinitionFact("definition", "definition", f.source, f.occurrence,
                                        "display_only", "bind", "value:current", "bind", "bind", None)
    f.definitions.append(definition)
    f.expr("bound", "var:display_only", ("value:current",), definition="definition")
    semantic = replace(f.semantic(), controls=(ControlFact("use", "use", f.source, f.occurrence, "wait", "load", token_expr_ids=("bound",)),))
    resolver = WorkloadValueResolver(semantic)
    state = FiniteScalarState(resolver, "actor")
    state.apply(semantic.operations[0], {})
    state.apply(bind, {})
    state.apply(semantic.operations[2], {})
    query = resolver.with_finite_state(state.view())
    assert query.evaluate("bound", "load").exact == 0
    assert query.evaluate("value:current", "load").exact == 1


def test_actor_view_rejects_lane_varying_private_assignment():
    f, _, _ = state_fixture()
    f.axes.append(SemanticAxisFact("lane", "lane", replace(f.source, details={"axis_min": 0}),
                                   f.occurrence, "different_name", 2, "thread_binding", binding_tag="threadIdx.x"))
    f.expr("thread", "var:thread", details={"bound_axis_fact_id": "lane"})
    f.accesses[0] = replace(f.accesses[0], value_root_id="thread")
    semantic = replace(f.semantic(), controls=(ControlFact("use", "use", f.source, f.occurrence, "wait", "load", token_expr_ids=("slot",)),))
    resolver = WorkloadValueResolver(semantic)
    state = FiniteScalarState(resolver, "actor", ("lane",), ((0,), (1,)))
    state.apply(semantic.operations[0], {"lane": 0})
    assert state.writes[0].reason == "nonuniform_finite_scalar_state"
    assert resolver.with_finite_state(state.view()).evaluate("slot", "load").exact is None


def test_address_wrapper_reuses_exact_before_state_value():
    f, _, _ = state_fixture()
    f.expr("address", "address.from_value", ("value:current",))
    semantic = replace(f.semantic(), controls=(ControlFact("use", "use", f.source, f.occurrence, "wait", "load", token_expr_ids=("address",)),))
    resolver = WorkloadValueResolver(semantic)
    state = FiniteScalarState(resolver, "actor")
    state.apply(semantic.operations[0], {})
    assert resolver.with_finite_state(state.view()).evaluate("address", "load").exact == 0


def test_sparse_history_contract_roundtrip_and_invalid_actor_point():
    from tests.test_source_synchronization import ready_fixture
    from tilesight_for_tilelang.model.graph.synchronization import build_source_synchronization_plan
    from tilesight_for_tilelang.contracts.source.synchronization import SourceSynchronizationPlan, validate_synchronization_plan
    from tilesight_for_tilelang.contracts.source.finite_state import FiniteStatePoint, FiniteScalarWrite
    sync = build_source_synchronization_plan(ready_fixture().source_dag())
    action = sync.actions[0]
    record = FiniteScalarWrite(action.actor_id, 1, "test_buffer", "buffer", 2,
                               action.source_fact_id, action.region_id, ())
    point = FiniteStatePoint(action.id, action.actor_id, 1)
    proved = replace(sync, state_writes=(record,), state_points=(point,))
    assert SourceSynchronizationPlan.from_payload(json.loads(json.dumps(proved.payload()))) == proved
    with pytest.raises(ValueError, match="before-state point"):
        validate_synchronization_plan(replace(proved, state_points=(replace(point, actor_id="other"),)))
    payload = sync.payload()
    del payload["state_writes"], payload["state_points"]
    assert SourceSynchronizationPlan.from_payload(payload) == sync


def test_source_walk_runs_nested_updates_and_skips_inactive_outer_branch():
    from types import SimpleNamespace
    from tilesight_for_tilelang.model.graph.synchronization import _Builder
    from tilesight_for_tilelang.contracts.source.synchronization import ActorThreadDomain
    from tilesight_for_tilelang.contracts.schema.graph import ResolvedPhase
    from tests.test_vnext_phase0_contracts import _valid_bundle
    f, _, _ = state_fixture()
    for name, extent in (("outer", 3), ("inner", 4)):
        f.axes.append(SemanticAxisFact(name, name, replace(f.source, details={"axis_min": 0}),
                                      f.occurrence, name, extent, "serial"))
    f.expr("outer_value", "var:outer", details={"bound_axis_fact_id": "outer"})
    f.expr("two", "literal", literal=2)
    f.expr("enabled", "lt", ("outer_value", "two"))
    template = f.regions[0]
    regions = (
        replace(template, child_ids=("init", "outer_region")),
        replace(f.regions[1], operation_id="op:init"),
        replace(template, id="outer_region", parent_id="root", kind="loop", loop_axis_id="outer", child_ids=("guard",)),
        replace(template, id="guard", parent_id="outer_region", kind="branch", control_id="guard", child_ids=("inner_region",)),
        replace(template, id="inner_region", parent_id="guard", kind="loop", loop_axis_id="inner", child_ids=("load", "update")),
        replace(f.regions[2], parent_id="inner_region", operation_id="op:current"),
        replace(f.regions[3], parent_id="inner_region", operation_id="op:update"),
    )
    semantic = replace(f.semantic(), regions=regions, controls=(
        ControlFact("guard", "guard", f.source, f.occurrence, "conditional_branch", "guard", condition_expr_id="enabled", true_region_id="inner_region"),
        ControlFact("use", "use", f.source, f.occurrence, "wait", "load", token_expr_ids=("slot",)),
    ))
    graph = replace(_valid_bundle().resolved_schedule, phases=tuple(
        ResolvedPhase(op.id, "actor", (op.region_id,), candidate_action_ids=(op.id,)) for op in semantic.operations))
    builder = _Builder(SimpleNamespace(bundle=SimpleNamespace(semantic=semantic), graph=graph), {}, 1000)
    builder.domains.append(ActorThreadDomain("actor", (), ((),), ()))
    builder.current_state = FiniteScalarState(builder.resolver, "actor")
    seen = []
    for _, fact, region, coordinates, _participants in builder.walk("root", "actor", {}):
        if fact == "op:current":
            seen.append((dict(coordinates), builder.exact("value:current", region, coordinates)))
    assert [value for _, value in seen] == list(range(8))
    assert seen[4][0] == {"outer": 1, "inner": 0}
    assert len(builder.current_state.writes) == 9


@pytest.mark.parametrize("role", ["control", "sync", "extent", "scalar"])
def test_primitive_argument_only_scalar_dependency_tracks_updates(role):
    from tilesight_for_tilelang.contracts.schema.semantic import PrimitiveArgument, PrimitiveCallPayload

    _, semantic, _ = state_fixture()
    use = replace(semantic.operations[1], primitive_payload=PrimitiveCallPayload(
        "test/finite-input/v1", "test.primitive",
        (PrimitiveArgument("arbitrary_parameter", role, value_expr_ids=("slot",)),),
    ))
    semantic = replace(semantic, controls=(), operations=(semantic.operations[0], use, semantic.operations[2]))
    resolver = WorkloadValueResolver(semantic)
    state = FiniteScalarState(resolver, "actor")
    assert state.active and state.buffer_ids == {"buf"}
    state.apply(semantic.operations[0], {})
    before = state.view()
    for _outer in range(2):
        for _inner in range(2):
            state.apply(semantic.operations[2], {})
    assert resolver.with_finite_state(before).evaluate("slot", use.region_id).exact == 0
    assert resolver.with_finite_state(state.view()).evaluate("slot", use.region_id).exact == 1
    assert len(state.writes) == 5


def test_primitive_clear_flag_uses_before_state_without_tracking_accumulator_values():
    from tilesight_for_tilelang.contracts.schema.semantic import PrimitiveArgument, PrimitiveCallPayload
    from tilesight_for_tilelang.model.queries.access_effects import instance_access_kind

    f, _, _ = state_fixture()
    f.buffers.append(replace(f.buffers[0], id="matrix", shape=(64, 256), dtype="float32", scope="fragment"))
    f.memory("accumulator", f.region("mma"), "read_write", "zero")
    f.accesses[-1] = replace(f.accesses[-1], buffer_id="matrix", index_root_ids=("zero", "zero"), region_shape=(64, 256))
    f.expr("clear", "eq", ("value:current", "zero"))
    f.operations[-1] = replace(f.operations[-1], kind="contraction", primitive_payload=PrimitiveCallPayload(
        "test/wgmma/v1", "tl.tileop.wgmma_gemm", (
            PrimitiveArgument("accumulator", "read_write", semantic_fact_ids=("accumulator",)),
            PrimitiveArgument("clear_accum", "control", value_expr_ids=("clear",)),
        ),
    ))
    semantic = replace(f.semantic(), controls=())
    resolver = WorkloadValueResolver(semantic)
    state = FiniteScalarState(resolver, "actor")
    assert state.buffer_ids == {"buf"} and not state.definition_ids
    state.apply(semantic.operations[0], {})
    access, operation = semantic.accesses[-1], semantic.operations[-1]
    assert instance_access_kind(access, operation, resolver.with_finite_state(state.view())) == "write"
    state.apply(semantic.operations[2], {})
    assert instance_access_kind(access, operation, resolver.with_finite_state(state.view())) == "read_write"
    state.apply(operation, {})
    assert len(state.writes) == 2  # No accumulator numeric-state replay.


def test_access_predicate_only_scalar_dependency_is_a_control_root():
    _, semantic, _ = state_fixture()
    semantic = replace(semantic, controls=(), accesses=tuple(
        replace(access, predicate_expr_id="slot") if access.id == "current" else access
        for access in semantic.accesses
    ))
    resolver = WorkloadValueResolver(semantic)
    state = FiniteScalarState(resolver, "actor")
    assert state.buffer_ids == {"buf"}
    state.apply(semantic.operations[0], {})
    state.apply(semantic.operations[2], {})
    assert resolver.with_finite_state(state.view()).evaluate("slot", "load").exact == 1
