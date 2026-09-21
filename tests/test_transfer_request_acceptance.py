"""Intent fallback preserves context checks and rejects missing Work contracts."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from tests.test_source_synchronization import ready_fixture
from tilesight_for_tilelang.contracts.schema import PrimitiveArgument, SemanticAxisFact
from tilesight_for_tilelang.model.graph.transfer_requests import request_gap, unproved_transfer_requests
from tilesight_for_tilelang.model.graph.synchronization import build_source_synchronization_plan
from tilesight_for_tilelang.model.semantics.catalog.tma import tma_arrival_arguments


def request_fixture(kind="tma"):
    f = ready_fixture()
    f.append(0, "request", "tl.tileop.tma_copy" if kind == "tma" else "tl.tileop.copy", operation=True)
    op = f.ops[-1]
    attribute = "emit_arrive" if kind == "tma" else "no_implicit_async_commit_wait"
    f.ops[-1] = replace(op, primitive_payload=replace(op.primitive_payload, arguments=(
        *op.primitive_payload.arguments, PrimitiveArgument(attribute, "synchronization_attribute", literal=1))))
    return f


def guard_request(f, value=None):
    """Keep an explicit branch in the typed tree, including constant false."""
    template = f.controls[0]
    condition = f.literal(0 if value is None else value)
    if value is None:
        f.exprs[-1] = replace(f.exprs[-1], expression_class="reference", opcode="var:enabled", literal=None)
    r = next(r for r in f.regions if r.id == "r:request")
    f.regions = [replace(x, parent_id="request_guard") if x.id == r.id else
                 replace(x, child_ids=tuple("request_guard" if c == r.id else c for c in x.child_ids))
                 for x in f.regions]
    f.regions.append(replace(r, id="request_guard", stable_id="request_guard", kind="branch",
        operation_id=None, control_id="request_guard", child_ids=(r.id,)))
    f.controls.append(replace(template, id="request_guard", stable_id="request_guard",
        region_id="request_guard", condition_expr_id=condition, true_region_id=r.id, false_region_id=None))


@pytest.mark.parametrize("kind", ["tma", "managed"])
def test_incomplete_request_contracts_are_rejected_with_operation_identity(kind):
    f = request_fixture(kind)
    expected = "transfer_intent_requires_global_to_shared"
    assert dict(unproved_transfer_requests(f.source_dag()))["request"] == expected
    plan = build_source_synchronization_plan(f.source_dag())
    assert any(expected in reason for reason in plan.unresolved)
    assert not any(a.source_fact_id == "request" for a in plan.actions)
    guard_request(f)
    assert dict(unproved_transfer_requests(f.source_dag()))["request"] == expected
    assert dict(unproved_transfer_requests(f.source_dag(), parameter_bindings={"enabled": 1}))["request"] == expected
    assert unproved_transfer_requests(f.source_dag(), parameter_bindings={"enabled": 0}) == ()


@pytest.mark.parametrize("kind", ["tma", "managed"])
def test_dead_request_preserves_explicit_tma_arrive_and_ordinary_work(kind):
    f = request_fixture(kind)
    guard_request(f, 0)
    source = f.source_dag()
    before = repr(source)
    assert unproved_transfer_requests(source) == ()
    plan = build_source_synchronization_plan(source)
    assert plan.synchronization_status == "complete", plan.unresolved
    assert len([a for a in plan.actions if a.kind == "tma_submit"]) == 2
    assert len(plan.generations) == 1
    assert plan.generations[0].expected_arrivals == 32
    assert repr(source) == before


@pytest.mark.parametrize("extent", [0, "count"])
def test_zero_trip_requests_are_inactive_without_erasing_them(extent):
    f = request_fixture()
    source = f.source_dag()
    semantic = source.bundle.semantic
    r = next(r for r in semantic.regions if r.id == "r:request")
    expression = replace(semantic.expressions[0], id="count", stable_id="count",
                         expression_class="reference", opcode="var:count", operand_ids=(), literal=None)
    axis = SemanticAxisFact("request_loop", "request_loop", replace(r.source, details={
        "axis_min": 0, "extent_expr_id": "count"}), r.occurrence_ids, "step", extent, "serial")
    regions = tuple(replace(x, parent_id="request_loop") if x.id == r.id else
                    replace(x, child_ids=tuple("request_loop" if c == r.id else c for c in x.child_ids))
                    for x in semantic.regions)
    source.bundle.semantic = replace(semantic, axes=(*semantic.axes, axis), expressions=(*semantic.expressions, expression),
        regions=(*regions, replace(r, id="request_loop", stable_id="request_loop", kind="loop",
            operation_id=None, loop_axis_id=axis.id, child_ids=(r.id,))))
    assert unproved_transfer_requests(source, parameter_bindings={"count": 0}) == ()
    if extent != 0:
        assert unproved_transfer_requests(source)
        assert unproved_transfer_requests(source, parameter_bindings={"count": 1})


@pytest.mark.parametrize("new_bindings,scalars", [({"enabled": 1}, None), ({"new": 0}, None), ({}, {"buf": 0})])
def test_prepared_inactive_proof_cannot_be_reused_with_changed_context(new_bindings, scalars):
    f = request_fixture()
    guard_request(f, 0)
    source = f.source_dag()
    semantic = source.bundle.semantic
    source.bundle.semantic = replace(semantic, regions=tuple(replace(r, source=replace(r.source,
        details={**r.source.details, "workload_value_schema": "1", "workload_parameters": {"enabled": 0}}))
        if r.id == semantic.root_region_id else r for r in semantic.regions))
    assert unproved_transfer_requests(source, parameter_bindings={"enabled": 0}) == ()
    gaps = dict(unproved_transfer_requests(source, parameter_bindings=new_bindings, scalar_buffer_values=scalars))
    assert gaps["request"] == "transfer_request_context_requires_reprepare"
    assert set(gaps.values()) == {"transfer_request_context_requires_reprepare"}


@pytest.mark.parametrize("kind", ["tma", "managed"])
def test_periodic_annotation_and_supplied_complete_projection_cannot_bypass_policy(monkeypatch, kind):
    from tilesight_for_tilelang.model.backends.tilesight import periodic, native
    source = request_fixture(kind).source_dag()
    monkeypatch.setattr(periodic, "load_official_tilesight", lambda _: SimpleNamespace(revision="test"))
    monkeypatch.setattr(native, "load_official_tilesight", lambda _: SimpleNamespace(revision="test"))
    # Simulate the old fully-covered annotation route (no finite sync needed).
    monkeypatch.setattr(periodic, "existing_periodic_async_coverage", lambda _: ())
    expected = "transfer_intent_requires_global_to_shared"
    result = periodic.schedule_source_dag(source)
    assert result.status == "unsupported"
    assert f"{expected}:request" in result._source_pipeline_error
    old = SimpleNamespace(status="complete", _source_pipeline=object())
    result = native.model_source_native_latency(source, periodic_projection=old)
    assert result.status == "unsupported"
    assert f"{expected}:request" in result.reason


@pytest.mark.parametrize("spelling", ["LaneX", "lanex"])
def test_external_binding_cannot_hide_other_thread_or_cta_requests(spelling):
    source = request_fixture().source_dag()
    source.bundle.semantic = replace(source.bundle.semantic, axes=tuple(
        replace(a, name="LaneX") if a.kind == "thread_binding" else a for a in source.bundle.semantic.axes))
    gaps = dict(unproved_transfer_requests(source, parameter_bindings={spelling: 999}))
    assert gaps["request"] == "transfer_request_external_axis_binding_unsupported"
    assert set(gaps.values()) == {"transfer_request_external_axis_binding_unsupported"}


@pytest.mark.parametrize("leader", [32, 64, 128])
def test_tma_leader_scope_is_preserved_without_guessing_arrival_count(leader):
    args = tma_arrival_arguments({"leader_scope_threads": leader, "emit_arrive": 1}, lambda x: x)
    assert {a.name: a.literal for a in args} == {"leader_scope_threads": leader, "emit_arrive": 1}
    assert not tma_arrival_arguments({}, lambda x: x)


@pytest.mark.parametrize("leader", [0, -32, 33, True, "32"])
def test_malformed_tma_leader_scope_is_not_accepted(leader):
    with pytest.raises(ValueError, match="leader_scope"):
        tma_arrival_arguments({"leader_scope_threads": leader}, lambda x: x)


@pytest.mark.parametrize("wait", [0, 1])
def test_inactive_managed_request_cannot_change_active_implicit_copy_protocol(wait):
    pytest.importorskip("tilelang")
    import tilelang.language as T
    from tilesight_for_tilelang.model.analysis import build_source_dag

    @T.prim_func
    def kernel(X: T.Tensor((32,), "float32"), Y: T.Tensor((32,), "float32"), enabled: T.int32):
        with T.Kernel(1, threads=32):
            S = T.alloc_shared((32,), "float32")
            if enabled != 0:
                T.copy(X, S, annotations={"no_implicit_async_commit_wait": 1})
            T.async_copy(X, S)
            T.ptx_wait_group(wait)
            T.sync_threads()
            T.copy(S, Y)

    source = build_source_dag(kernel, kernel_id="inactive-managed")
    from tilesight_for_tilelang.model.values.analysis import prepare_source_values
    source, _, _ = prepare_source_values(source, {"enabled": 0})
    assert any(request_gap(op) for op in source.bundle.semantic.operations)
    assert not unproved_transfer_requests(source)
    sync = build_source_synchronization_plan(source)
    if wait == 0:
        assert sync.synchronization_status == "complete", sync.unresolved
        assert len([a for a in sync.actions if a.kind == "cp_async_submit_group"]) == 1
    else:
        assert any("unsupported_cp_async_wait_scope_or_limit" in r for r in sync.unresolved)


def test_empty_commit_without_managed_request_is_a_legal_ordinal():
    pytest.importorskip("tilelang")
    import tilelang.language as T
    from tilesight_for_tilelang.model.analysis import build_source_dag

    @T.prim_func
    def kernel(X: T.Tensor((32,), "float32"), Y: T.Tensor((32,), "float32")):
        with T.Kernel(1, threads=32):
            S = T.alloc_shared((32,), "float32")
            T.ptx_commit_group()
            T.ptx_commit_group()
            T.ptx_wait_group(1)
            T.copy(X, S)
            T.copy(S, Y)

    sync = build_source_synchronization_plan(build_source_dag(kernel, kernel_id="empty-commit"))
    assert sync.synchronization_status == "complete", sync.unresolved
    assert len([a for a in sync.actions if a.kind == "cp_async_commit_group"]) == 2


def test_dead_tma_request_does_not_force_ordinary_copy_into_async_native_route():
    import os
    root = os.environ.get("TILESIGHT_SOURCE_ROOT")
    if not root:
        pytest.skip("pinned TileSight required")
    pytest.importorskip("tilelang")
    import tilelang.language as T
    from tilesight_for_tilelang.model.analysis import build_source_dag
    from tilesight_for_tilelang.model.values.analysis import prepare_source_values
    from tilesight_for_tilelang.model.graph.synchronization import asynchronous_source_requirements
    from tilesight_for_tilelang.model.backends.tilesight.native import model_source_native_latency

    @T.prim_func
    def kernel(X: T.Tensor((32,), "float32"), Y: T.Tensor((32,), "float32"), enabled: T.int32):
        with T.Kernel(1, threads=32):
            S = T.alloc_shared((32,), "float32")
            B = T.alloc_barrier([1])
            if enabled != 0:
                T.tma_copy(X, S, barrier=B[0], annotations={"emit_arrive": 1})
            T.copy(X, S)
            T.copy(S, Y)

    source, bindings, _ = prepare_source_values(build_source_dag(kernel, kernel_id="dead-tma"), {"enabled": 0})
    assert any(request_gap(op) for op in source.bundle.semantic.operations)
    assert not asynchronous_source_requirements(source, parameter_bindings=bindings)
    result = model_source_native_latency(source, source_root=root, parameter_bindings=bindings)
    assert result.status == "complete", result.reason
