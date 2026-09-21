"""Intent fallback is a paired model choice, not compiled-copy evidence."""
import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from tests.test_source_synchronization import ready_fixture
from tilesight_for_tilelang.contracts.schema import PrimitiveArgument
from tilesight_for_tilelang.contracts.source.synchronization import SourceSynchronizationPlan
from tilesight_for_tilelang.model.graph.synchronization import build_source_synchronization_plan
from tilesight_for_tilelang.model.graph.transfer_requests import (
    access_transport_choices, resolve_transfer_modeling, report_transfer_modeling,
)


def tma_fixture(*, width=32, first_leader=None, last_leader=None, expected=1):
    f = ready_fixture()
    f.semantic = replace(f.semantic, buffers=(*f.semantic.buffers,
        replace(f.semantic.buffers[0], id="global", stable_id="global", scope="global", role="input", shape=(1,))))
    f.exprs = [replace(e, literal=256 + width) if e.id == "hi0" else e for e in f.exprs]
    annotation = f.annotations[0]
    f.annotations[0] = replace(annotation, value_expr_ids=(f.literal(expected),))
    f.controls = [c for c in f.controls if c.id != "ready"]
    f.regions = [replace(r, child_ids=tuple(c for c in r.child_ids if c != "r:ready"))
                 for r in f.regions if r.id != "r:ready"]
    for name, leader in (("copy0", first_leader), ("copy1", last_leader)):
        template = f.accesses[0]
        ids = (name + ":read", name + ":write")
        f.accesses.extend((
            replace(template, id=ids[0], stable_id=ids[0], buffer_id="global", access_kind="read",
                    index_root_ids=("zero",), region_shape=(1,), requested_transport="tma"),
            replace(template, id=ids[1], stable_id=ids[1], access_kind="write",
                    index_root_ids=("zero",), region_shape=(1,), requested_transport="tma"),
        ))
        arguments = () if leader is None else (PrimitiveArgument("leader_scope_threads", "synchronization_attribute", literal=leader),)
        if name == "copy1":
            arguments += (PrimitiveArgument("emit_arrive", "synchronization_attribute", literal=1),)
        f.ops = [replace(o, access_ids=ids, primitive_payload=replace(o.primitive_payload,
                 arguments=(*o.primitive_payload.arguments, *arguments))) if o.id == name else o for o in f.ops]
    return f


@pytest.mark.parametrize("width", [32, 128])
def test_single_election_group_collects_all_producers_and_roundtrips(width):
    source = tma_fixture(width=width).source_dag()
    plan = resolve_transfer_modeling(source)
    assert [s.operation_id for s in plan.selections] == ["copy0", "copy1"]
    assert all(s.basis == "middle_ir_assumption" and s.device_evidence_status == "not_adopted" for s in plan.selections)
    sync = build_source_synchronization_plan(source)
    assert sync.synchronization_status == "complete", sync.unresolved
    generation, = sync.generations
    assert generation.expected_arrivals == 1
    assert len(generation.async_completion_event_ids) == 2
    action = next(a for a in sync.actions if a.source_fact_id == "copy1")
    assert action.contribution_count == 1
    assert action.arrival_participating_coordinates == ((256,),)
    assert len(action.participating_coordinates) == width
    assert sync.transfer_modeling == plan
    assert SourceSynchronizationPlan.from_payload(json.loads(json.dumps(sync.payload()))) == sync


@pytest.mark.parametrize("slot", [False, True])
def test_predecessor_lane_dependent_payload_or_slot_is_not_covered_by_last_arrival(slot):
    f = tma_fixture()
    if slot:
        f.ops = [replace(o, primitive_payload=replace(o.primitive_payload, arguments=tuple(
            replace(a, value_expr_ids=("lane",)) if a.role == "synchronization" else a
            for a in o.primitive_payload.arguments))) if o.id == "copy0" else o for o in f.ops]
    else:
        f.accesses = [replace(a, index_root_ids=("lane",)) if a.id == "copy0:read" else a for a in f.accesses]
    sync = build_source_synchronization_plan(f.source_dag())
    assert sync.synchronization_status == "incomplete"
    assert any("uniform" in r or "missing_barrier_contract" in r for r in sync.unresolved), sync.unresolved


def test_multi_group_predecessor_cannot_borrow_last_single_group_qualification():
    source = tma_fixture(width=128, first_leader=32, last_leader=128).source_dag()
    sync = build_source_synchronization_plan(source)
    assert any("multiple_or_unaligned_tma_election_groups_not_modeled:copy0" in r for r in sync.unresolved)
    assert not any(a.source_fact_id == "copy1" for a in sync.actions)


def test_expected_arrivals_are_not_actor_thread_count():
    sync = build_source_synchronization_plan(tma_fixture(width=128, expected=128).source_dag())
    assert sync.synchronization_status == "incomplete"
    assert any("expected_count_mismatch:copy1:1/128" in r for r in sync.unresolved)


def test_selector_context_changes_even_when_active_operations_do_not():
    source = tma_fixture().source_dag()
    a = resolve_transfer_modeling(source, parameter_bindings={"n": 1})
    b = resolve_transfer_modeling(source, parameter_bindings={"n": 2})
    assert a.selections == b.selections and a.digest() != b.digest()
    c = resolve_transfer_modeling(source, scalar_buffer_values={"global": 1})
    assert c.binding_context_digest != a.binding_context_digest


def test_unrelated_tma_cost_transport_is_unchanged():
    f = ready_fixture()  # deliberately minimal legacy TMA contract, no copy accesses
    assert not resolve_transfer_modeling(f.source_dag()).selections
    assert access_transport_choices(f.source_dag().bundle.semantic) == {}


def test_report_uses_consumed_plan_and_rejects_different_projection_choices():
    source = tma_fixture().source_dag()
    plan = resolve_transfer_modeling(source)
    result = SimpleNamespace(transfer_modeling=plan)
    assert report_transfer_modeling(source, result)["digest"] == plan.digest()
    with pytest.raises(ValueError, match="input_mismatch"):
        report_transfer_modeling(source, result, SimpleNamespace(transfer_modeling=replace(plan, binding_context_digest="0" * 64)))


@pytest.mark.parametrize("extent", [1, 2])
def test_degenerate_other_axes_and_tag_based_identity(extent):
    f = tma_fixture()
    axis = f.semantic.axes[0]
    f.semantic = replace(f.semantic, axes=(*f.semantic.axes,
        replace(axis, id="Y", stable_id="Y", name="tn", binding_tag="threadIdx.y", extent=extent),
        replace(axis, id="Z", stable_id="Z", name="tz", binding_tag="threadIdx.z", extent=1)))
    sync = build_source_synchronization_plan(f.source_dag())
    if extent == 1:
        assert sync.synchronization_status == "complete", sync.unresolved
        action = next(a for a in sync.actions if a.source_fact_id == "copy1")
        assert action.arrival_participating_coordinates == ((256, 0, 0),)
    else:
        assert sync.synchronization_status == "incomplete"
        assert any("thread_domain_unsupported" in r for r in sync.unresolved)


def test_bundled_arrival_does_not_replace_wait():
    f = tma_fixture()
    removed = {c.region_id for c in f.controls if c.control_identity == "tl.mbarrier_wait_parity"}
    f.controls = [c for c in f.controls if c.region_id not in removed]
    f.regions = [replace(r, child_ids=tuple(c for c in r.child_ids if c not in removed))
                 for r in f.regions if r.id not in removed]
    sync = build_source_synchronization_plan(f.source_dag())
    assert sync.synchronization_status == "incomplete"
    assert any("unwaited_tma_generation" in r for r in sync.unresolved)


def test_copy_choice_survives_cold_json_html_and_perfetto(tmp_path):
    from tests.test_source_report_rendering import payload
    from tilesight_for_tilelang.report import build_report_view_model, render_report_html
    from tilesight_for_tilelang.report.perfetto import build_perfetto_trace
    from tilesight_for_tilelang.contracts.results.source import validate_source_report_payload
    plan = resolve_transfer_modeling(tma_fixture().source_dag())
    data = payload()
    data['report_facts'] = {'transfer_modeling':plan.payload()}
    data['tilesight_native_latency']['transfer_modeling'] = plan.payload()
    data = json.loads(json.dumps(data))
    view = build_report_view_model(data)
    assert any(t.name == 'transfer_modeling' and len(t.rows) == 2 for t in view.tables)
    html = render_report_html(data, tmp_path / 'copy.html').read_text(encoding='utf-8')
    assert 'middle_ir_assumption' in html and 'no_reliable_per_op_device_evidence' in html
    trace = build_perfetto_trace(data)
    assert trace['tilesight']['transfer_modeling']['digest'] == plan.digest()
    assert plan.assumptions[0] in trace['tilesight']['assumptions']
    data['tilesight_native_latency']['transfer_modeling']['digest'] = 'forged'
    with pytest.raises(ValueError, match='digest'):
        validate_source_report_payload(data)


@pytest.mark.parametrize("shape", [(1,), (2, 16)])
@pytest.mark.parametrize("managed", [False, True])
def test_fallback_rejects_unproved_storage_alias_even_with_distinct_buffer_ids(shape, managed):
    f = tma_fixture()
    original = f.semantic.buffers[0]
    shared_source = replace(original.source, details={**original.source.details, "storage_identity": "same-allocation"})
    f.semantic = replace(f.semantic, buffers=(
        replace(original, source=shared_source), *f.semantic.buffers[1:],
        replace(original, id="alias-view", stable_id="alias-view", shape=shape, source=shared_source)))
    if managed:
        f.ops = [replace(o, call_identity="tl.tileop.copy", primitive_payload=replace(o.primitive_payload, call_identity="tl.tileop.copy",
            arguments=(PrimitiveArgument("no_implicit_async_commit_wait", "synchronization_attribute", literal=1),)))
            if o.id in {"copy0", "copy1"} else o for o in f.ops]
        f.accesses = [replace(a, requested_transport="cp_async") if a.id.startswith("copy") else a for a in f.accesses]
    plan = resolve_transfer_modeling(f.source_dag())
    assert all(s.reason == "transfer_storage_alias_mapping_unproved" for s in plan.active)
    sync = build_source_synchronization_plan(f.source_dag())
    assert sync.synchronization_status == "incomplete"
    assert not sync.actions


def test_cold_report_rejects_different_nested_sync_choice_with_valid_local_digest():
    from tests.test_source_report_rendering import payload
    from tilesight_for_tilelang.contracts.results.source import validate_source_report_payload
    source = tma_fixture().source_dag()
    plan = resolve_transfer_modeling(source)
    sync = build_source_synchronization_plan(source)
    other = replace(plan, binding_context_digest="0" * 64)
    sync = replace(sync, transfer_modeling=other, actions=tuple(replace(a,
        evidence_ids=tuple("transfer-selection:" + other.digest() if e.startswith("transfer-selection:") else e
                           for e in a.evidence_ids)) for a in sync.actions))
    data = payload()
    data['report_facts'] = {'transfer_modeling': plan.payload()}
    data['tilesight_periodic']['transfer_modeling'] = plan.payload()
    data['tilesight_periodic']['source_pipeline'] = {'costs': {
        'schema_version': 'source-pipeline-official-cost/v1', 'synchronization': sync.payload()}}
    with pytest.raises(ValueError, match='synchronization choice mismatch'):
        validate_source_report_payload(json.loads(json.dumps(data)))
