"""Temporal routing selects one max-compute representative, not 132 graphs."""
from dataclasses import dataclass, replace
from types import SimpleNamespace as NS

import pytest

from tests.source_sync_fixture import empty_source_synchronization
from tilesight_for_tilelang.contracts import content_digest
from tilesight_for_tilelang.model.backends.tilesight import source_pipeline_costs as module
from tilesight_for_tilelang.model.backends.tilesight import source_pipeline_classes as classes
from tilesight_for_tilelang.report.analysis import build_analysis


def test_contextual_route_is_typed_and_does_not_catch_message_strings(monkeypatch):
    marker = object()
    monkeypatch.setattr(classes, "bind_contextual_pipeline_costs", lambda *a, **k: marker)
    def reject(error):
        raise error
    monkeypatch.setattr(module, "_require_uniform_time_counts", reject)
    def bind(error):
        # The routing sentinel still supplies an ordinary request-free source.
        error.bundle = NS(semantic=NS(operations=()))
        return module.bind_official_pipeline_costs(error, None)
    error = module.ContextualCTAExecutionRequired(("loop.extent",))
    error.args = ("arbitrary readable text",)
    assert bind(error) is marker
    with pytest.raises(ValueError):
        bind(ValueError("contextual_execution_required"))


@pytest.mark.parametrize("changed", [None, "semantic_digest", "bound_schedule_digest", "quantity_context_digest",
                                      "work_digest", "externally_iterated_axis_ids", "selected_coordinates", "count"])
def test_selected_cta_reconciles_identity_and_real_work_counts(changed):
    from tests.test_contextual_cta_partition import fixture
    from tests.test_cta_work_census import work_for
    from tilesight_for_tilelang.model.work.cta_census import count_source_cta_work

    source = fixture().source_dag()
    source.quantity_context = None
    work = work_for(source)
    census = count_source_cta_work(source, work=work)
    sync = NS(cta_coordinates=census.selected_coordinates)
    row = next(r for r in census.ctas if r.coordinates == census.selected_coordinates)
    projection = NS(instances=tuple(NS(source_phase_id=p, workload_owner=True)
                                   for p, count in row.phase_counts for _ in range(count)))
    axes = census.externally_iterated_axis_ids
    if changed == "count":
        projection.instances = projection.instances[:-1]
    elif changed is not None:
        census = replace(census, **{changed: "wrong"})
    if changed:
        with pytest.raises(ValueError, match="representative_work_"):
            module._validate_representative_work(source, work, census, sync, projection, axes)
    else:
        module._validate_representative_work(source, work, census, sync, projection, axes)


def test_prepared_work_is_consumed_once_and_one_finite_graph_is_built(monkeypatch):
    from tilesight_for_tilelang.model.backends.tilesight import periodic
    from tilesight_for_tilelang.contracts.schema import KernelPlan, VNEXT_SCHEMA_VERSION

    @dataclass(frozen=True)
    class Projection:
        synchronization_digest: str
        instances: tuple = ()
        edges: tuple = ()

    sync = empty_source_synchronization()
    projection = Projection(content_digest(sync))
    calls = []
    monkeypatch.setattr(module, "project_source_event_phases", lambda *a: projection)
    monkeypatch.setattr(module, "complete_source_phase_instances", lambda *a: (projection, ()))
    monkeypatch.setattr(module, "prove_source_pipeline_data", lambda *a: NS(
        status="complete", unresolved=(), projection_digest=content_digest(projection)))
    monkeypatch.setattr(module, "_validate_representative_work", lambda *a: calls.append("reconcile"))
    monkeypatch.setattr(module, "project_source_work", lambda *a, **k: pytest.fail("must reuse census Work"))
    monkeypatch.setattr(module, "bind_source_operation_costs", lambda *a, **k: (
        calls.append("compute"), NS(phases=()))[1])
    monkeypatch.setattr(module, "bind_source_memory_costs", lambda *a, **k: (
        calls.append("memory"), NS(phases=()))[1])
    monkeypatch.setattr(periodic, "_combine_phase_timing", lambda *a: pytest.fail("empty work"))
    monkeypatch.setattr(module, "assemble_finite_source_pipeline_dag", lambda *a: (
        calls.append("finite"), object())[1])
    # The empty-work cost fixture still supplies the semantic input required
    # by the real transfer selector; no requests and no selector bypass.
    source = NS(observed_inputs=None, graph=NS(phases=()),
                bundle=NS(semantic=KernelPlan(VNEXT_SCHEMA_VERSION, "empty", "root")))
    loaded = NS(source_root="official")
    options = dict(quantity_context={}, synchronization=sync, finite_execution_class=True,
                   external_time_axes=("inner", "outer"), prepared_work=NS(phases=(), domain_ownership=()),
                   representative_workload=object())
    result = module._bind_official_pipeline_costs(source, loaded, **options)
    assert calls == ["reconcile", "compute", "memory", "finite"]
    assert result.source_work is options["prepared_work"]


@pytest.mark.parametrize("sms,residency", [(132, 1), (1, 1), (1, 2), (132, 2)])
@pytest.mark.parametrize("rejection", [None, "independence", "cluster", "observed"])
def test_contextual_binder_builds_only_selected_cta(monkeypatch, sms, residency, rejection):
    from tests.test_contextual_cta_partition import fixture
    from tests.test_cta_work_census import work_for
    from tilesight_for_tilelang.model.graph import cta_memory_independence, synchronization
    from tilesight_for_tilelang.model.backends.tilesight import source_pipeline_grid
    from tilesight_for_tilelang.model.work import source as work_module

    source = fixture().source_dag()
    source.quantity_context = None
    source.observed_inputs = None
    if rejection == "observed":
        source.observed_inputs = object()
    if rejection == "cluster":
        source.bundle = NS(semantic=source.bundle.semantic, device_execution=NS(cluster=(2,)))
    work = work_for(source)
    calls = []
    arch = NS(sm_count=sms)
    loaded = NS(modules={"tilesight.arch.h200_sxm": NS(H200_SXM=lambda: NS(set_to_microbench=lambda: arch))})
    spatial = {"selected_ctas_per_sm": residency}
    monkeypatch.setattr(source_pipeline_grid, "source_launch_residency", lambda *a: ((2,), (32,), residency, spatial))
    @dataclass(frozen=True)
    class Proof:
        status: str = "incomplete" if rejection == "independence" else "complete"
    monkeypatch.setattr(cta_memory_independence, "prove_cta_memory_independence", lambda *a, **k: Proof())
    monkeypatch.setattr(work_module, "project_source_work", lambda *a, **k: (calls.append("work"), work)[1])
    monkeypatch.setattr(synchronization, "build_source_synchronization_plan",
                        lambda *a, **k: (calls.append(k["cta_coordinates"]), "selected-sync")[1])
    monkeypatch.setattr(module, "_bind_official_pipeline_costs", lambda *a, **k: k)
    if rejection:
        reason = {"independence": "cross_cta_access_unproved", "cluster": "singleton_cluster",
                  "observed": "observed_inputs_not_supported"}[rejection]
        with pytest.raises(ValueError, match=reason):
            classes.bind_contextual_pipeline_costs(source, loaded)
        assert calls == []
        return
    result = classes.bind_contextual_pipeline_costs(source, loaded)
    assert calls == ["work", {"cta": 1}]
    assert result["prepared_work"] is work
    assert result["synchronization"] == "selected-sync"
    assert len(result["representative_workload"].ctas) == 2
    assert result["quantity_context"]["source_residency"] == spatial
    assert "all grid work units" in result["quantity_context"]["grid_composition_assumption"]


@pytest.mark.parametrize("times,threshold,status", [
    ((1., 1.5, 2.), .1, "detected"),
    ((1., 1.5, 2.), .5, "not_detected"),
    ((0., 0., 0.), .1, "not_detected"),
])
def test_imbalance_is_configurable_report_only(times, threshold, status):
    payload = {"tilesight_native_latency": {"source_pipeline": {"cta_completion_summary": {
        "minimum_s": times[0], "mean_s": times[1], "maximum_s": times[2], "cta_count": 2,
    }}}}
    result = build_analysis(payload, thresholds={"cta_imbalance_fraction": threshold})
    findings = result["findings"]
    item = next(d for d in findings if d["rule_id"] == "cta_completion_spread")
    assert item["status"] == status


def test_computation_imbalance_does_not_invent_per_cta_times():
    payload = {"tilesight_native_latency": {"source_pipeline": {"cta_workload_summary": {
        "minimum_flops": 10, "mean_flops": 15, "maximum_flops": 20, "cta_count": 2,
    }}}}
    findings = build_analysis(payload)["findings"]
    item = next(d for d in findings if d["rule_id"] == "cta_compute_work_spread")
    assert item["status"] == "detected"
    assert not any(d["rule_id"] == "cta_completion_spread" for d in findings)
