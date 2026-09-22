"""Finite scheduling has an explicit identity and never manufactures an II."""
import os
from types import SimpleNamespace

import pytest

from tilesight_for_tilelang.model.backends.tilesight.capabilities import (
    load_official_tilesight,
)
from tilesight_for_tilelang.model.backends.tilesight.source_pipeline_costs import (
    schedule_official_source_pipeline,
)


def test_finite_schedule_payload_has_no_periodic_witness_or_ii():
    if not os.environ.get("TILESIGHT_SOURCE_ROOT"):
        pytest.skip("requires fixed official TileSight source")
    loaded = load_official_tilesight()
    scheduler = loaded.modules["tilesight.fused_op_pipeline_wave.periodic_schedule"]
    dag = scheduler.PeriodicDAG((scheduler.Phase("a", 2e-9, (scheduler.ResourceUse("cuda", 2e-9),)),
                                 scheduler.Phase("b", 3e-9, (scheduler.ResourceUse("cuda", 3e-9),))),
                                (scheduler.Dependency("a", "b"),))
    costs = SimpleNamespace(periodic=None, _finite_dag=dag, projection={"source": "finite_test"},
                             data_proof=SimpleNamespace(ordered_async_relations=(), projection_digest="test-projection"),
                             periodic_unavailable_reason="nested_async_time_axes_not_aligned",
                             operation_cost=SimpleNamespace(digest=lambda: "operation"),
                             memory_cost=SimpleNamespace(digest=lambda: "memory"),
                             phase_evidence=("work-timing",),
                             payload=lambda: {"periodic_projection": None})
    schedule = schedule_official_source_pipeline(costs, loaded)
    payload = schedule.payload()
    assert schedule.best_combined_ii_s is schedule.worst_combined_ii_s is None
    assert payload["schedule_kind"] == "finite_source_order_candidate"
    assert payload["search_complete"] is False
    assert payload["best_logical_ii_s"] is payload["logical_iterations_per_period"] is None
    assert "best_periodic_witness" not in payload
    assert payload["report_schedule"]["status"] == "unavailable"
    assert payload["report_schedule"]["unavailable_reason"] == "official_finite_result_has_no_phase_starts"
    assert schedule.candidates[0][0] == "finite_source_order"
    assert schedule.candidates[0][1].makespan_s == pytest.approx(5e-9)
    assert payload["source_order_candidate"]["periodic_unavailable_reason"] == "nested_async_time_axes_not_aligned"
    identity = schedule.identity_payload()
    assert identity["finite_projection_digest"] == costs.data_proof.projection_digest
    assert identity["operation_cost_digest"] == "operation"
    assert identity["memory_cost_digest"] == "memory"
    assert identity["candidate_digests"][0][0] == "finite_source_order"
    assert identity == schedule.identity_payload()


def test_empty_finite_source_uses_explicit_zero_work_boundary():
    if not os.environ.get("TILESIGHT_SOURCE_ROOT"):
        pytest.skip("requires fixed official TileSight source")
    from tilesight_for_tilelang.model.backends.tilesight.source_pipeline import (
        assemble_finite_source_pipeline_dag,
        schedule_finite_source_order_candidate,
    )

    loaded = load_official_tilesight()
    dag = assemble_finite_source_pipeline_dag(loaded, SimpleNamespace(instances=(), edges=()), {})
    result = schedule_finite_source_order_candidate(loaded, dag)
    assert result.makespan_s == 0.0
    assert result.resource_orders == ()
    assert "zero-work completion boundary" in result.scope
    from tests.test_workload_values import fixture
    from tilesight_for_tilelang.model.backends.tilesight.source_pipeline_grid import (
        model_source_pipeline_grid,
    )

    source = SimpleNamespace(bundle=SimpleNamespace(semantic=fixture().semantic()))
    costs = SimpleNamespace(periodic=None, _timings={}, _finite_dag=dag,
        projection=SimpleNamespace(instances=()), phase_evidence=(),
        operation_cost=SimpleNamespace(digest=lambda: "zero-operation"),
        memory_cost=SimpleNamespace(digest=lambda: "zero-memory"))
    schedule = SimpleNamespace(costs=costs, candidates=(("finite_source_order", result),),
                               search_complete=False, payload=lambda: {"zero_work": True},
                               identity_payload=lambda: {"zero_work": True})
    grid = model_source_pipeline_grid(source, loaded, schedule)
    assert grid.status == "complete"
    assert grid.ordered_range_s == (0.0, 0.0)
    assert grid.phase_timings == ()


def test_representative_timing_enters_official_grid_once_without_rescaling(monkeypatch):
    if not os.environ.get("TILESIGHT_SOURCE_ROOT"):
        pytest.skip("requires fixed official TileSight source")
    from dataclasses import dataclass
    from tilesight_for_tilelang.model.backends.tilesight import source_pipeline_grid as module
    from tilesight_for_tilelang.model.backends.tilesight.source_pipeline import FinitePipelineSchedule

    loaded = load_official_tilesight()
    ir = loaded.modules["tilesight.tilesight_new_api.ir"]
    native = loaded.modules["tilesight.tilesight_new_api.native_executor"]
    arch_module = loaded.modules["tilesight.arch.h200_sxm"]
    arch = arch_module.H200_SXM().set_to_microbench()
    arch.sm_count = 2
    monkeypatch.setattr(arch_module, "H200_SXM", lambda: SimpleNamespace(set_to_microbench=lambda: arch))
    monkeypatch.setattr(module, "source_launch_residency", lambda *a: ((9,), (128,), 2, {"selected_ctas_per_sm": 2}))
    timing = ir.Timing(10e-6, (ir.ResourceTiming("tensor", 6e-6), ir.ResourceTiming("cuda", 3e-6)))
    @dataclass(frozen=True)
    class Row:
        compute_flops: int
        logical_read_bytes: int = 4
        logical_write_bytes: int = 4
    @dataclass(frozen=True)
    class Census:
        ctas: tuple = tuple(Row(n + 1) for n in range(9))
        selected_coordinates: tuple = (("block", 8),)
        assumptions: tuple = ("same pipeline; maximum compute representative",)
    costs = SimpleNamespace(periodic=None, _timings={"n": timing}, _finite_dag={"test": True},
        projection=SimpleNamespace(instances=()), phase_evidence=(), representative_workload=Census(),
        operation_cost=SimpleNamespace(digest=lambda: "operation"),
        memory_cost=SimpleNamespace(digest=lambda: "memory"))
    finite = FinitePipelineSchedule(10e-6, (), (), (), (), 1, 0)
    schedule = SimpleNamespace(costs=costs, candidates=(("finite_source_order", finite),),
        search_complete=False, identity_payload=lambda: {"test": "representative"})
    original = native.model_native
    calls = []
    def record(*args, **kwargs):
        calls.append(args)
        return original(*args, **kwargs)
    monkeypatch.setattr(native, "model_native", record)
    result = module.model_source_pipeline_grid(None, loaded, schedule)
    assert len(calls) == 1
    assert calls[0][3].resident_ctas_per_sm == 2
    assert calls[0][3].multi_cta_policy == "resource_bound"
    assert result.ordered_range_s == pytest.approx((34e-6, 34e-6))
    evidence = result.source_pipeline_evidence
    summary = evidence["grid_summaries"][0]["timing"]
    assert summary["latency"] == 10e-6
    assert {r["resource"]: r["service_time"] for r in summary["resources"]} == {"tensor": 6e-6, "cuda": 3e-6}
    assert evidence["cta_workload_summary"]["mean_flops"] == 5
    assert evidence["cta_workload_summary"]["maximum_flops"] == 9
    assert evidence["cta_workload_summary"]["logical_read_bytes_total"] == 36
    assert "original grid and residency" in evidence["grid_composition_assumption"]
