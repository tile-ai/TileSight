"""Heterogeneous finite CTA composition has one explicit spatial scope."""
from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from tests.test_cta_execution_partition import source_fixture
from tests.source_sync_fixture import empty_source_synchronization
from tests.test_source_synchronization import ready_fixture
from tilesight_for_tilelang.contracts import content_digest
from tilesight_for_tilelang.model.backends.tilesight import (
    source_pipeline_costs as costs_module,
)
from tilesight_for_tilelang.model.backends.tilesight import (
    source_pipeline_grid as grid_module,
)
from tilesight_for_tilelang.model.backends.tilesight.native import (
    SourceNativeLatencyProjection,
)
from tilesight_for_tilelang.model.backends.tilesight.source_pipeline_classes import (
    PartitionedPipelineCosts,
    PartitionedPipelineSchedule,
    model_partitioned_pipeline_grid,
)
from tilesight_for_tilelang.model.graph.cta_execution import (
    partition_source_cta_execution,
)
from tilesight_for_tilelang.model.graph.periodic_pipeline import PeriodicFoldingGapReason


@dataclass(frozen=True)
class Proof:
    status: str = "complete"


def test_only_nonuniform_branch_enters_class_binder(monkeypatch):
    from tilesight_for_tilelang.model.backends.tilesight import source_pipeline_classes
    marker = object()
    calls = []
    monkeypatch.setattr(source_pipeline_classes, "bind_partitioned_pipeline_costs",
                        lambda *a, **k: (calls.append(k), marker)[1])
    def reject(source):
        raise source
    monkeypatch.setattr(costs_module, "_require_uniform_time_counts", reject)
    def bind(error):
        error.bundle = SimpleNamespace(semantic=SimpleNamespace(operations=()))
        return costs_module.bind_official_pipeline_costs(error, None)
    branch = costs_module.NonuniformCTAPipelineBranch("c")
    assert branch.control_id == "c"
    # Routing is stable even if the human-readable diagnostic changes.
    branch.args = ("different diagnostic wording",)
    assert bind(branch) is marker
    with pytest.raises(ValueError, match="nonuniform_cta_pipeline_branch"):
        bind(ValueError("nonuniform_cta_pipeline_branch:c"))
    with pytest.raises(ValueError, match="quantity_context_stale"):
        bind(ValueError("source_pipeline_quantity_context_stale"))
    with pytest.raises(ValueError, match="nonuniform_source_pipeline_quantity"):
        bind(ValueError("nonuniform_source_pipeline_quantity:x"))
    assert len(calls) == 1


@pytest.mark.parametrize("reason", tuple(PeriodicFoldingGapReason))
@pytest.mark.parametrize("typed", (True, False))
def test_only_typed_folding_gaps_allow_finite_work(monkeypatch, reason, typed):
    sync = empty_source_synchronization()
    projection = SimpleNamespace(instances=())
    monkeypatch.setattr(costs_module, "project_source_event_phases", lambda *a: projection)
    monkeypatch.setattr(costs_module, "complete_source_phase_instances", lambda *a: (projection, ()))
    monkeypatch.setattr(costs_module, "prove_source_pipeline_data", lambda *a: None)
    error = costs_module.PeriodicFoldingCapabilityGap(reason) if typed else ValueError(reason.value)
    if typed:
        error.args = ("different diagnostic wording",)
    def reject(*args):
        raise error
    monkeypatch.setattr(costs_module, "fold_source_pipeline", reject)
    class ReachedWork(Exception):
        pass
    def work(*args, **kwargs):
        raise ReachedWork()
    monkeypatch.setattr(costs_module, "project_source_work", work)
    with pytest.raises(ReachedWork if typed else ValueError) as caught:
        costs_module._bind_official_pipeline_costs(ready_fixture().source_dag(), None,
                                                  quantity_context={}, synchronization=sync)
    if not typed:
        assert caught.value is error


def test_independent_single_wave_uses_max_not_class_sum_or_weighted_mean(monkeypatch):
    source, _ = source_fixture()
    partition = partition_source_cta_execution(source)
    assert len(partition.groups) == 2
    costs = PartitionedPipelineCosts(partition, Proof(), (), {"selected_ctas_per_sm": 1})
    schedule = PartitionedPipelineSchedule(costs, tuple(zip(partition.groups, (7e-9, 11e-9))))
    calls = []
    def model(s, loaded, value, *args):
        calls.append((s, value))
        return SourceNativeLatencyProjection("official", "H200", "complete", "static_grid",
                                            ordered_range_s=(value, value),
                                            source_pipeline_evidence={"official_time": value})
    monkeypatch.setattr(grid_module, "model_source_pipeline_grid", model)
    result = model_partitioned_pipeline_grid(source, None, schedule)
    assert result.ordered_range_s == (11e-9, 11e-9)
    assert [s for s, _ in calls] == [source, source]
    evidence = result.source_pipeline_evidence
    assert evidence["composition"] == "max_independent_single_wave_cta_completion"
    assert sum(c["member_count"] for c in evidence["classes"]) == 4
    assert evidence["critical_class_id"] == partition.groups[1].id
    summary = evidence["cta_completion_summary"]
    assert [g.member_count for g in partition.groups] == [1, 3]
    assert summary["mean_s"] == pytest.approx(10e-9)
    assert summary["maximum_s"] == 11e-9
    assert summary["max_over_mean_minus_one"] == pytest.approx(11 / 10 - 1)


def test_class_payload_has_no_invented_ii():
    partition = partition_source_cta_execution(source_fixture()[0])
    costs = PartitionedPipelineCosts(partition, Proof(), (), {})
    schedule = PartitionedPipelineSchedule(costs, ())
    payload = schedule.payload()
    assert payload["best_combined_ii_s"] is payload["worst_combined_ii_s"] is None
    assert payload["search_complete"] is False
    assert payload["schedule_kind"] == "finite_source_order_classes"


@pytest.mark.parametrize("sms,residency", [(2, 1), (132, 2)])
@pytest.mark.parametrize("complete", [True, False])
def test_proved_partition_routes_multiwave_to_one_representative(monkeypatch, sms, residency, complete):
    from dataclasses import replace
    from tilesight_for_tilelang.model.backends.tilesight import source_pipeline_classes as classes
    from tilesight_for_tilelang.model.graph import cta_execution

    source, _ = source_fixture()
    partition = partition_source_cta_execution(source)
    if not complete:
        partition = replace(partition, status="incomplete")
    monkeypatch.setattr(cta_execution, "partition_source_cta_execution", lambda *a: partition)
    arch = SimpleNamespace(sm_count=sms)
    loaded = SimpleNamespace(modules={"tilesight.arch.h200_sxm": SimpleNamespace(
        H200_SXM=lambda: SimpleNamespace(set_to_microbench=lambda: arch))})
    monkeypatch.setattr(grid_module, "source_launch_residency", lambda *a: ((4,), (32,), residency, {}))
    calls = []
    marker = object()
    monkeypatch.setattr(classes, "bind_contextual_pipeline_costs",
                        lambda *a, **k: (calls.append((a, k)), marker)[1])
    if not complete:
        with pytest.raises(ValueError, match="source_cta_partition_incomplete"):
            classes.bind_partitioned_pipeline_costs(source, loaded)
        assert calls == []
    else:
        assert classes.bind_partitioned_pipeline_costs(source, loaded, parameter_bindings={"n": 1}) is marker
        assert len(calls) == 1
        assert calls[0][1]["parameter_bindings"] == {"n": 1}


@pytest.mark.parametrize("valid_proof", [True, False])
def test_execution_class_uses_finite_before_folding_and_preserves_zero_body_axes(monkeypatch, valid_proof):
    @dataclass(frozen=True)
    class Projection:
        synchronization_digest: str
        instances: tuple = ()
        edges: tuple = ()

    sync = empty_source_synchronization()
    projection = Projection(content_digest(sync))
    proof = SimpleNamespace(status="complete", unresolved=(),
                            projection_digest=content_digest(projection) if valid_proof else "stale")
    monkeypatch.setattr(costs_module, "project_source_event_phases", lambda *a: projection)
    monkeypatch.setattr(costs_module, "complete_source_phase_instances", lambda *a: (projection, ()))
    monkeypatch.setattr(costs_module, "prove_source_pipeline_data", lambda *a: proof)
    monkeypatch.setattr(costs_module, "fold_source_pipeline", lambda *a: pytest.fail("class must not require a periodic template"))
    seen = []
    class ReachedWork(Exception):
        pass
    def work(source, **options):
        seen.append(options["externally_iterated_axis_ids"])
        raise ReachedWork()
    monkeypatch.setattr(costs_module, "project_source_work", work)
    with pytest.raises(ReachedWork if valid_proof else ValueError):
        costs_module._bind_official_pipeline_costs(
            ready_fixture().source_dag(),
            None, quantity_context={}, synchronization=sync,
            finite_execution_class=True, external_time_axes=("outer", "inner"),
        )
    assert seen == [("inner", "outer")] if valid_proof else seen == []
