"""New source-pipeline entry contracts without invoking a kernel compiler."""

import os
from dataclasses import replace
from types import SimpleNamespace

import pytest

from tests.test_workload_values import fixture
from tilesight_for_tilelang.backends.tilesight_h200.capabilities import (
    load_official_tilesight,
)
from tilesight_for_tilelang.backends.tilesight_h200.source_pipeline_grid import (
    source_launch_residency,
)


@pytest.fixture(scope="module")
def official():
    if not os.environ.get("TILESIGHT_SOURCE_ROOT"):
        pytest.skip("requires pinned official TileSight checkout")
    return load_official_tilesight()


def test_source_residency_is_capacity_based_not_kernel_classification(official):
    f = fixture()
    f.buffers[0] = replace(
        f.buffers[0], scope="dynamic_shared", dtype="float32", shape=(32768,)
    )
    semantic = f.semantic()
    semantic = replace(
        semantic, launch=replace(semantic.launch, grid=(8, 1, 1), block=(128, 1, 1))
    )
    source = SimpleNamespace(bundle=SimpleNamespace(semantic=semantic))
    arch = official.modules["tilesight.arch.h200_sxm"].H200_SXM().set_to_microbench()
    _, _, resident, evidence = source_launch_residency(source, arch)
    assert resident == 1
    assert evidence["shared_bytes"] == 131072
    changed = replace(
        semantic,
        kernel_id="unrelated_name",
        buffers=(replace(semantic.buffers[0], shape=(16384,)),),
    )
    source.bundle.semantic = changed
    assert source_launch_residency(source, arch)[2] == 3
    source.bundle.semantic = replace(
        changed, buffers=(replace(changed.buffers[0], scope="fragment"),)
    )
    assert source_launch_residency(source, arch)[2] == 16


def test_unknown_shared_size_is_not_treated_as_zero(official):
    f = fixture()
    f.buffers[0] = replace(f.buffers[0], scope="shared", shape=("unknown_size",))
    source = SimpleNamespace(bundle=SimpleNamespace(semantic=f.semantic()))
    arch = official.modules["tilesight.arch.h200_sxm"].H200_SXM().set_to_microbench()
    with pytest.raises(ValueError, match="unknown_source_shared_allocation"):
        source_launch_residency(source, arch)


@pytest.mark.parametrize("dtype", ["float8_e4m3fn", "float8_e4m3fnuz", "float8_e5m2", "float8_e5m2fnuz"])
def test_fp8_shared_storage_width_uses_encoding_width_not_suffix(official, dtype):
    f = fixture()
    f.buffers[0] = replace(f.buffers[0], scope="shared", dtype=dtype, shape=(32768,))
    source = SimpleNamespace(bundle=SimpleNamespace(semantic=f.semantic()))
    arch = official.modules["tilesight.arch.h200_sxm"].H200_SXM().set_to_microbench()
    _, _, _, spatial = source_launch_residency(source, arch)
    assert spatial["shared_bytes"] == 32768


def test_approved_pipeline_calls_grid_bridge_not_serial_path(monkeypatch):
    from tests.test_source_synchronization import ready_fixture
    from tilesight_for_tilelang.backends.tilesight_h200 import (
        native,
        source_pipeline_grid,
    )
    from tilesight_for_tilelang.backends.tilesight_h200.periodic import (
        TileSightPeriodicProjection,
    )
    from tilesight_for_tilelang.source_synchronization import (
        periodic_source_context_digest,
    )

    source = ready_fixture().source_dag()
    marker, result = object(), object()
    monkeypatch.setattr(
        native, "load_official_tilesight", lambda *_: SimpleNamespace(revision="test")
    )
    monkeypatch.setattr(
        native,
        "_model_serial_official_bound",
        lambda *a, **k: pytest.fail("serial fallback"),
    )
    seen = []
    monkeypatch.setattr(
        source_pipeline_grid,
        "model_source_pipeline_grid",
        lambda s, loaded, pipeline, *a: (seen.append(pipeline), result)[1],
    )
    projection = TileSightPeriodicProjection(
        "test",
        "test",
        "complete",
        "op",
        "mem",
        (),
        _source_context_digest=periodic_source_context_digest(source, None, None, None),
        _source_pipeline=marker,
    )
    assert (
        native.model_source_native_latency(source, periodic_projection=projection)
        is result
    )
    assert seen == [marker]
    stale = replace(projection, _source_context_digest="stale")
    assert (
        native.model_source_native_latency(source, periodic_projection=stale).status
        == "unsupported"
    )
    assert seen == [marker]


def test_source_candidate_is_deterministic_and_officially_checked(official):
    from tests.test_source_pipeline_periodic import folding_fixture
    from tilesight_for_tilelang.backends.tilesight_h200.source_pipeline import (
        assemble_source_pipeline_dags,
    )
    from tilesight_for_tilelang.backends.tilesight_h200.source_pipeline_costs import (
        source_topological_order_candidate,
    )
    from tilesight_for_tilelang.contracts import content_digest
    from tilesight_for_tilelang.source_pipeline_periodic import fold_source_pipeline

    sync, projection, proof = folding_fixture()
    folded = fold_source_pipeline(sync, projection, proof)
    ir = official.modules["tilesight.tilesight_new_api.ir"]
    scheduler = official.modules["tilesight.fused_op_pipeline_wave.periodic_schedule"]
    timings = {
        n.id: ir.Timing(1e-9, (ir.ResourceTiming(n.actor_id, 1e-9),))
        for n in projection.instances
    }
    finite, template = assemble_source_pipeline_dags(
        official, projection, folded, timings
    )
    costs = SimpleNamespace(
        projection=projection,
        periodic=folded,
        _template_dag=template,
        _finite_dag=finite,
    )
    original = content_digest((projection, template, timings))
    candidate, evidence = source_topological_order_candidate(costs, official)
    assert source_topological_order_candidate(costs, official)[1] == evidence
    for resource, order in candidate.resource_orders.items():
        assert len(order) == len(set(order))
        assert set(order) == {
            p.name
            for p in template.phases
            if any(u.resource == resource for u in p.resources)
        }
    witness = scheduler.evaluate_resource_ordering(template, candidate.resource_orders)
    assert witness.ii > 0
    assert content_digest((projection, template, timings)) == original
    costs.periodic = replace(folded, nodes=folded.nodes[1:])
    with pytest.raises(ValueError, match="cover every periodic node"):
        source_topological_order_candidate(costs, official)


def test_grid_bridge_uses_official_resource_bound(official, monkeypatch):
    from tilesight_for_tilelang.backends.tilesight_h200 import (
        source_pipeline_grid as module,
    )
    from tilesight_for_tilelang.backends.tilesight_h200.source_pipeline import (
        FinitePipelineSchedule,
    )

    ir = official.modules["tilesight.tilesight_new_api.ir"]
    native = official.modules["tilesight.tilesight_new_api.native_executor"]
    frontend = official.modules["tilesight.tilesight_new_api.frontend"]
    regions = official.modules["tilesight.tilesight_new_api.regions"]
    arch = official.modules["tilesight.arch.h200_sxm"].H200_SXM().set_to_microbench()
    # Exercise exactly the public official summary contract, then let its
    # launch model choose full/tail waves. No hand-written wave calculation.
    kernel = frontend.Kernel("summary_contract")
    launch = kernel.launch(
        work_grid=(9,),
        physical_grid=(9,),
        threads=128,
        cluster=(1,),
        residency=2,
        scheduler="static",
        name="main",
    )
    actor = launch.periodic("holder", iterations=1, stages=1).actor("summary")
    timing = ir.Timing(
        10e-6, (ir.ResourceTiming("tensor", 6e-6), ir.ResourceTiming("cuda", 3e-6))
    )
    phase = actor.phase(
        "completion", work=ir.Work("source_finite_cta_summary"), timing=timing
    )
    arch.sm_count = 2
    result = native.model_native(
        kernel.build(),
        regions.PhaseRegion(phase),
        arch,
        native.NativeModelOptions(
            wave_policy="native",
            cost_source="phase_timing",
            boundary_policy="finite_witness",
            resident_ctas_per_sm=2,
            multi_cta_policy="resource_bound",
            liveness_policy="report_static",
            kernel_launch_s=0.0,
            host_dispatch_s=0.0,
        ),
    )
    assert result.kernel_body_s == pytest.approx(34e-6)
    assert result.resident_group_s == pytest.approx(12e-6)
    assert result.tail_wave_s == pytest.approx(10e-6)
    # Reject a corrupted finite summary before calling the official grid API.
    monkeypatch.setattr(
        module, "source_launch_residency", lambda *a: ((9,), (128,), 2, {})
    )
    bad = SimpleNamespace(
        costs=SimpleNamespace(_timings={"n": timing}),
        candidates=(
            ("periodic_best", FinitePipelineSchedule(1e-6, (), (), (), (), 1, 0)),
        ),
    )
    with pytest.raises(ValueError, match="service_exceeds_completion"):
        module.model_source_pipeline_grid(None, official, bad)


def test_file_api_forwards_distinct_source_roots(monkeypatch, tmp_path):
    from dataclasses import dataclass, replace
    from tilesight_for_tilelang import source_profile as module
    from tilesight_for_tilelang.models import EntryArtifact

    seen = {}
    artifact = EntryArtifact(
        "kernel.py",
        "source",
        "builder",
        "args",
        "spec",
        "main",
        "tir",
        "implicit_singleton",
        "package.module",
    )

    def resolve(entry):
        seen["entry"] = entry
        return SimpleNamespace(prim_func="prim", artifact=artifact, builder="builder", ir_module=None)

    @dataclass(frozen=True)
    class Prepared:
        entry: dict
        request: object = None

    def prepare(prim, **kwargs):
        seen["prepare_kwargs"] = kwargs
        return Prepared({})

    def profile(prepared, **kwargs):
        seen["cost_kwargs"] = kwargs
        return module.SourceTileSightProfile("complete", prepared.entry, None, None, None, None)

    monkeypatch.setattr(module, "resolve_kernel_entry", resolve)
    monkeypatch.setattr(module, "prepare_source_primfunc", prepare)
    monkeypatch.setattr(module, "_bind_prepared_request", lambda prepared, request, **kw:
                        replace(prepared, request=request, **kw))
    monkeypatch.setattr(module, "profile_prepared_source", profile)
    root = tmp_path / "kernel_package_root"
    backend = str(tmp_path / "official_tilesight")
    result = module.profile_source_file(
        tmp_path / "kernel.py",
        function="builder",
        factory_args={},
        source_root=root,
        tilesight_source_root=backend,
        input_values={"dimension": 8192},
    )
    assert seen["entry"].source_root == str(root)
    assert seen["cost_kwargs"]["tilesight_source_root"] == backend
    assert seen["prepare_kwargs"]["input_values"] == {"dimension": 8192}
    assert seen["prepare_kwargs"]["builder"] == "builder"
    assert result.entry["source_root"] == str(root.resolve())


@pytest.mark.parametrize(
    "failure", ["metadata_work", "metadata_service", "cost_missing", "duplicate_owner"]
)
def test_cost_binding_rejects_unclosed_accounting(official, monkeypatch, failure):
    from tests.source_sync_fixture import empty_source_synchronization
    from tilesight_for_tilelang.backends.tilesight_h200 import (
        source_pipeline_costs as module,
    )

    ir = official.modules["tilesight.tilesight_new_api.ir"]
    from tilesight_for_tilelang.contracts.schema import KernelPlan, VNEXT_SCHEMA_VERSION
    source = SimpleNamespace(graph=SimpleNamespace(phases=(SimpleNamespace(id="p"),)), observed_inputs=None,
        bundle=SimpleNamespace(semantic=KernelPlan(VNEXT_SCHEMA_VERSION, "cost-test", "root")))
    work = SimpleNamespace(
        phases=(
            SimpleNamespace(
                phase_id="p", operations=("work",) if failure == "metadata_work" else ()
            ),
        )
    )
    zero = ir.Timing(0.0, ())
    cuda = ir.Timing(1e-9, (ir.ResourceTiming("cuda", 1e-9),))
    operation = SimpleNamespace(
        phases=(
            SimpleNamespace(
                phase_id="p",
                status="unsupported" if failure == "cost_missing" else "not_applicable",
                reason="missing cost",
            ),
        ),
        timing_for=lambda _: (
            cuda if failure in {"metadata_service", "duplicate_owner"} else zero
        ),
    )
    memory = SimpleNamespace(
        phases=(SimpleNamespace(phase_id="p", status="not_applicable"),),
        timing_for=lambda _: cuda if failure == "duplicate_owner" else None,
    )
    monkeypatch.setattr(module, "_require_uniform_time_counts", lambda _: None)
    synchronization = empty_source_synchronization()
    monkeypatch.setattr(module, "build_source_synchronization_plan", lambda *a, **k: synchronization)
    monkeypatch.setattr(module, "project_source_event_phases", lambda *a: None)
    monkeypatch.setattr(
        module,
        "complete_source_phase_instances",
        lambda *a: (
            SimpleNamespace(instances=()),
            (SimpleNamespace(phase_id="p", disposition="requires_zero_work_metadata"),),
        ),
    )
    monkeypatch.setattr(module, "prove_source_pipeline_data", lambda *a: None)
    monkeypatch.setattr(module, "fold_source_pipeline", lambda *a: None)
    monkeypatch.setattr(module, "project_source_work", lambda *a, **k: work)
    monkeypatch.setattr(
        module, "bind_source_operation_costs", lambda *a, **k: operation
    )
    monkeypatch.setattr(module, "bind_source_memory_costs", lambda *a, **k: memory)
    monkeypatch.setattr(
        module,
        "assemble_source_pipeline_dags",
        lambda *a: pytest.fail("invalid costs reached DAG"),
    )
    match = (
        "metadata_has_work"
        if failure.startswith("metadata")
        else "source_pipeline_cost_incomplete"
    )
    with pytest.raises(ValueError, match=match):
        module.bind_official_pipeline_costs(source, official)


def test_no_feasible_order_preserves_failure_and_never_serializes(
    official, monkeypatch
):
    from tests.test_source_synchronization import ready_fixture
    from tilesight_for_tilelang.backends.tilesight_h200 import (
        native,
        periodic,
        source_pipeline_costs,
    )

    scheduler = official.modules["tilesight.fused_op_pipeline_wave.periodic_schedule"]
    monkeypatch.setattr(periodic, "load_official_tilesight", lambda *_: official)
    monkeypatch.setattr(native, "load_official_tilesight", lambda *_: official)
    monkeypatch.setattr(
        source_pipeline_costs, "bind_official_pipeline_costs", lambda *a, **k: object()
    )

    def infeasible(*args):
        raise scheduler.NoFeasibleScheduleError("no feasible tested order")

    monkeypatch.setattr(
        source_pipeline_costs, "schedule_official_source_pipeline", infeasible
    )
    monkeypatch.setattr(
        native,
        "_model_serial_official_bound",
        lambda *a, **k: pytest.fail("serial fallback"),
    )
    source = ready_fixture().source_dag()
    result = periodic.schedule_source_dag(source)
    assert result.status == "unsupported"
    assert result.payload()["source_pipeline_error"] == "no feasible tested order"
    assert (
        native.model_source_native_latency(source, periodic_projection=result).status
        == "unsupported"
    )
