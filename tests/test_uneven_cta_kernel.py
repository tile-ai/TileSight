"""Python/get_tir -> Work census -> the selected CTA's real official DAG."""
import json
import os
import time
from collections import Counter

import pytest


def test_real_uneven_kernel_selects_interior_heaviest_cta(monkeypatch, record_property):
    pytest.importorskip("tilelang")
    if not os.environ.get("TILESIGHT_SOURCE_ROOT"):
        pytest.skip("requires fixed official TileSight source")
    from tilelang.jit import JITImpl
    from tests.uneven_cta_kernel import build_uneven_cta_kernel
    from tilesight_for_tilelang.model.api import profile_source_primfunc
    from tilesight_for_tilelang.model.graph import synchronization
    from tilesight_for_tilelang.model.backends.tilesight import source_pipeline_costs
    from tilesight_for_tilelang.report.analysis import build_analysis

    def forbidden(*a, **kw):
        pytest.fail("analysis must not compile/lower/initialize a GPU")
    monkeypatch.setattr(JITImpl, "compile", forbidden)
    for name in ("tilelang.lower", "tilelang.engine.lower", "torch.cuda.init", "torch.cuda._lazy_init"):
        monkeypatch.setattr(name, forbidden)
    calls = Counter()
    for owner, name in (
        (synchronization, "build_source_synchronization_plan"),
        (source_pipeline_costs, "assemble_finite_source_pipeline_dag"),
        (source_pipeline_costs, "bind_source_operation_costs"),
        (source_pipeline_costs, "bind_source_memory_costs"),
    ):
        original = getattr(owner, name)
        def measured(*args, _original=original, _name=name, **kwargs):
            calls[_name] += 1
            return _original(*args, **kwargs)
        monkeypatch.setattr(owner, name, measured)

    started = time.monotonic()
    prim = build_uneven_cta_kernel().get_tir()
    profile = profile_source_primfunc(prim, kernel_id="uneven_cta_counterexample", model_parameters={})
    record_property("analysis_wall_s", time.monotonic() - started)
    assert profile.status == "complete", profile.periodic._source_pipeline_error
    pipeline = profile.periodic._source_pipeline
    costs = pipeline.costs
    census = costs.representative_workload
    assert census.status == "complete" and len(census.ctas) == 4
    # Independent formula: one 64x64x64 multiply-add per effective iteration.
    expected = [n * 2 * 64**3 for n in (1, 2, 7, 4)]
    assert [r.compute_flops for r in census.ctas] == expected
    selected = census.ctas[2]
    assert census.selected_coordinates == selected.coordinates
    block_axis = next(a.id for a in profile.source_dag.bundle.semantic.axes
                      if a.kind == "block_binding" and a.extent == 4)
    assert dict(selected.coordinates)[block_axis] == 2
    assert costs.synchronization.cta_coordinates == selected.coordinates
    assert set(calls.values()) == {1}, calls
    assert len(calls) == 4
    actual = Counter(n.source_phase_id for n in costs.projection.instances if n.workload_owner)
    assert all(actual[p] == count for p, count in selected.phase_counts)
    native = profile.native.payload()
    assert profile.native.ordered_range_s[0] > 0
    finding = next(f for f in build_analysis({"tilesight_native_latency": native})["findings"]
                   if f["rule_id"] == "cta_compute_work_spread")
    assert finding["status"] == "detected"
    assert finding["metrics"]["max_over_mean_minus_one"] == 1.0
    record_property("kernel_body_s", profile.native.ordered_range_s[0])
    record_property("cta_compute_flops", json.dumps(expected))
    record_property("selected_coordinates", json.dumps(census.selected_coordinates))
    record_property("analysis_call_counts", json.dumps(dict(calls)))
