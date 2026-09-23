"""One fresh source/Work/census/representative proof shared by S3 and S4.

No TileSight costs or per-CTA graph loop: a test process prepares this once.
"""
from contextlib import ExitStack
from functools import lru_cache
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

CASE_ID = "attention_persistent_b1_h32_s2048_d128_fp16"


@lru_cache(maxsize=None)
def anchor_primfunc(case_id):
    from tilelang.jit import JITImpl
    from experiments.reproducers.gate_dag_lowering_stage1_semantics import _primfunc, _resolve_symbol

    manifest = json.loads((Path(__file__).resolve().parents[1] /
                          "tests/fixtures/historical-baselines/dag-lowering-anchor-manifest-v1.json").read_text(encoding="utf8"))
    case = next(c for c in manifest["cases"] if c["case_id"] == case_id)
    with ExitStack() as stack:
        stack.enter_context(patch.dict("os.environ", {"V2P_NUM_SMS": "132"}))
        stack.enter_context(patch.object(JITImpl, "compile", side_effect=AssertionError("forbidden compilation")))
        for target in ("tilelang.lower", "tilelang.engine.lower", "torch.cuda.init", "torch.cuda._lazy_init"):
            stack.enter_context(patch(target, side_effect=AssertionError(target)))
        builder = _resolve_symbol(case["factory_symbol"])(*case["factory_args"], **case["factory_kwargs"])
        prim = _primfunc(builder.get_tir(**case["get_tir_kwargs"]))
    assert hashlib.sha256(prim.script().encode()).hexdigest() == case["script_sha256"]
    return prim, case


@lru_cache(maxsize=1)
def persistent_source_analysis():
    from tilesight_for_tilelang.model.analysis import build_source_dag
    from tilesight_for_tilelang.model.values.analysis import prepare_source_values
    from tilesight_for_tilelang.model.work.source import project_source_work
    from tilesight_for_tilelang.model.work.cta_census import count_source_cta_work
    from tilesight_for_tilelang.model.graph.synchronization import build_source_synchronization_plan
    from tilesight_for_tilelang.model.graph.pipeline import complete_source_phase_instances, project_source_event_phases
    from tilesight_for_tilelang.model.graph.pipeline_data import prove_source_pipeline_data

    prim, case = anchor_primfunc(CASE_ID)
    source, _, _ = prepare_source_values(build_source_dag(
        prim, kernel_id=CASE_ID, specialization=case["get_tir_kwargs"]), case["get_tir_kwargs"], {})
    axes = tuple(a.id for a in source.bundle.semantic.axes if a.kind in {"serial", "unrolled"})
    work = project_source_work(source, parameter_bindings=case["get_tir_kwargs"],
                               externally_iterated_axis_ids=axes, lift_periodic_axes=False)
    with patch("tilesight_for_tilelang.model.graph.synchronization.build_source_synchronization_plan",
               side_effect=AssertionError("census must not build graphs")):
        census = count_source_cta_work(source, work=work)
    assert census.status == "complete", census.unresolved
    sync = build_source_synchronization_plan(source, cta_coordinates=dict(census.selected_coordinates), max_events=1_000_000)
    projection, coverage = complete_source_phase_instances(source, sync, project_source_event_phases(source, sync))
    data = prove_source_pipeline_data(source, sync, projection, coverage)
    return SimpleNamespace(prim=prim, source=source, work=work, census=census, sync=sync,
                           projection=projection, coverage=coverage, data=data)
