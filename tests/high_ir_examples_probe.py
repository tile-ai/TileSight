"""Temporary validation probe, not another public model API or case registry."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("case", choices=("gemm", "gqa", "sum", "gelu"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--official", required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    from tools.tileops_cases.model_guard import ModelOnlyGuard
    with ModelOnlyGuard() as guard:
        import tilelang.engine.lower as _unused
        import importlib
        lowering = importlib.import_module("tilelang.engine.lower")
        with patch.object(lowering, "lower_to_host_device_ir", lambda *a, **k: guard.deny("high-IR lower")):
            run(args)


def run(args):
    from tilesight_for_tilelang.contracts import canonical_json
    from tilesight_for_tilelang.contracts.core import KernelEntry
    from tilesight_for_tilelang.model.frontend.entry import resolve_kernel_entry
    from tilesight_for_tilelang.model.frontend.high_ir import prepare_high_ir_source, validate_high_ir_source
    from tilesight_for_tilelang.model.frontend.source_snapshot import snapshot_source_ir
    from tilesight_for_tilelang.model.frontend.device_execution import register_prepared_environment
    from tilesight_for_tilelang.model.input_preparation import prepare_source_inputs
    from tilesight_for_tilelang.model.analysis import build_source_dag
    from tilesight_for_tilelang.model.backends.tilesight.periodic import schedule_source_dag
    from tilesight_for_tilelang.model.backends.tilesight.native import model_source_native_latency
    from tilesight_for_tilelang.model.graph.regions import build_execution_region_plan
    from tests.test_high_ir_preparation import assert_same_bundle_semantics
    root = Path(__file__).resolve().parents[1] / "examples"
    cases = {"gemm": ("gemm-h200-8192-shape.json", "gemm-h200-8192-schedule.json"),
             "gqa": ("gqa-h200-8192.json", None), "sum": ("sum-h200-8192.json", None),
             "gelu": ("gelu-h200-8192.json", None)}
    config, schedule_config = cases[args.case]
    factory = json.loads((root / "configs" / config).read_text())
    schedule = json.loads((root / "configs" / schedule_config).read_text()) if schedule_config else {}
    timings = {}
    def call(name, function, *a, **k):
        t = perf_counter()
        print("START", name, flush=True)
        result = function(*a, **k)
        timings[name] = perf_counter() - t
        print("DONE", name, timings[name], flush=True)
        return result
    start = perf_counter()
    resolved = call("get_tir", resolve_kernel_entry, KernelEntry(str(root / "kernels" / (args.case + ".py")),
        "build_kernel", factory_args=factory, specialization=schedule))
    snapshot = call("snapshot", snapshot_source_ir, resolved.prim_func, builder=resolved.builder,
        ir_module=resolved.ir_module, target={"kind": "cuda", "arch": "sm_90a"})
    source = call("high_source", prepare_high_ir_source, snapshot, kernel_id=args.case,
        specialization=schedule, source_ref=resolved.artifact.canonical_file)
    original = call("original_source", build_source_dag, resolved.prim_func, kernel_id=args.case,
        target_arch=snapshot.target_arch, specialization=schedule, source_ref=resolved.artifact.canonical_file)
    assert_same_bundle_semantics(original.bundle, source.bundle)
    # This comparison uses the same current costs/routing on both inputs. It
    # tests isolation equivalence, not historical whole-path accuracy.
    original = replace(original, source_evidence=snapshot.evidence())
    rows = {}
    for label, item, prim in (("snapshot", source, snapshot.source_prim_func),
                              ("original", original, resolved.prim_func)):
        prepared = call(label + ".inputs", prepare_source_inputs, item, prim,
                        model_parameters=factory, construction_parameters=True)
        item = prepared.source_dag
        validate_high_ir_source(item, snapshot)
        register_prepared_environment(item, prepared.parameters, prepared.buffer_shapes)
        kwargs = dict(source_root=args.official, parameter_bindings=prepared.parameters,
                      buffer_shape_overrides=prepared.buffer_shapes, scalar_buffer_values={})
        periodic = call(label + ".periodic", schedule_source_dag, item, **kwargs)
        regions = build_execution_region_plan(item, parameter_bindings=prepared.parameters,
                         scalar_buffer_values={}, lift_periodic_axes=periodic.status == "complete")
        native = call(label + ".native", model_source_native_latency, item, periodic_projection=periodic,
                      execution_region_plan=regions, **kwargs)
        payload = native.payload()
        (args.output / (label + "-native.json")).write_text(canonical_json(payload))
        rows[label] = {"status": native.status, "reason": native.reason,
                      "latency_s": native.ordered_range_s, "phase_timings": len(native.phase_timings),
                      "upstream_revision": native.upstream_revision}
    assert rows["snapshot"] == rows["original"], rows
    summary = dict(case=args.case, base="cc51c9f", snapshot=snapshot.payload(),
        rows=rows, timings=timings, total_wall_s=perf_counter() - start,
        wall_scope="get_tir through both same-version model paths; excludes dependency imports",
        compilation="forbidden", semantic_comparison="all fields except existing pointer-sensitive stable_id/facts_digest")
    (args.output / "summary.json").write_text(canonical_json(summary))
    print(canonical_json(summary), flush=True)
    assert rows["snapshot"]["status"] == "complete", rows


if __name__ == "__main__":
    main()
