"""Decode a real TileLang elementwise/reduction kernel and build its graph."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
from types import SimpleNamespace


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tilesight-python-path", type=Path)
    args = parser.parse_args()
    if args.tilesight_python_path is not None:
        sys.path.insert(0, str(args.tilesight_python_path.resolve()))

    import tilelang
    import tilelang.language as T

    from tilesight_for_tilelang.api import analyze_primfunc
    from tilesight_for_tilelang.models import AnalysisPlanBundle
    from tilesight_for_tilelang.primitive_graph import (
        build_primitive_schedule_plan,
        infer_primitive_graph_options,
    )

    @tilelang.jit
    def kernel(A):
        A: T.Tensor((128, 128), T.float32)
        O = T.empty((128,), T.float32)
        with T.Kernel(1, threads=128):
            A_local = T.alloc_fragment((128, 128), T.float32)
            scores = T.alloc_fragment((128, 128), T.float32)
            row_max = T.alloc_fragment((128,), T.float32)
            T.copy(A, A_local)
            for i, j in T.Parallel(128, 128):
                scores[i, j] = T.tanh(A_local[i, j] / 50.0) * 50.0
            T.reduce_max(scores, row_max, dim=1, clear=True)
            T.copy(row_max, O)
        return O

    _snapshot, census, plan = analyze_primfunc(
        kernel.get_tir(),
        kernel_id="elementwise_reduce_specimen",
        target_arch="sm_90a",
    )
    graph_options = infer_primitive_graph_options(
        plan,
        launch_name="elementwise_reduce",
    )
    schedule = build_primitive_schedule_plan(
        plan,
        graph_options,
    )
    bundle = AnalysisPlanBundle(
        schema_version="0.3",
        semantic=plan,
        schedule=schedule,
    )
    outcome = None
    if args.tilesight_python_path is not None:
        from tilesight_for_tilelang.architecture import make_tilesight_arch
        from tilesight_for_tilelang.calibration import profile_from_tilesight_arch
        from tilesight_for_tilelang.costs import ModelFeasibleBoundPlanCostOracle
        from tilesight_for_tilelang import profile_tilelang_kernel

        base_arch = make_tilesight_arch("h200", "microbench")
        model_arch = SimpleNamespace(
                sm_count=132,
                configurable_smem_capacity=228 * 1024,
                tmem_capacity_per_sm=0,
        )
        report = profile_tilelang_kernel(
            kernel.get_tir(),
            kernel_id="elementwise_reduce_specimen",
            target_arch="sm_90a",
            arch=model_arch,
            cost_oracle=ModelFeasibleBoundPlanCostOracle(
                profile_from_tilesight_arch(base_arch, architecture="h200")
            ),
        )
        outcome = report.outcome
    payload = {
        "census": asdict(census),
        "operations": [asdict(item) for item in plan.operations],
        "semantic_dependencies": [asdict(item) for item in plan.dependencies],
        "coverage": asdict(plan.coverage),
        "diagnostics": [asdict(item) for item in plan.diagnostics],
        "schedule": asdict(bundle.schedule),
        "profile_outcome": None if outcome is None else asdict(outcome),
    }
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
