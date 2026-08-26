"""Print the real compiled-fact shape consumed by Phase 5 GEMM components."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tilesight_for_tilelang import profile
from tilesight_for_tilelang.serialization import to_jsonable
from tilesight_for_tilelang.facts import AnalysisFactView
from tilesight_for_tilelang.workload_models import (
    ResourceCapacityComponent,
    TmaPeriodicResourceBundleComponent,
    WgmmaDependencyChainComponent,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kernel-file", required=True)
    parser.add_argument("--device", type=int, default=2)
    args = parser.parse_args()

    report = profile(
        file=str(Path(args.kernel_file).resolve()),
        function="build_kernel",
        specialization={
            "block_M": 128,
            "block_N": 128,
            "block_K": 32,
            "num_stages": 3,
            "thread_num": 128,
        },
        gpu="h200",
        device=args.device,
        calibration="auto",
    )
    bundle = report.plan
    if bundle is None:
        raise RuntimeError(f"analysis produced no plan: {report.stages!r}")

    schedule = bundle.schedule
    facts = AnalysisFactView(bundle)
    component_records = []
    for component in (
        WgmmaDependencyChainComponent(),
        TmaPeriodicResourceBundleComponent(),
        ResourceCapacityComponent(),
    ):
        candidates = component.find_candidates(facts)
        component_records.append(
            {
                "component_id": component.component_id,
                "candidates": [
                    {
                        "candidate": to_jsonable(candidate),
                        "key": to_jsonable(component.build_key(candidate)),
                    }
                    for candidate in candidates
                ],
            }
        )
    output = {
        "overall_status": report.overall_status,
        "facts_digest": bundle.facts_digest,
        "semantic_operations": [
            {
                "id": item.id,
                "stable_id": item.stable_id,
                "kind": item.kind,
                "source_path": item.source_path,
                "loop_ids": item.loop_ids,
                "details": to_jsonable(item),
            }
            for item in bundle.semantic.operations
        ],
        "periodic_loops": (
            []
            if schedule is None
            else [
                {
                    "id": loop.id,
                    "iterations": loop.iterations,
                    "stages": loop.stages,
                    "phases": [to_jsonable(item) for item in loop.phases],
                    "actors": [to_jsonable(item) for item in loop.actors],
                    "dependencies": [to_jsonable(item) for item in loop.dependencies],
                    "carries": [to_jsonable(item) for item in loop.carries],
                }
                for loop in schedule.periodic_loops
            ]
        ),
        "physical": to_jsonable(bundle.physical),
        "occupancy": to_jsonable(bundle.occupancy),
        "phase_bindings": to_jsonable(bundle.phase_bindings),
        "component_records": component_records,
        "calibration": to_jsonable(report.calibration),
        "outcome": to_jsonable(report.outcome),
        "cost_binding_plans": report.lowering_summary.get("cost_binding_plans", ()),
        "cost_composition_reports": report.lowering_summary.get(
            "cost_composition_reports", ()
        ),
        "compilation": to_jsonable(report.compilation),
        "stages": to_jsonable(report.stages),
    }
    print(json.dumps(output, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
