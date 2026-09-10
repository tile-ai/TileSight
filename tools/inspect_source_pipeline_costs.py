"""Inspect official H200 cost binding on a captured source bundle; no GPU run."""

import argparse
import faulthandler
import json
from pathlib import Path

from tilesight_for_tilelang.backends.tilesight_h200.capabilities import (
    load_official_tilesight,
)
from tilesight_for_tilelang.backends.tilesight_h200.source_pipeline_costs import (
    bind_official_pipeline_costs,
    schedule_official_source_pipeline,
)
from tilesight_for_tilelang.source_dag import (
    SourceDAG,
    assess_periodic_readiness,
    assess_source_dag,
)
from tilesight_for_tilelang.vnext_codec import decode_analysis_plan_bundle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trace-slow", action="store_true")
    parser.add_argument(
        "--inputs", type=Path, help="explicit public inputs for original unbound bundle"
    )
    args = parser.parse_args()
    if args.trace_slow:
        faulthandler.dump_traceback_later(60, repeat=True)
    bundle = decode_analysis_plan_bundle(
        json.loads(args.bundle.read_text(encoding="utf-8"))
    )
    source = SourceDAG(
        bundle, assess_source_dag(bundle), assess_periodic_readiness(bundle), None, None
    )
    if args.inputs:
        from tilesight_for_tilelang.source_value_analysis import prepare_source_values

        source, _, _ = prepare_source_values(
            source, {}, json.loads(args.inputs.read_text(encoding="utf-8"))
        )
    loaded = load_official_tilesight()
    print("Binding source workload and official H200 costs", flush=True)
    costs = bind_official_pipeline_costs(source, loaded)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "costs.json").write_text(
        json.dumps(costs.payload(), indent=2), encoding="utf-8"
    )
    print("Official costs bound; scheduling periodic and finite graphs", flush=True)
    schedule = schedule_official_source_pipeline(costs, loaded)
    (args.output / "schedule.json").write_text(
        json.dumps(schedule.payload(), indent=2), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "combined_ii_s": (
                    schedule.best_combined_ii_s,
                    schedule.worst_combined_ii_s,
                ),
                "finite_cta_s": [
                    (name, result.makespan_s) for name, result in schedule.candidates
                ],
                "search_complete": schedule.search_complete,
                "rejected_candidates": schedule.rejected_candidates,
            },
            indent=2,
        )
    )
    if args.trace_slow:
        faulthandler.cancel_dump_traceback_later()


if __name__ == "__main__":
    main()
