"""Export source pipeline proofs and optional synthetic official API smoke test.

Synthetic test durations are explicitly NOT H200 predictions or calibration.
"""

import argparse
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

from tilesight_for_tilelang.source_pipeline import (
    complete_source_phase_instances,
    project_source_event_phases,
)
from tilesight_for_tilelang.source_pipeline_data import prove_source_pipeline_data
from tilesight_for_tilelang.source_pipeline_periodic import fold_source_pipeline
from tilesight_for_tilelang.source_synchronization import SourceSynchronizationPlan
from tilesight_for_tilelang.vnext_codec import decode_analysis_plan_bundle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--synchronization", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--synthetic-tilesight", action="store_true")
    args = parser.parse_args()
    bundle = decode_analysis_plan_bundle(
        json.loads(args.bundle.read_text(encoding="utf-8"))
    )
    sync = SourceSynchronizationPlan.from_payload(
        json.loads(args.synchronization.read_text(encoding="utf-8"))
    )
    source = SimpleNamespace(bundle=bundle, graph=bundle.resolved_schedule)
    projection, coverage = complete_source_phase_instances(
        source, sync, project_source_event_phases(source, sync)
    )
    data = prove_source_pipeline_data(source, sync, projection, coverage)
    folded = fold_source_pipeline(sync, projection, data)
    summary = {
        "instances": len(projection.instances),
        "edges": len(projection.edges),
        "accesses": len(data.accesses),
        "read_versions": len(data.read_versions),
        "data_status": data.status,
        "coverage": dict(Counter(c.disposition for c in coverage)),
        "periodic_nodes": len(folded.nodes),
        "periodic_edges": len(folded.edges),
        "logical_iterations_per_period": folded.logical_iterations_per_period,
        "verified_windows": folded.verified_windows,
        "boundary_instances": len(folded.boundary_instance_ids),
    }
    records = {
        "projection": asdict(projection),
        "coverage": [asdict(c) for c in coverage],
        "data": asdict(data),
        "periodic": asdict(folded),
    }
    if args.synthetic_tilesight:
        from tilesight_for_tilelang.backends.tilesight_h200.capabilities import (
            load_official_tilesight,
        )
        from tilesight_for_tilelang.backends.tilesight_h200.source_pipeline import (
            assemble_source_pipeline_dags,
            schedule_finite_source_pipeline,
        )

        loaded = load_official_tilesight()
        scheduler = loaded.modules["tilesight.fused_op_pipeline_wave.periodic_schedule"]
        # Latency-only synthetic smoke test. Resource-order behavior is covered
        # separately with controlled fixtures, not arbitrary hardware constants.
        timings = {
            n.id: SimpleNamespace(latency=1e-9, resources=())
            for n in projection.instances
            if n.workload_owner
        }
        finite, template = assemble_source_pipeline_dags(
            loaded, projection, folded, timings
        )
        envelope = scheduler.schedule_periodic_dag(template)
        result = schedule_finite_source_pipeline(
            loaded, finite, template, folded, envelope.best
        )
        records["synthetic"] = {
            "scope": "API structure test, NOT H200 timing",
            "finite": asdict(result),
            "best": envelope.best.to_dict(),
            "worst": envelope.worst.to_dict(),
        }
        summary["synthetic"] = {
            "scope": "API structure test, NOT H200 timing",
            "best_combined_period_ii_s": envelope.best.ii,
            "finite_makespan_s": result.makespan_s,
        }
    args.output.mkdir(parents=True, exist_ok=True)
    for name, payload in (*records.items(), ("summary", summary)):
        (args.output / f"{name}.json").write_text(
            json.dumps(payload, indent=2), encoding="utf-8"
        )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
