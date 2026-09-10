"""Export a finite source synchronization proof; no compile, launch or timing."""

import argparse
import json
from collections import Counter
from pathlib import Path

from tilesight_for_tilelang.source_dag import (
    SourceDAG,
    assess_periodic_readiness,
    assess_source_dag,
)
from tilesight_for_tilelang.source_synchronization import (
    SourceSynchronizationPlan,
    build_source_synchronization_plan,
)
from tilesight_for_tilelang.vnext_codec import decode_analysis_plan_bundle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    bundle = decode_analysis_plan_bundle(
        json.loads(args.bundle.read_text(encoding="utf-8"))
    )
    source = SourceDAG(
        bundle, assess_source_dag(bundle), assess_periodic_readiness(bundle), None, None
    )
    plan = build_source_synchronization_plan(source)
    payload = plan.payload()
    assert (
        SourceSynchronizationPlan.from_payload(json.loads(json.dumps(payload))) == plan
    )
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "synchronization.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    summary = {
        "synchronization_status": plan.synchronization_status,
        "backend_projection_status": plan.backend_projection_status,
        "unresolved": plan.unresolved,
        "contracts": {
            c.barrier_buffer_id: c.expected_arrivals_by_slot for c in plan.contracts
        },
        "actor_threads": {
            d.actor_id: len(d.participating_coordinates) for d in plan.actor_domains
        },
        "action_kinds": dict(Counter(a.kind for a in plan.actions)),
        "events": len(plan.events),
        "generations": len(plan.generations),
        "constraints": len(plan.constraints),
        "roundtrip": True,
    }
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return 0 if plan.synchronization_status == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
