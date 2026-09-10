"""Read-only resource-order probe using an existing official-cost snapshot."""

import argparse
import json
from graphlib import TopologicalSorter
from pathlib import Path

from tilesight_for_tilelang.backends.tilesight_h200.capabilities import (
    load_official_tilesight,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--costs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = json.loads(args.costs.read_text(encoding="utf-8"))
    loaded = load_official_tilesight()
    s = loaded.modules["tilesight.fused_op_pipeline_wave.periodic_schedule"]
    by_phase = {p["phase_id"]: p for p in data["phase_timings"]}
    folded = data["periodic_projection"]
    phases = []
    for node in folded["nodes"]:
        timing = by_phase[node["source_phase_id"]] if node["workload_owner"] else None
        phases.append(
            s.Phase(
                node["id"],
                timing["latency_s"] if timing else 0.0,
                tuple(
                    s.ResourceUse(r["resource"], r["service_time_s"], r["offset_s"])
                    for r in timing["resources"]
                )
                if timing
                else (),
            )
        )
    edges = tuple(
        s.Dependency(
            e["source_id"],
            e["target_id"],
            e["iteration_distance"],
            0.0 if e["source_endpoint"] == "start" else None,
            e["reason"],
        )
        for e in folded["edges"]
    )
    dag = s.PeriodicDAG(tuple(phases), edges)
    graph = data["finite_projection"]
    predecessors = {n["id"]: set() for n in graph["instances"]}
    for edge in graph["edges"]:
        predecessors[edge["target_id"]].add(edge["source_id"])
    sorter = TopologicalSorter(predecessors)
    sorter.prepare()
    order = []
    while sorter.is_active():
        ready = tuple(sorted(sorter.get_ready()))
        order.extend(ready)
        sorter.done(*ready)
    representatives = {
        n["representative_instance_id"]: n["id"] for n in folded["nodes"]
    }
    template_order = tuple(
        representatives[name] for name in order if name in representatives
    )
    orders = {
        r: tuple(
            name
            for name in template_order
            if any(
                u.resource == r for p in phases if p.name == name for u in p.resources
            )
        )
        for r in sorted({u.resource for p in phases for u in p.resources})
    }
    witness = s.evaluate_resource_ordering(dag, orders)
    result = {
        "scope": "source topological candidate; official feasibility checked, not optimality proof",
        "input": str(args.costs),
        "witness": witness.to_dict(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "ii_s": witness.ii,
                "resource_user_counts": {r: len(o) for r, o in orders.items()},
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
