"""Read-only design probe: compare normalized finite source-event windows.

This does not declare a periodic annotation, add dependency edges, bind a cost,
or produce a latency. The chosen period is an explicit inspection parameter.
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from tilesight_for_tilelang.source_synchronization import SourceSynchronizationPlan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synchronization", type=Path, required=True)
    parser.add_argument("--period", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plan = SourceSynchronizationPlan.from_payload(
        json.loads(args.synchronization.read_text(encoding="utf-8"))
    )
    releases = {g.release_event_id: g for g in plan.generations if g.release_event_id}
    normalized = {}
    windows = defaultdict(list)
    node_windows = defaultdict(list)
    for event in plan.events:
        if len(event.iteration_coordinates) != 1:
            continue
        axis, value = event.iteration_coordinates[0]
        group = releases.get(event.event_id)
        if group:
            key = ("join", group.barrier_identity, group.slot)
        else:
            key = (
                event.source_phase_id,
                event.actor_id,
                event.endpoint,
                value % args.period,
            )
        normalized[event.event_id] = (key, value // args.period, axis)
        node_windows[value // args.period].append(key)
    for edge in plan.constraints:
        source = normalized.get(edge.source_event_id)
        target = normalized.get(edge.target_event_id)
        if source and target:
            key = (source[0], target[0], target[1] - source[1], edge.reason)
            windows[target[1]].append(key)
    counts = {w: Counter(values) for w, values in windows.items()}
    nodes = {w: Counter(values) for w, values in node_windows.items()}
    anchor = sorted(counts)[len(counts) // 2]
    results = []
    for w in sorted(counts):
        plus = counts[w] - counts[anchor]
        minus = counts[anchor] - counts[w]
        results.append(
            {
                "window": w,
                "nodes": sum(nodes[w].values()),
                "edges": sum(counts[w].values()),
                "node_pattern_equal": nodes[w] == nodes[anchor],
                "edge_pattern_equal": not plus and not minus,
                "added": [(key, count) for key, count in plus.items()],
                "removed": [(key, count) for key, count in minus.items()],
            }
        )
    result = {
        "scope": "design probe; coordinate identity hypothesis, NOT approved periodic projection",
        "period": args.period,
        "anchor_window": anchor,
        "windows": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "period": args.period,
                "anchor_window": anchor,
                "identical_windows": [
                    r["window"]
                    for r in results
                    if r["node_pattern_equal"] and r["edge_pattern_equal"]
                ],
                "different_windows": [
                    {k: v for k, v in r.items() if k not in ("added", "removed")}
                    for r in results
                    if not (r["node_pattern_equal"] and r["edge_pattern_equal"])
                ],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
