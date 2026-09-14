"""Compare frozen source results, allowing only named provenance differences.

No numerical tolerance, generic digest exclusion or ignored evidence subtree.
Run against already-produced JSON; never executes a model or GPU kernel.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


IDENTITY_PATHS = frozenset({
    "entry.canonical_file", "entry.module_name", "entry.prim_func_structural_hash",
    "semantic_values.definitions[*].stable_id",
    "source_dag.bundle_digest", "original_source_dag.bundle_digest",
    "value_analysis.original_digest", "value_analysis.model_digest",
    "tilesight_native_latency.source_pipeline.periodic_schedule_digest",
    "tilesight_periodic.source_pipeline.source_order_candidate.finite_projection_digest",
    "tilesight_periodic.source_pipeline.costs.periodic_projection.projection_digest",
    "tilesight_periodic.source_pipeline.costs.quantity_context.original_digest",
    "tilesight_periodic.source_pipeline.costs.quantity_context.model_digest",
    "tilesight_periodic.source_pipeline.costs.data_proof.projection_digest",
    "tilesight_periodic.source_pipeline.costs.synchronization.semantic_digest",
    "tilesight_periodic.source_pipeline.costs.finite_projection.semantic_digest",
    "tilesight_periodic.source_pipeline.costs.finite_projection.synchronization_digest",
})


def compare(left, right, path="", *, allowed=IDENTITY_PATHS):
    differences = []
    if type(left) is not type(right):
        return [(path, False, "type")]
    if isinstance(left, dict):
        for key in sorted(left.keys() | right.keys()):
            child = f"{path}.{key}" if path else key
            if key not in left or key not in right:
                differences.append((child, False, "missing key"))
            else:
                differences.extend(compare(left[key], right[key], child, allowed=allowed))
    elif isinstance(left, list):
        if len(left) != len(right):
            return [(path, False, "length")]
        for a, b in zip(left, right):
            differences.extend(compare(a, b, path + "[*]", allowed=allowed))
    elif left != right:
        differences.append((path, path in allowed, "value"))
    return differences


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    records = []
    for group in ("core", "reads", "lerp"):
        expected = {p.name for p in (args.baseline / group).glob("*.json")}
        actual = {p.name for p in (args.candidate / group).glob("*.json")}
        if not expected or expected != actual:
            raise ValueError(f"{group}: baseline/candidate JSON sets differ")
        for candidate in sorted((args.candidate / group).glob("*.json")):
            baseline = args.baseline / group / candidate.name
            old = json.loads(baseline.read_text())
            new = json.loads(candidate.read_text())
            allowed = IDENTITY_PATHS
            if candidate.name == "summary.json":
                allowed = frozenset(
                    f"{case}.{field}" for case in old
                    for field in ("source_dag.bundle_digest", "wall_seconds")
                )
            diffs = compare(old, new, allowed=allowed)
            records.append({
                "file": f"{group}/{candidate.name}",
                "baseline_sha256": hashlib.sha256(baseline.read_bytes()).hexdigest(),
                "candidate_sha256": hashlib.sha256(candidate.read_bytes()).hexdigest(),
                "allowed_differences": dict(Counter(p for p, ok, _ in diffs if ok)),
                "unexpected_differences": [d for d in diffs if not d[1]],
            })
    if not records:
        raise ValueError("no source payloads found")
    result = {
        "schema": "history-cleanup-payload-comparison/v1",
        "baseline": str(args.baseline), "candidate": str(args.candidate),
        "records": records,
        "status": "pass" if all(not r["unexpected_differences"] for r in records) else "failed",
        "policy": "Exact recursive equality except explicit provenance paths; all Work, cache and Timing values retained.",
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "files": len(records)}))
    return 0 if result["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
