"""Audit saved replay differences without rerunning models or replacing baselines."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


def phase_multiset(native):
    # Ordinal IDs describe traversal position, not service or repetitions.
    # Counter preserves duplicate executions; a dict keyed by phase would not.
    return Counter(
        json.dumps({k: v for k, v in p.items() if k != "occurrence_id"}, sort_keys=True)
        for p in native["phase_timings"]
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--replay", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads((args.replay / "manifest.json").read_text(encoding="utf-8"))
    records = []
    for case in manifest["cases"]:
        name = case["case_id"] + ".json"
        before_path, after_path = args.baseline / name, args.replay / name
        before = json.loads(before_path.read_text(encoding="utf-8"))
        after = json.loads(after_path.read_text(encoding="utf-8"))
        old, new = before["tilesight_native_latency"], after["tilesight_native_latency"]
        changed = sorted(k for k in old.keys() | new.keys() if old.get(k) != new.get(k))
        permitted_structural_fields = {
            "region",
            "phase_timings",
            "operation_cost_digest",
            "memory_cost_digest",
            "execution_plan_digest",
        }
        checks = {
            "periodic_exact": before["tilesight_periodic"]
            == after["tilesight_periodic"],
            "full_time_exact": old["ordered_range_s"] == new["ordered_range_s"],
            "phase_service_multiset_exact": phase_multiset(old) == phase_multiset(new),
            "other_native_fields_exact": set(changed).issubset(
                permitted_structural_fields
            ),
            "complete": new["status"] == old["status"] == "complete",
        }
        records.append(
            {
                "case_id": case["case_id"],
                "checks": checks,
                "baseline_sha256": hashlib.sha256(before_path.read_bytes()).hexdigest(),
                "replay_sha256": hashlib.sha256(after_path.read_bytes()).hexdigest(),
                "raw_native_equal": old == new,
                "changed_native_fields": changed,
                "old_range_s": old["ordered_range_s"],
                "new_range_s": new["ordered_range_s"],
                "passed": all(checks.values()),
            }
        )
    result = {
        "scope": "Numerical invariance audit; raw structural differences remain recorded",
        "cases": records,
        "passed": bool(records) and all(r["passed"] for r in records),
    }
    (args.replay / "numerical-audit.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
