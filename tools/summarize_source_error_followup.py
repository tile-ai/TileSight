"""Read captured formal profiles and frozen CUPTI; do not modify model inputs.

The optional serial accounting is only an explanation of an existing serial
RegionIR result. It is not a new latency model, nor a measured phase timeline.
"""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import sys


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def explain(data):
    profile = data["profile"]
    native = profile["tilesight_native_latency"]
    semantic = data["bundle"]["semantic"]
    ops = {op["id"]: op for op in semantic["operations"]}
    costs = defaultdict(list)
    for call in data["cost_calls"]:
        for phase in call["result"]["phases"]:
            costs[phase["phase_id"]].append(phase)
    answer = {
        "selected": profile["results"]["kernel_body_latency"],
        "native_execution_kind": native["execution_kind"],
        "native_best": native["periodic_best_order"],
        "native_assumptions": native["assumptions"],
        "periodic": profile["tilesight_periodic"],
        "value_analysis": profile["value_analysis"],
        "semantic_summary": profile["semantic_summary"],
        "axis_ownership": native["region"]["axis_ownership"],
        "serial_policy_reasons": profile["execution_region_plan"]["serial_policy_reasons"],
        "memory": [c["result"] for c in data["cost_calls"] if "cache_status" in c["result"]],
        "phases": [],
    }
    regions = {n["region_id"]: n for n in native["region"]["regions"]}
    multiplicities = Counter()

    def visit(region_id, factor):
        region = regions[region_id]
        kind = region["kind"]
        if kind == "phase":
            multiplicities[region["occurrence_id"]] += factor
            return
        if kind not in ("finite_loop", "sequence", "conditional"):
            raise ValueError("not a purely serial finite region: " + kind)
        if kind == "finite_loop":
            factor *= region["trip_count"]
        for child in region["child_ids"]:
            visit(child, factor)

    serial = native["periodic_best_order"]["boundary_policy"] == "source_program_order_serial"
    if serial:
        visit(native["region"]["root_region_id"], 1)
    total = 0.0
    resources = defaultdict(float)
    for timing in native["phase_timings"]:
        phase_id = timing["source_phase_id"]
        factor = multiplicities.get(timing["occurrence_id"]) if serial else None
        operation_ids = sorted({op for c in costs[phase_id] for op in c["semantic_operation_ids"]})
        row = {
            **timing,
            "region_repetitions": factor,
            "weighted_latency_s": None if factor is None else timing["latency_s"] * factor,
            "semantic_operations": [ops[op] for op in operation_ids],
            "cost_records": costs[phase_id],
        }
        answer["phases"].append(row)
        if factor is not None:
            total += row["weighted_latency_s"]
            for resource, service, offset in timing["resources"]:
                resources[resource] += service * factor
    answer["serial_accounting"] = None if not serial else {
        "phase_sum_s": total,
        "per_work_unit_s": native["periodic_best_order"]["per_work_unit_s"],
        "matches_per_work_unit": math.isclose(total, native["periodic_best_order"]["per_work_unit_s"], rel_tol=1e-10, abs_tol=1e-15),
        "resource_service_s": dict(resources),
        "warning": "service sums are model demand, not additive resource contributions or measured phase times",
    }
    return answer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--references", type=Path, action="append", required=True)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    previous = {r["case_id"]: r for r in read(args.previous)}
    rows = []
    for directory in args.references:
        for path in sorted(directory.glob("*/reference.json")):
            case_id = path.parent.name
            if case_id not in previous:
                continue
            old = previous[case_id]
            data = read(path)
            observation = read(path.with_name("observation.json"))
            seconds = data["profile"]["results"]["kernel_body_latency"]["seconds"]
            measured = old["cupti_us"]
            error = None if measured is None else (seconds * 1e6 / measured - 1) * 100
            explanation = explain(data)
            explanation.update(
                case_id=case_id,
                reference_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                observation=observation,
            )
            (args.output / f"{case_id}.json").write_text(json.dumps(explanation, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            rows.append({
                "case_id": case_id, "kernel": old["kernel"], "parameters": old["parameters"],
                "config": observation["config"], "previous_us": old["after_us"],
                "prediction_us": seconds * 1e6, "cupti_us": measured,
                "signed_error_percent": error, "over_10_percent": None if error is None else abs(error) > 10,
                "status": data["profile"]["status"],
                "primfunc_sha256": observation["primfunc_sha256"],
                "matches_frozen_primfunc": observation["primfunc_sha256"] == old["primfunc_sha256"],
                "reference_directory": directory.name,
            })
    (args.output / "comparison.json").write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    with (args.output / "comparison.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows({k: json.dumps(v) if isinstance(v, (dict, list)) else v for k, v in r.items()} for r in rows)
    source_root = Path(__file__).resolve().parents[1]
    manifest = {
        "scope": "offline explanation; latest 7 recaptures plus 5 unchanged-source captures; frozen CUPTI only",
        "command": sys.argv,
        "previous_sha256": hashlib.sha256(args.previous.read_bytes()).hexdigest(),
        "tool_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "source_sha256": {p.relative_to(source_root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in sorted((source_root / "src").rglob("*.py"))},
        "cases": len(rows),
        "valid_comparisons": sum(r["cupti_us"] is not None for r in rows),
        "over_10_percent": sum(r["over_10_percent"] is True for r in rows),
        "all_frozen_primfunc_hashes_match": all(r["matches_frozen_primfunc"] for r in rows),
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
