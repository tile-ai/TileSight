"""Summarize diagnostic IR simplification; never overwrite production results."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def services(loop):
    result = defaultdict(float)
    for phase in loop["phases"]:
        for item in phase["resources"]:
            result[item["resource"]] += item["service_time_s"]
    return dict(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--diagnostics", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    baseline = json.loads(args.baseline.read_text())
    cases = {r["case"]["case_id"]: r for r in baseline["cases"]}
    rows = []
    for path in args.diagnostics:
        raw = json.loads(path.read_text())
        case_id = raw["case"]["case_id"]
        reference = cases[case_id]
        model_path = args.models / f"{case_id}.json"
        model = json.loads(model_path.read_text())
        if sha(model_path) != reference["model_report_sha256"]:
            raise ValueError(f"model digest changed: {case_id}")
        if raw["original_primfunc_sha256"] != reference["primfunc_sha256"]:
            raise ValueError(f"original PrimFunc mismatch: {case_id}")
        if raw["case"] != reference["case"] or not raw["simplify_ir"]:
            raise ValueError(f"case or diagnostic mode mismatch: {case_id}")
        original = model["profile"]
        diagnostic = raw["diagnostic_profile"]
        a, b = (
            original["tilesight_periodic"]["loops"][0],
            diagnostic["tilesight_periodic"]["loops"][0],
        )
        old, new = (
            original["tilesight_native_latency"]["periodic_best_order"],
            diagnostic["tilesight_native_latency"]["periodic_best_order"],
        )
        measured = reference["cupti_median_s"]
        unchanged = {
            key: old[key] == new[key]
            for key in ("waves", "tail_work_units", "full_waves")
        }
        unchanged["iterations"] = a["iterations"] == b["iterations"]
        rows.append(
            {
                "case": raw["case"],
                "original_primfunc_sha256": raw["original_primfunc_sha256"],
                "simplified_primfunc_sha256": raw["primfunc_sha256"],
                "diagnostic_file_sha256": sha(path),
                "original_model_file_sha256": sha(model_path),
                "cupti_median_s": measured,
                "original_kernel_s": old["kernel_body_s"],
                "diagnostic_kernel_s": new["kernel_body_s"],
                "signed_error": new["kernel_body_s"] / measured - 1,
                "original_ii_s": a["best_ii_s"],
                "diagnostic_ii_s": b["best_ii_s"],
                "original_resource_services_s": services(a),
                "diagnostic_resource_services_s": services(b),
                "original_phase_count": len(a["phases"]),
                "diagnostic_phase_count": len(b["phases"]),
                "original_loop": a,
                "diagnostic_loop": b,
                "original_native_best": old,
                "diagnostic_native_best": new,
                "launch_and_iteration_checks": unchanged,
                "diagnostic_operation_costs": raw["costs"],
            }
        )
    payload = {
        "schema_version": "attention-source-cost-diagnostic/v1",
        "scope": "diagnostic source IR simplification only; not production validation or newly measured runtime",
        "baseline_sha256": sha(args.baseline),
        "cases": rows,
    }
    args.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    for row in rows:
        print(
            json.dumps(
                {
                    "case": row["case"]["case_id"],
                    "diagnostic_ms": row["diagnostic_kernel_s"] * 1000,
                    "error_pct": row["signed_error"] * 100,
                    "checks": row["launch_and_iteration_checks"],
                }
            )
        )


if __name__ == "__main__":
    main()
