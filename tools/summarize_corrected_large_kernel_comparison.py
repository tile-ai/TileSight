"""Join public model reports with unchanged CUPTI session evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--captures", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--source-reference", choices=("structure", "current"), default="structure"
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    baseline_path = (
        root / "tools/data/historical-baselines/large-kernel-cupti-session-statistics-20260909.json"
    )
    statistics = {
        r["case_id"]: r for r in json.loads(baseline_path.read_text())["cases"]
    }
    structure_path = (
        root / "tools/data/historical-baselines/large-kernel-structure-verification-20260909.json"
    )
    structure = json.loads(structure_path.read_text())
    source_hashes = structure["adapter_source_file_sha256"]
    if args.source_reference == "current":
        source_hashes = {
            path.relative_to(root).as_posix(): sha(path)
            for path in sorted((root / "src").rglob("*.py"))
        }
    rows = []
    for path in sorted(args.models.glob("*.fp16.*.json")):
        raw = json.loads(path.read_text())
        case_id = raw["case"]["case_id"]
        if raw["adapter_source_file_sha256"] != source_hashes:
            raise ValueError(f"source differs from selected reference: {case_id}")
        sessions = []
        for capture in sorted((args.captures / case_id).glob("*/session-result.json")):
            session = json.loads(capture.read_text())
            identity = session.get("result", {}).get("compiled_kernel_identity", {})
            durations = (
                session.get("result", {}).get("cupti", {}).get("durations_s", [])
            )
            previous = next(
                (
                    r
                    for r in statistics[case_id]["sessions"]
                    if r["session_id"] == capture.parent.name
                ),
                None,
            )
            if (
                durations
                and previous is not None
                and "median_s" in previous
                and abs(median(durations) - previous["median_s"]) > 1e-15
            ):
                raise ValueError(f"raw CUPTI median differs from summary: {capture}")
            sessions.append(
                {
                    "session_id": capture.parent.name,
                    "sha256": sha(capture),
                    "primfunc_sha256": identity.get("primfunc_sha256"),
                    "primfunc_matches": identity.get("primfunc_sha256")
                    == raw["primfunc_script_sha256"],
                    "raw_duration_count": len(durations),
                    "raw_median_s": median(durations) if durations else None,
                }
            )
        stats = statistics[case_id]["sessions"]
        medians = [r["median_s"] for r in stats if "median_s" in r]
        # Same frozen stability threshold, no new exclusion based on prediction.
        stable = (
            len(stats) == len(medians) == 3
            and all(
                r.get("instances") == 20
                and r.get("p90_p10_over_median", float("inf")) <= 0.05
                for r in stats
            )
            and max(medians) / min(medians) - 1 <= 0.05
        )
        identity_ok = len(sessions) == 3 and all(
            r["primfunc_matches"] for r in sessions
        )
        measured = median(medians) if stable and identity_ok else None
        profile = raw.get("profile", {})
        old_structure = next(
            r for r in structure["cases"] if r["case"]["case_id"] == case_id
        )
        old_loops = old_structure["periodic_loops"]
        new_loops = profile.get("tilesight_periodic", {}).get("loops", [])
        unchanged_periodic = len(old_loops) == len(new_loops) and all(
            all(
                old[key] == new[key]
                for key in (
                    "annotation_id",
                    "phase_ids",
                    "dependencies",
                    "token_buffers",
                    "iterations",
                    "best_ii_s",
                    "worst_ii_s",
                    "search_complete",
                )
            )
            for old, new in zip(old_loops, new_loops)
        )
        result = profile.get("results", {}).get("kernel_body_latency", {})
        predicted = result.get("seconds")
        classification = "MODEL_INCOMPLETE"
        signed_error = error_low = error_high = None
        if predicted is not None and measured is not None:
            signed_error = (predicted - measured) / measured
            errors = [
                abs(predicted - value) / value for value in (min(medians), max(medians))
            ]
            error_low = (
                0.0 if min(medians) <= predicted <= max(medians) else min(errors)
            )
            error_high = max(errors)
            classification = (
                "PASS"
                if error_high <= 0.1
                else "EXCEED"
                if error_low > 0.1
                else "BORDERLINE"
            )
        elif predicted is not None:
            classification = "MEASUREMENT_UNAVAILABLE"
        rows.append(
            {
                "case": raw["case"],
                "model_report_sha256": sha(path),
                "primfunc_sha256": raw["primfunc_script_sha256"],
                "capture_identity_checks": sessions,
                "capture_statistics": statistics[case_id],
                "three_stable_sessions": stable,
                "all_three_capture_identities_match": identity_ok,
                "cupti_median_s": measured,
                "model_result": result,
                "native_phase_timings": profile.get("tilesight_native_latency", {}).get(
                    "phase_timings", []
                ),
                "native_best": profile.get("tilesight_native_latency", {}).get(
                    "periodic_best_order"
                ),
                "native_worst": profile.get("tilesight_native_latency", {}).get(
                    "periodic_worst_order"
                ),
                "periodic_dag_and_ii_unchanged": unchanged_periodic,
                "model_error": raw.get("error"),
                "signed_relative_error": signed_error,
                "absolute_error_interval": [error_low, error_high],
                "classification": classification,
                "periodic_search_complete": [
                    l["search_complete"]
                    for l in profile.get("tilesight_periodic", {}).get("loops", [])
                ],
            }
        )
    payload = {
        "schema_version": "corrected-source-model-cupti-comparison/v1",
        "scope": "public entry; reuse original CUPTI; source identity selected explicitly",
        "source_reference": args.source_reference,
        "search_policy": "incomplete search is disclosed, not a comparison blocker; global extrema not claimed",
        "adapter_source_file_sha256": source_hashes,
        "structure_manifest_sha256": sha(structure_path),
        "session_statistics_sha256": sha(baseline_path),
        "precision_threshold": 0.1,
        "counts": {
            "attempted": len(rows),
            "complete_kernel_prediction": sum(
                r["model_result"].get("seconds") is not None for r in rows
            ),
            "three_stable_identity_matched_cupti": sum(
                r["cupti_median_s"] is not None for r in rows
            ),
            "comparable": sum(r["signed_relative_error"] is not None for r in rows),
            "pass": sum(r["classification"] == "PASS" for r in rows),
            "exceed": sum(r["classification"] == "EXCEED" for r in rows),
        },
        "cases": rows,
    }
    args.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(payload["counts"]))


if __name__ == "__main__":
    main()
