"""Validate the one-shot H200 spatial-v4 direct-store holdout."""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

if __package__:
    from tools import fit_h200_transfer_spatial_v4 as spatial_fit
    from tools.analyze_h200_transfer_calibration import (
        _validate_digest,
        summarize_raw_pairs,
    )
    from tools.analyze_h200_transfer_holdout import _validate_run
    from tools.h200_transfer_spatial_inventory_v4 import (
        build_spatial_v4_inventories,
    )
    from tools.tileops_cupti_validation import file_sha256, stable_json_digest
else:
    import fit_h200_transfer_spatial_v4 as spatial_fit
    from analyze_h200_transfer_calibration import _validate_digest, summarize_raw_pairs
    from analyze_h200_transfer_holdout import _validate_run
    from h200_transfer_spatial_inventory_v4 import (
        build_spatial_v4_inventories,
    )
    from tileops_cupti_validation import file_sha256, stable_json_digest


PACK_FILENAME = "h200-direct-global-store-spatial-v4-holdout-candidate.json"
ARTIFACT_NAMES = {
    "nsys_report": "capture.nsys-rep",
    "metadata": "metadata.json",
    "summary": "kernel-summary.csv",
    "trace": "kernel-trace.csv",
    "gpu_monitor": "gpu-monitor.json",
}


def _load_and_validate_pack(pack_path: Path) -> dict[str, Any]:
    pack = json.loads(pack_path.read_text(encoding="utf-8"))
    payload = {key: value for key, value in pack.items() if key != "pack_digest"}
    if pack.get("pack_digest") != stable_json_digest(payload):
        raise ValueError("spatial-v4 holdout model pack digest drifted")
    if pack.get("schema_version") != "h200-direct-global-store-model/v4":
        raise ValueError("unsupported spatial-v4 model pack schema")
    if pack.get("status") != "frozen_for_spatial_v4_holdout":
        raise ValueError("model pack is not eligible for spatial-v4 holdout")
    validity = pack.get("validity", {})
    if validity.get("calibration_gate_passed") is not True:
        raise ValueError("spatial-v4 calibration gate did not pass")
    if validity.get("product_installation_allowed") is not False:
        raise ValueError("pre-holdout spatial-v4 pack permits product installation")
    source = pack.get("source", {})
    if source.get("retired_v3_holdout_read_for_parameter_fit") is not False:
        raise ValueError("spatial-v4 pack used retired v3 durations for parameter fit")
    if source.get("new_holdout_read_for_fit") is not False:
        raise ValueError("spatial-v4 pack discloses new holdout access")
    if source.get("fitter_source_sha256") != file_sha256(
        Path(spatial_fit.__file__).resolve()
    ):
        raise ValueError("spatial-v4 fitter source drifted from model pack")
    if pack.get("phase_composition") != {
        "family": "resident_cohorts_plus_continuous_overflow",
        "formula": "max(local_completion_wave_sum_s, initial_resident_service_sum_s + overflow_resource_service_s)",
        "parameters": {},
        "local_clock": "occupancy_execution_wave",
        "service_clock": "initial_resident_assignment_cohort_then_continuous_device_resource",
    }:
        raise ValueError("spatial-v4 phase composition drifted")
    recorded_path = Path(__file__).resolve().parents[1] / "docs" / "manifests" / PACK_FILENAME
    recorded = json.loads(recorded_path.read_text(encoding="utf-8"))
    if pack != recorded:
        raise ValueError("spatial-v4 pack differs from the committed holdout candidate")
    return pack


def _metrics(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    errors = [float(row["absolute_relative_error"]) for row in rows]
    signed = [float(row["signed_relative_error"]) for row in rows]
    return {
        "case_count": len(rows),
        "median_absolute_relative_error": statistics.median(errors),
        "mean_absolute_relative_error": statistics.fmean(errors),
        "maximum_absolute_relative_error": max(errors),
        "mean_signed_relative_error": statistics.fmean(signed),
        "over_25_percent_count": sum(error > 0.25 for error in errors),
    }


def analyze_spatial_v4_holdout(
    *, manifest: Mapping[str, Any], pack_path: Path, results_dir: Path
) -> dict[str, Any]:
    expected = build_spatial_v4_inventories()["holdout"]
    if manifest != expected:
        raise ValueError("spatial-v4 holdout manifest differs from frozen builder")
    pack = _load_and_validate_pack(pack_path)
    compilation, run_identity, index = _validate_run(
        manifest=manifest, pack_path=pack_path, results_dir=results_dir
    )
    indexed = {item["case_id"]: item["result_digest"] for item in index["results"]}
    rows: list[dict[str, Any]] = []
    observation_ids: set[str] = set()
    for case in manifest["cases"]:
        case_dir = results_dir / case["case_id"].replace(".", "-")
        result = json.loads((case_dir / "result.json").read_text(encoding="utf-8"))
        _validate_digest(result, "result_digest", f"spatial-v4 {case['case_id']}")
        if result.get("result_digest") != indexed.get(case["case_id"]):
            raise ValueError(f"spatial-v4 result index drifted: {case['case_id']}")
        if result.get("case_spec_digest") != case["case_spec_digest"]:
            raise ValueError(f"spatial-v4 case specification drifted: {case['case_id']}")
        if result.get("stimulus") != case["stimulus"]:
            raise ValueError(f"spatial-v4 stimulus drifted: {case['case_id']}")
        if result.get("dataset_role") != "holdout" or result.get("fit_allowed"):
            raise ValueError(f"spatial-v4 result role drifted: {case['case_id']}")
        if result.get("run_identity_digest") != run_identity["run_identity_digest"]:
            raise ValueError(f"spatial-v4 run identity drifted: {case['case_id']}")
        recorded = result.get("artifact_sha256")
        if not isinstance(recorded, dict) or set(recorded) != set(ARTIFACT_NAMES):
            raise ValueError(f"spatial-v4 artifact inventory drifted: {case['case_id']}")
        for role, filename in ARTIFACT_NAMES.items():
            path = case_dir / filename
            if not path.is_file() or recorded[role] != file_sha256(path):
                raise ValueError(f"spatial-v4 artifact drifted: {case['case_id']}:{role}")
        raw = result.get("raw_observation_tuples")
        if not isinstance(raw, list) or len(raw) != 20:
            raise ValueError(f"spatial-v4 observations incomplete: {case['case_id']}")
        for item in raw:
            identity = {
                "stimulus_digest": case["stimulus"]["stimulus_digest"],
                "dataset_role": "holdout",
                "gpu_uuid": result["gpu_uuid"],
                "replication_label": result["replication_label"],
                "repetition": item["repetition"],
                "run_identity_digest": run_identity["run_identity_digest"],
            }
            digest = stable_json_digest(identity)
            if item.get("observation_identity_digest") != digest:
                raise ValueError(f"spatial-v4 observation drifted: {case['case_id']}")
            if digest in observation_ids:
                raise ValueError("spatial-v4 observation identity duplicated")
            observation_ids.add(digest)
        summary = summarize_raw_pairs(raw)
        observed = float(summary["paired_delta_median_s"])
        if observed <= 0:
            raise ValueError(f"spatial-v4 body is non-positive: {case['case_id']}")
        projection = spatial_fit.predict_spatial_v4_body_s(case["stimulus"], pack)
        predicted = float(projection["predicted_body_s"])
        signed_error = (predicted - observed) / observed
        rows.append(
            {
                "case_id": case["case_id"],
                "purpose": case["purpose"],
                "stimulus": case["stimulus"],
                "observed_body_s": observed,
                "predicted_body_s": predicted,
                "signed_relative_error": signed_error,
                "absolute_relative_error": abs(signed_error),
                "projection": projection,
                "result_digest": result["result_digest"],
            }
        )
    expected_observations = int(manifest["case_count"]) * 20
    if len(observation_ids) != expected_observations:
        raise ValueError("spatial-v4 observation count is incomplete")

    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        stimulus = row["stimulus"]
        for label in (
            f"participants={stimulus['participating_threads']}",
            f"width={stimulus['semantic_access_bytes']}",
            f"rounds={stimulus['max_accesses_per_thread']}",
            f"grid={stimulus['grid_ctas']}",
        ):
            groups[label].append(row)
    overall = _metrics(rows)
    group_metrics = {label: _metrics(values) for label, values in sorted(groups.items())}
    passed = overall["over_25_percent_count"] == 0 and all(
        item["maximum_absolute_relative_error"] <= 0.25
        for item in group_metrics.values()
    )
    report = {
        "schema_version": "h200-transfer-spatial-holdout-report/v4",
        "status": "pass" if passed else "fail_retire_holdout",
        "holdout_used_for_fitting": False,
        "product_installation_allowed": passed,
        "inventory_digest": manifest["inventory_digest"],
        "model_pack_digest": pack["pack_digest"],
        "model_pack_sha256": file_sha256(pack_path),
        "analyzer_source_sha256": file_sha256(Path(__file__)),
        "fitter_source_sha256": file_sha256(Path(spatial_fit.__file__)),
        "compilation_digest": compilation["compilation_digest"],
        "run_identity_digest": run_identity["run_identity_digest"],
        "gpu_uuid": run_identity["gpu_uuid"],
        "case_count": len(rows),
        "observation_count": len(observation_ids),
        "overall_metrics": overall,
        "group_metrics": group_metrics,
        "rows": rows,
    }
    report["report_digest"] = stable_json_digest(report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--model-pack", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    report = analyze_spatial_v4_holdout(
        manifest=json.loads(arguments.manifest.read_text(encoding="utf-8")),
        pack_path=arguments.model_pack,
        results_dir=arguments.results_dir,
    )
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
