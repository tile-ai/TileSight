"""Validate and summarize H200 transfer calibration observations without fitting."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

if __package__:
    from tools.h200_transfer_calibration_inventory import build_transfer_inventories
    from tools.tileops_cupti_validation import file_sha256, stable_json_digest
else:
    from h200_transfer_calibration_inventory import build_transfer_inventories
    from tileops_cupti_validation import file_sha256, stable_json_digest


def _percentile(values: Sequence[float], quantile: float) -> float:
    if not values:
        raise ValueError("percentile requires at least one value")
    if not 0 <= quantile <= 1:
        raise ValueError("quantile must be in [0, 1]")
    ordered = sorted(values)
    position = quantile * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def summarize_raw_pairs(raw: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Summarize paired CUPTI differences while retaining every raw value."""

    if not raw:
        raise ValueError("transfer calibration has no raw observation tuples")
    repetitions = [int(item["repetition"]) for item in raw]
    if repetitions != list(range(len(raw))):
        raise ValueError("transfer calibration repetitions are not contiguous")
    zero = [float(item["zero_activity_s"]) for item in raw]
    store = [float(item["store_activity_s"]) for item in raw]
    if any(value <= 0 or not math.isfinite(value) for value in zero + store):
        raise ValueError("transfer calibration contains invalid CUPTI duration")
    deltas = [right - left for left, right in zip(zero, store, strict=True)]
    return {
        "sample_count": len(raw),
        "zero_median_s": statistics.median(zero),
        "store_median_s": statistics.median(store),
        "difference_of_medians_s": statistics.median(store) - statistics.median(zero),
        "paired_delta_median_s": statistics.median(deltas),
        "paired_delta_mean_s": statistics.fmean(deltas),
        "paired_delta_p10_s": _percentile(deltas, 0.1),
        "paired_delta_p90_s": _percentile(deltas, 0.9),
        "paired_delta_minimum_s": min(deltas),
        "paired_delta_maximum_s": max(deltas),
        "nonpositive_pair_count": sum(value <= 0 for value in deltas),
        "raw_zero_activity_s": zero,
        "raw_store_activity_s": store,
        "raw_paired_delta_s": deltas,
    }


def _validate_digest(value: Mapping[str, Any], digest_field: str, label: str) -> None:
    payload = {key: item for key, item in value.items() if key != digest_field}
    if value.get(digest_field) != stable_json_digest(payload):
        raise ValueError(f"{label} digest drifted")


def _validate_run_root(
    *, manifest: Mapping[str, Any], results_dir: Path
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    compilation = json.loads(
        (results_dir / "compilation.json").read_text(encoding="utf-8")
    )
    run_identity = json.loads(
        (results_dir / "run-identity.json").read_text(encoding="utf-8")
    )
    index = json.loads((results_dir / "results-index.json").read_text(encoding="utf-8"))
    _validate_digest(compilation, "compilation_digest", "transfer compilation")
    _validate_digest(run_identity, "run_identity_digest", "transfer run identity")
    _validate_digest(index, "index_digest", "transfer results index")
    if run_identity.get("dataset_role") != "calibration":
        raise ValueError("transfer analyzer accepts calibration role only")
    if run_identity.get("model_pack_sha256") is not None:
        raise ValueError("calibration run unexpectedly binds a model pack")
    if run_identity.get("inventory_digest") != manifest["inventory_digest"]:
        raise ValueError("calibration run inventory differs from manifest")
    if run_identity.get("compilation_digest") != compilation["compilation_digest"]:
        raise ValueError("calibration run compilation identity drifted")
    if (
        index.get("dataset_role") != "calibration"
        or index.get("fit_allowed") is not True
    ):
        raise ValueError("calibration result index role contract drifted")
    if index.get("inventory_digest") != manifest["inventory_digest"]:
        raise ValueError("calibration result index inventory drifted")
    if index.get("run_identity_digest") != run_identity["run_identity_digest"]:
        raise ValueError("calibration index/run identity mismatch")
    if index.get("result_count") != manifest["case_count"]:
        raise ValueError("calibration run is incomplete")
    if run_identity.get("case_ids") != [case["case_id"] for case in manifest["cases"]]:
        raise ValueError("calibration run case order is incomplete or drifted")
    binary = results_dir / "h200-transfer-calibration-control"
    sass = results_dir / "h200-transfer-calibration-control.sass"
    if compilation.get("binary_sha256") != file_sha256(binary):
        raise ValueError("calibration binary drifted after capture")
    if compilation.get("sass_sha256") != file_sha256(sass):
        raise ValueError("calibration SASS drifted after capture")
    return compilation, run_identity, index


def build_calibration_observation_table(
    *, manifest: Mapping[str, Any], results_dir: Path
) -> dict[str, Any]:
    """Build an auditable table from one complete calibration run."""

    expected_manifest = build_transfer_inventories()["calibration"]
    if manifest != expected_manifest:
        raise ValueError("calibration manifest differs from the frozen builder")
    compilation, run_identity, index = _validate_run_root(
        manifest=manifest, results_dir=results_dir
    )
    indexed_results = {
        item["case_id"]: item["result_digest"] for item in index["results"]
    }
    if set(indexed_results) != {case["case_id"] for case in manifest["cases"]}:
        raise ValueError("calibration results index does not cover every frozen case")

    artifact_names = {
        "nsys_report": "capture.nsys-rep",
        "metadata": "metadata.json",
        "summary": "kernel-summary.csv",
        "trace": "kernel-trace.csv",
        "gpu_monitor": "gpu-monitor.json",
    }
    rows: list[dict[str, Any]] = []
    global_observation_ids: set[str] = set()
    for case in manifest["cases"]:
        case_dir = results_dir / case["case_id"].replace(".", "-")
        result = json.loads((case_dir / "result.json").read_text(encoding="utf-8"))
        _validate_digest(result, "result_digest", f"transfer result {case['case_id']}")
        if result.get("result_digest") != indexed_results[case["case_id"]]:
            raise ValueError(f"calibration index result drifted: {case['case_id']}")
        if result.get("case_spec_digest") != case["case_spec_digest"]:
            raise ValueError(
                f"calibration case specification drifted: {case['case_id']}"
            )
        if result.get("stimulus") != case["stimulus"]:
            raise ValueError(f"calibration stimulus drifted: {case['case_id']}")
        if result.get("run_identity_digest") != run_identity["run_identity_digest"]:
            raise ValueError(f"calibration run identity drifted: {case['case_id']}")
        if result.get("gpu_uuid") != run_identity["gpu_uuid"]:
            raise ValueError(f"calibration GPU identity drifted: {case['case_id']}")
        if (
            result.get("dataset_role") != "calibration"
            or result.get("fit_allowed") is not True
        ):
            raise ValueError(f"calibration result role drifted: {case['case_id']}")
        recorded_artifacts = result.get("artifact_sha256")
        if not isinstance(recorded_artifacts, dict) or set(recorded_artifacts) != set(
            artifact_names
        ):
            raise ValueError(
                f"calibration artifact inventory drifted: {case['case_id']}"
            )
        for role, filename in artifact_names.items():
            path = case_dir / filename
            if not path.is_file() or recorded_artifacts[role] != file_sha256(path):
                raise ValueError(
                    f"calibration artifact drifted: {case['case_id']}:{role}"
                )

        raw = result.get("raw_observation_tuples")
        if not isinstance(raw, list):
            raise TypeError(f"calibration raw tuples are missing: {case['case_id']}")
        if len(raw) != manifest["capture_contract"]["measurement_repetitions"]:
            raise ValueError(f"calibration raw tuple count drifted: {case['case_id']}")
        for item in raw:
            identity = {
                "stimulus_digest": case["stimulus"]["stimulus_digest"],
                "dataset_role": "calibration",
                "gpu_uuid": result["gpu_uuid"],
                "replication_label": result["replication_label"],
                "repetition": item["repetition"],
                "run_identity_digest": run_identity["run_identity_digest"],
            }
            digest = stable_json_digest(identity)
            if item.get("observation_identity_digest") != digest:
                raise ValueError(
                    f"calibration observation identity drifted: {case['case_id']}"
                )
            if digest in global_observation_ids:
                raise ValueError("calibration observation identity is duplicated")
            global_observation_ids.add(digest)
        summary = summarize_raw_pairs(raw)
        stimulus = case["stimulus"]
        positive_delta = summary["paired_delta_median_s"]
        launch_logical_bytes = (
            stimulus["grid_ctas"] * stimulus["total_logical_bytes_per_cta"]
        )
        aligned_bytes_per_cta = (
            math.ceil(stimulus["total_logical_bytes_per_cta"] / 128) * 128
        )
        logical_slots_per_wave = (
            manifest["target"]["sm_count"] * stimulus["requested_resident_ctas_per_sm"]
        )
        full_waves, tail_logical_slots = divmod(
            stimulus["grid_ctas"], logical_slots_per_wave
        )
        rows.append(
            {
                "case_id": case["case_id"],
                "case_spec_digest": case["case_spec_digest"],
                "purpose": case["purpose"],
                "stimulus": stimulus,
                "launch_logical_bytes": launch_logical_bytes,
                "derived_context": {
                    "active_warps_per_cta": math.ceil(
                        stimulus["participating_threads"] / 32
                    ),
                    "tilesight_ideal_aligned_l2_bytes_per_cta": (aligned_bytes_per_cta),
                    "tilesight_ideal_aligned_l2_bytes_per_launch": (
                        aligned_bytes_per_cta * stimulus["grid_ctas"]
                    ),
                    "logical_slots_per_full_wave": logical_slots_per_wave,
                    "full_wave_count": full_waves,
                    "tail_active_logical_slots": tail_logical_slots,
                    "tail_active_physical_sms": (
                        math.ceil(
                            tail_logical_slots
                            / stimulus["requested_resident_ctas_per_sm"]
                        )
                        if tail_logical_slots
                        else 0
                    ),
                    "wave_count": full_waves + bool(tail_logical_slots),
                },
                "paired_effective_logical_bytes_per_s": (
                    launch_logical_bytes / positive_delta
                    if positive_delta > 0
                    else None
                ),
                "summary": summary,
                "result_digest": result["result_digest"],
            }
        )
    expected_observations = (
        manifest["case_count"] * manifest["capture_contract"]["measurement_repetitions"]
    )
    if len(global_observation_ids) != expected_observations:
        raise ValueError("calibration observation count is incomplete")
    if index.get("observation_count") != expected_observations:
        raise ValueError("calibration index observation count is incomplete")
    artifact = {
        "schema_version": "h200-transfer-calibration-observations/v1",
        "selection_or_fit_performed": False,
        "holdout_or_p3_read": False,
        "inventory_digest": manifest["inventory_digest"],
        "program_contract_digest": manifest["program_contract"][
            "program_contract_digest"
        ],
        "compilation_digest": compilation["compilation_digest"],
        "run_identity_digest": run_identity["run_identity_digest"],
        "gpu_uuid": run_identity["gpu_uuid"],
        "analyzer_source_sha256": file_sha256(Path(__file__)),
        "case_count": len(rows),
        "observation_count": len(global_observation_ids),
        "rows": rows,
    }
    artifact["artifact_digest"] = stable_json_digest(artifact)
    return artifact


def _write_csv(path: Path, artifact: Mapping[str, Any]) -> None:
    fields = (
        "case_id",
        "purpose",
        "block_threads",
        "participating_threads",
        "semantic_access_bytes",
        "max_accesses_per_thread",
        "total_access_count",
        "total_logical_bytes_per_cta",
        "grid_ctas",
        "requested_resident_ctas_per_sm",
        "launch_logical_bytes",
        "active_warps_per_cta",
        "tilesight_ideal_aligned_l2_bytes_per_cta",
        "logical_slots_per_full_wave",
        "full_wave_count",
        "tail_active_logical_slots",
        "wave_count",
        "paired_delta_median_s",
        "paired_delta_p10_s",
        "paired_delta_p90_s",
        "nonpositive_pair_count",
        "paired_effective_logical_bytes_per_s",
    )
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        for row in artifact["rows"]:
            stimulus = row["stimulus"]
            summary = row["summary"]
            derived = row["derived_context"]
            writer.writerow(
                {
                    "case_id": row["case_id"],
                    "purpose": row["purpose"],
                    **{name: stimulus[name] for name in fields if name in stimulus},
                    "launch_logical_bytes": row["launch_logical_bytes"],
                    **{name: derived[name] for name in fields if name in derived},
                    "paired_delta_median_s": summary["paired_delta_median_s"],
                    "paired_delta_p10_s": summary["paired_delta_p10_s"],
                    "paired_delta_p90_s": summary["paired_delta_p90_s"],
                    "nonpositive_pair_count": summary["nonpositive_pair_count"],
                    "paired_effective_logical_bytes_per_s": row[
                        "paired_effective_logical_bytes_per_s"
                    ],
                }
            )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    arguments = parser.parse_args()
    manifest = json.loads(arguments.manifest.read_text(encoding="utf-8"))
    artifact = build_calibration_observation_table(
        manifest=manifest, results_dir=arguments.results_dir
    )
    arguments.output_json.parent.mkdir(parents=True, exist_ok=True)
    arguments.output_csv.parent.mkdir(parents=True, exist_ok=True)
    arguments.output_json.write_text(
        json.dumps(artifact, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    _write_csv(arguments.output_csv, artifact)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
