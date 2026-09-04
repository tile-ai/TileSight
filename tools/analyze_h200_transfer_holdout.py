"""Validate the frozen H200 transfer holdout and compare it once to a pack."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import defaultdict
from collections.abc import Mapping, Sequence
from itertools import pairwise
from pathlib import Path
from typing import Any

if __package__:
    from tools.analyze_h200_transfer_calibration import (
        _validate_digest,
        summarize_raw_pairs,
    )
    from tools.h200_transfer_calibration_inventory import build_transfer_inventories
    from tools.tileops_cupti_validation import file_sha256, stable_json_digest
else:
    from analyze_h200_transfer_calibration import _validate_digest, summarize_raw_pairs
    from h200_transfer_calibration_inventory import build_transfer_inventories
    from tileops_cupti_validation import file_sha256, stable_json_digest


def _interpolate_residency_rate(
    anchors: Mapping[str, Any], residency: int
) -> float:
    points = sorted((int(key), float(value)) for key, value in anchors.items())
    if residency < points[0][0] or residency > points[-1][0]:
        raise ValueError("holdout residency is outside model support")
    for key, value in points:
        if residency == key:
            return value
    for (left_key, left), (right_key, right) in pairwise(points):
        if left_key < residency < right_key:
            fraction = (residency - left_key) / (right_key - left_key)
            return left + fraction * (right - left)
    raise AssertionError("residency interpolation interval is missing")


def _wave_shapes(stimulus: Mapping[str, Any], sm_count: int) -> list[tuple[int, int]]:
    residency = int(stimulus["requested_resident_ctas_per_sm"])
    capacity = sm_count * residency
    remaining = int(stimulus["grid_ctas"])
    result: list[tuple[int, int]] = []
    while remaining:
        active_slots = min(remaining, capacity)
        result.append((active_slots, min(sm_count, math.ceil(active_slots / residency))))
        remaining -= active_slots
    return result


def predict_holdout_body_s(
    stimulus: Mapping[str, Any], pack: Mapping[str, Any]
) -> dict[str, Any]:
    """Project the frozen two-level completion/service model onto one launch."""

    support = pack["supported_workload"]
    for name in ("direction", "dependency_chain", "address_layout"):
        if stimulus[name] != support[name]:
            raise ValueError(f"holdout {name} is outside model support")
    if int(stimulus["semantic_access_bytes"]) not in {
        int(value) for value in support["semantic_access_bytes"]
    }:
        raise ValueError("holdout semantic_access_bytes is outside model support")
    for name in (
        "participating_threads",
        "max_accesses_per_thread",
        "block_threads",
        "requested_resident_ctas_per_sm",
    ):
        value = int(stimulus[name])
        lower, upper = support[name]
        if value < int(lower) or value > int(upper):
            raise ValueError(f"holdout {name} is outside model support")

    local = pack["local_completion"]
    active_warps = math.ceil(int(stimulus["participating_threads"]) / 32)
    issue_s = (
        int(local["startup_cycles"])
        + int(local["cycles_per_access_round"])
        * int(stimulus["max_accesses_per_thread"])
        + int(local["cycles_per_active_warp"]) * active_warps
    ) / int(local["sm_clock_hz"])

    service = pack["resource_service"]
    per_sm_rate = _interpolate_residency_rate(
        service["per_sm_bandwidth_bytes_per_s_by_residency"],
        int(stimulus["requested_resident_ctas_per_sm"]),
    )
    device_rate = float(service["device_bandwidth_bytes_per_s"])
    cta_acceptance = int(
        pack["finite_acceptance"]["largest_demonstrated_cta_acceptance_bytes"]
    )
    global_acceptance = int(
        pack["finite_acceptance"][
            "global_acceptance_backlog_lower_bound_bytes"
        ]
    )
    logical_bytes_per_cta = int(stimulus["total_logical_bytes_per_cta"])
    # All frozen holdout stores are aligned multiples of 128 bytes.  The
    # cache projector owns this conversion in production; spell it out here
    # so the holdout evaluates the same physical-byte contract.
    physical_bytes_per_cta = math.ceil(logical_bytes_per_cta / 128) * 128
    blocking_bytes_per_cta = max(0, physical_bytes_per_cta - cta_acceptance)
    wave_records: list[dict[str, Any]] = []
    wave_completion_s = 0.0
    for active_slots, active_sms in _wave_shapes(stimulus, 132):
        bandwidth = min(device_rate, active_sms * per_sm_rate)
        backpressure_s = blocking_bytes_per_cta * active_slots / bandwidth
        completion_s = max(issue_s, backpressure_s)
        wave_completion_s += completion_s
        wave_records.append(
            {
                "active_logical_slots": active_slots,
                "active_physical_sms": active_sms,
                "effective_bandwidth_bytes_per_s": bandwidth,
                "issue_completion_s": issue_s,
                "within_wave_backpressure_s": backpressure_s,
                "wave_completion_s": completion_s,
            }
        )
    launch_physical_bytes = physical_bytes_per_cta * int(stimulus["grid_ctas"])
    global_backpressure_s = max(0, launch_physical_bytes - global_acceptance) / (
        device_rate
    )
    predicted = max(wave_completion_s, global_backpressure_s)
    return {
        "predicted_body_s": predicted,
        "wave_completion_sum_s": wave_completion_s,
        "global_backpressure_s": global_backpressure_s,
        "physical_bytes_per_cta": physical_bytes_per_cta,
        "launch_physical_bytes": launch_physical_bytes,
        "active_warps_per_cta": active_warps,
        "interpolated_per_sm_bandwidth_bytes_per_s": per_sm_rate,
        "wave_records": wave_records,
    }


def _relative_error(predicted: float, observed: float) -> float:
    return abs(predicted - observed) / observed


def _metrics(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    errors = [float(row["absolute_relative_error"]) for row in rows]
    return {
        "case_count": len(rows),
        "median_absolute_relative_error": statistics.median(errors),
        "mean_absolute_relative_error": statistics.fmean(errors),
        "maximum_absolute_relative_error": max(errors),
        "over_25_percent_count": sum(error > 0.25 for error in errors),
    }


def _validate_run(
    *, manifest: Mapping[str, Any], pack_path: Path, results_dir: Path
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    compilation = json.loads(
        (results_dir / "compilation.json").read_text(encoding="utf-8")
    )
    run_identity = json.loads(
        (results_dir / "run-identity.json").read_text(encoding="utf-8")
    )
    index = json.loads((results_dir / "results-index.json").read_text(encoding="utf-8"))
    _validate_digest(compilation, "compilation_digest", "holdout compilation")
    _validate_digest(run_identity, "run_identity_digest", "holdout run identity")
    _validate_digest(index, "index_digest", "holdout results index")
    pack_sha = file_sha256(pack_path)
    if run_identity.get("dataset_role") != "holdout":
        raise ValueError("holdout run role drifted")
    if run_identity.get("model_pack_sha256") != pack_sha:
        raise ValueError("holdout run is not bound to the supplied model pack")
    if run_identity.get("inventory_digest") != manifest["inventory_digest"]:
        raise ValueError("holdout run inventory drifted")
    if run_identity.get("compilation_digest") != compilation["compilation_digest"]:
        raise ValueError("holdout compilation/run identity mismatch")
    if index.get("dataset_role") != "holdout" or index.get("fit_allowed") is not False:
        raise ValueError("holdout result index role drifted")
    if index.get("inventory_digest") != manifest["inventory_digest"]:
        raise ValueError("holdout result index inventory drifted")
    if index.get("run_identity_digest") != run_identity["run_identity_digest"]:
        raise ValueError("holdout result index/run identity mismatch")
    if index.get("result_count") != manifest["case_count"]:
        raise ValueError("holdout run is incomplete")
    if run_identity.get("case_ids") != [case["case_id"] for case in manifest["cases"]]:
        raise ValueError("holdout case order is incomplete or drifted")
    binary = results_dir / "h200-transfer-calibration-control"
    sass = results_dir / "h200-transfer-calibration-control.sass"
    if compilation.get("binary_sha256") != file_sha256(binary):
        raise ValueError("holdout binary drifted after capture")
    if compilation.get("sass_sha256") != file_sha256(sass):
        raise ValueError("holdout SASS drifted after capture")
    return compilation, run_identity, index


def analyze_holdout(
    *, manifest: Mapping[str, Any], pack_path: Path, results_dir: Path
) -> dict[str, Any]:
    expected = build_transfer_inventories()["holdout"]
    if manifest != expected:
        raise ValueError("holdout manifest differs from the frozen builder")
    pack = json.loads(pack_path.read_text(encoding="utf-8"))
    pack_payload = {key: value for key, value in pack.items() if key != "pack_digest"}
    if pack.get("pack_digest") != stable_json_digest(pack_payload):
        raise ValueError("holdout model pack digest drifted")
    if pack.get("status") != "frozen_for_one_shot_holdout":
        raise ValueError("model pack is not eligible for one-shot holdout")
    compilation, run_identity, index = _validate_run(
        manifest=manifest, pack_path=pack_path, results_dir=results_dir
    )
    indexed = {item["case_id"]: item["result_digest"] for item in index["results"]}
    artifact_names = {
        "nsys_report": "capture.nsys-rep",
        "metadata": "metadata.json",
        "summary": "kernel-summary.csv",
        "trace": "kernel-trace.csv",
        "gpu_monitor": "gpu-monitor.json",
    }
    rows: list[dict[str, Any]] = []
    observation_ids: set[str] = set()
    for case in manifest["cases"]:
        case_dir = results_dir / case["case_id"].replace(".", "-")
        result = json.loads((case_dir / "result.json").read_text(encoding="utf-8"))
        _validate_digest(result, "result_digest", f"holdout result {case['case_id']}")
        if result.get("result_digest") != indexed.get(case["case_id"]):
            raise ValueError(f"holdout result index drifted: {case['case_id']}")
        if result.get("case_spec_digest") != case["case_spec_digest"]:
            raise ValueError(f"holdout case specification drifted: {case['case_id']}")
        if result.get("stimulus") != case["stimulus"]:
            raise ValueError(f"holdout stimulus drifted: {case['case_id']}")
        if result.get("dataset_role") != "holdout" or result.get("fit_allowed"):
            raise ValueError(f"holdout result role drifted: {case['case_id']}")
        if result.get("run_identity_digest") != run_identity["run_identity_digest"]:
            raise ValueError(f"holdout run identity drifted: {case['case_id']}")
        recorded = result.get("artifact_sha256")
        if not isinstance(recorded, dict) or set(recorded) != set(artifact_names):
            raise ValueError(f"holdout artifact inventory drifted: {case['case_id']}")
        for role, filename in artifact_names.items():
            path = case_dir / filename
            if not path.is_file() or recorded[role] != file_sha256(path):
                raise ValueError(f"holdout artifact drifted: {case['case_id']}:{role}")
        raw = result.get("raw_observation_tuples")
        if not isinstance(raw, list) or len(raw) != 20:
            raise ValueError(f"holdout raw observations are incomplete: {case['case_id']}")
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
                raise ValueError(f"holdout observation identity drifted: {case['case_id']}")
            if digest in observation_ids:
                raise ValueError("holdout observation identity is duplicated")
            observation_ids.add(digest)
        summary = summarize_raw_pairs(raw)
        observed = float(summary["paired_delta_median_s"])
        if observed <= 0:
            raise ValueError(f"holdout paired body is non-positive: {case['case_id']}")
        projection = predict_holdout_body_s(case["stimulus"], pack)
        error = _relative_error(float(projection["predicted_body_s"]), observed)
        rows.append(
            {
                "case_id": case["case_id"],
                "purpose": case["purpose"],
                "stimulus": case["stimulus"],
                "observed_body_s": observed,
                "predicted_body_s": projection["predicted_body_s"],
                "signed_relative_error": (
                    float(projection["predicted_body_s"]) - observed
                )
                / observed,
                "absolute_relative_error": error,
                "projection": projection,
                "result_digest": result["result_digest"],
            }
        )
    expected_observations = manifest["case_count"] * 20
    if len(observation_ids) != expected_observations:
        raise ValueError("holdout observation count is incomplete")
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        stimulus = row["stimulus"]
        labels = (
            f"purpose={row['purpose']}",
            f"block_threads={stimulus['block_threads']}",
            f"participants={stimulus['participating_threads']}",
            f"width={stimulus['semantic_access_bytes']}",
            f"rounds={stimulus['max_accesses_per_thread']}",
            f"residency={stimulus['requested_resident_ctas_per_sm']}",
        )
        for label in labels:
            groups[label].append(row)
    overall = _metrics(rows)
    group_metrics = {label: _metrics(values) for label, values in sorted(groups.items())}
    passed = overall["over_25_percent_count"] == 0 and all(
        item["maximum_absolute_relative_error"] <= 0.25
        for item in group_metrics.values()
    )
    report = {
        "schema_version": "h200-transfer-holdout-report/v1",
        "status": "pass" if passed else "fail_retire_holdout",
        "holdout_used_for_fitting": False,
        "inventory_digest": manifest["inventory_digest"],
        "model_pack_digest": pack["pack_digest"],
        "model_pack_sha256": file_sha256(pack_path),
        "analyzer_source_sha256": file_sha256(Path(__file__)),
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
    report = analyze_holdout(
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
