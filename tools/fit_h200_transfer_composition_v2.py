"""Select an explicit transfer Phase composition from calibration data only."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

if __package__:
    from tools.fit_h200_transfer_calibration import _validate_observation_artifact
    from tools.h200_transfer_composition_inventory_v2 import (
        build_composition_v2_inventories,
    )
    from tools.tileops_cupti_validation import file_sha256, stable_json_digest
else:
    from fit_h200_transfer_calibration import _validate_observation_artifact
    from h200_transfer_composition_inventory_v2 import (
        build_composition_v2_inventories,
    )
    from tileops_cupti_validation import file_sha256, stable_json_digest


def _validate_composition_observations(value: Mapping[str, Any]) -> None:
    expected = build_composition_v2_inventories()["calibration"]
    if value.get("schema_version") != "h200-transfer-composition-observations/v2":
        raise ValueError("unsupported composition observation schema")
    if value.get("selection_or_fit_performed") is not False:
        raise ValueError("composition observations already selected a model")
    if value.get("retired_holdout_or_new_holdout_read") is not False:
        raise ValueError("composition observations disclose holdout access")
    if value.get("inventory_digest") != expected["inventory_digest"]:
        raise ValueError("composition fitter accepts the frozen calibration only")
    if value.get("program_contract_digest") != expected["program_contract"][
        "program_contract_digest"
    ]:
        raise ValueError("composition program contract drifted")
    payload = {key: item for key, item in value.items() if key != "artifact_digest"}
    if value.get("artifact_digest") != stable_json_digest(payload):
        raise ValueError("composition observation digest drifted")
    rows = value.get("rows")
    if not isinstance(rows, list) or len(rows) != expected["case_count"]:
        raise ValueError("composition observations are incomplete")
    if [row.get("case_id") for row in rows] != [
        case["case_id"] for case in expected["cases"]
    ]:
        raise ValueError("composition observation order drifted")
    for row, case in zip(rows, expected["cases"], strict=True):
        if row.get("stimulus") != case["stimulus"]:
            raise ValueError(f"composition stimulus drifted: {case['case_id']}")
        observed = float(row["summary"]["paired_delta_median_s"])
        if not math.isfinite(observed) or observed <= 0:
            raise ValueError(f"composition observation is invalid: {case['case_id']}")


def _interpolate(anchors: Mapping[str, Any], residency: int) -> float:
    points = sorted((int(key), float(value)) for key, value in anchors.items())
    for key, value in points:
        if key == residency:
            return value
    for index in range(len(points) - 1):
        left_key, left = points[index]
        right_key, right = points[index + 1]
        if left_key < residency < right_key:
            fraction = (residency - left_key) / (right_key - left_key)
            return left + fraction * (right - left)
    raise ValueError("residency is outside service support")


def _parts(row: Mapping[str, Any], baseline: Mapping[str, Any]) -> tuple[float, float]:
    stimulus = row["stimulus"]
    local = baseline["local_completion"]
    active_warps = math.ceil(int(stimulus["participating_threads"]) / 32)
    local_s = (
        int(local["startup_cycles"])
        + int(local["cycles_per_access_round"])
        * int(stimulus["max_accesses_per_thread"])
        + int(local["cycles_per_active_warp"]) * active_warps
    ) / int(local["sm_clock_hz"])
    residency = int(stimulus["requested_resident_ctas_per_sm"])
    active_slots = min(int(stimulus["grid_ctas"]), 132 * residency)
    active_sms = min(132, math.ceil(active_slots / residency))
    service = baseline["resource_service"]
    capacity = min(
        float(service["device_bandwidth_bytes_per_s"]),
        active_sms
        * _interpolate(
            service["per_sm_bandwidth_bytes_per_s_by_residency"], residency
        ),
    )
    service_s = (
        int(stimulus["total_logical_bytes_per_cta"]) * active_slots / capacity
    )
    return local_s, service_s


def _overlap_complete(_rounds: int, _parameters: Mapping[str, float]) -> float:
    return 1.0


def _overlap_fixed(_rounds: int, parameters: Mapping[str, float]) -> float:
    return float(parameters["fraction"])


def _overlap_log_round(rounds: int, parameters: Mapping[str, float]) -> float:
    return min(
        1.0,
        max(
            0.0,
            float(parameters["intercept"])
            + float(parameters["slope_per_log2_round"]) * math.log2(rounds),
        ),
    )


def _metrics(
    rows: Sequence[Mapping[str, Any]],
    *,
    baseline: Mapping[str, Any],
    overlap: Callable[[int, Mapping[str, float]], float],
    parameters: Mapping[str, float],
) -> dict[str, Any]:
    errors: list[float] = []
    signed: list[float] = []
    for row in rows:
        local_s, service_s = _parts(row, baseline)
        stimulus = row["stimulus"]
        acceptance = int(
            baseline["finite_acceptance"][
                "largest_demonstrated_cta_acceptance_bytes"
            ]
        )
        if int(stimulus["total_logical_bytes_per_cta"]) <= acceptance:
            # This is the independently demonstrated deferred region: local
            # completion may precede HBM drain, while the full service remains
            # present for recurrence/backpressure accounting.
            predicted = local_s
        else:
            fraction = overlap(
                int(stimulus["max_accesses_per_thread"]), parameters
            )
            predicted = local_s + service_s - fraction * min(local_s, service_s)
        observed = float(row["summary"]["paired_delta_median_s"])
        signed_error = (predicted - observed) / observed
        signed.append(signed_error)
        errors.append(abs(signed_error))
    return {
        "case_count": len(rows),
        "over_25_percent_count": sum(error > 0.25 for error in errors),
        "median_absolute_relative_error": statistics.median(errors),
        "mean_absolute_relative_error": statistics.fmean(errors),
        "maximum_absolute_relative_error": max(errors),
        "mean_signed_relative_error": statistics.fmean(signed),
    }


def _score(metrics: Mapping[str, Any]) -> tuple[float, ...]:
    return (
        float(metrics["over_25_percent_count"]),
        float(metrics["maximum_absolute_relative_error"]),
        float(metrics["median_absolute_relative_error"]),
        float(metrics["mean_absolute_relative_error"]),
    )


def _candidate_families(
    rows: Sequence[Mapping[str, Any]], baseline: Mapping[str, Any]
) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    complete_metrics = _metrics(
        rows,
        baseline=baseline,
        overlap=_overlap_complete,
        parameters={},
    )
    candidates.append(
        {
            "family": "complete_overlap",
            "complexity_rank": 0,
            "formula": "max(local_completion_s, resource_service_s)",
            "parameters": {},
            "metrics": complete_metrics,
        }
    )

    fixed_options: list[tuple[tuple[float, ...], float, dict[str, Any]]] = []
    for step in range(41):
        fraction = step / 40
        metrics = _metrics(
            rows,
            baseline=baseline,
            overlap=_overlap_fixed,
            parameters={"fraction": fraction},
        )
        fixed_options.append((_score(metrics), fraction, metrics))
    _, fraction, fixed_metrics = min(fixed_options)
    candidates.append(
        {
            "family": "fixed_partial_overlap",
            "complexity_rank": 1,
            "formula": (
                "local_completion_s + resource_service_s - overlap_fraction * "
                "min(local_completion_s, resource_service_s)"
            ),
            "parameters": {"fraction": fraction},
            "metrics": fixed_metrics,
            "search_domain": {"fraction": [0.0, 1.0, 0.025]},
        }
    )

    log_options: list[
        tuple[tuple[float, ...], float, float, dict[str, Any]]
    ] = []
    for intercept_step in range(21):
        intercept = intercept_step / 20
        for slope_step in range(-8, 9):
            slope = slope_step / 40
            parameters = {
                "intercept": intercept,
                "slope_per_log2_round": slope,
            }
            metrics = _metrics(
                rows,
                baseline=baseline,
                overlap=_overlap_log_round,
                parameters=parameters,
            )
            log_options.append((_score(metrics), intercept, slope, metrics))
    _, intercept, slope, log_metrics = min(log_options)
    candidates.append(
        {
            "family": "log_round_partial_overlap",
            "complexity_rank": 2,
            "formula": (
                "local + service - clamp(intercept + slope * log2(rounds), 0, 1) "
                "* min(local, service)"
            ),
            "parameters": {
                "intercept": intercept,
                "slope_per_log2_round": slope,
            },
            "metrics": log_metrics,
            "search_domain": {
                "intercept": [0.0, 1.0, 0.05],
                "slope_per_log2_round": [-0.2, 0.2, 0.025],
            },
        }
    )
    return candidates


def fit_composition_v2(
    *,
    original_calibration: Mapping[str, Any],
    composition_calibration: Mapping[str, Any],
    baseline_pack: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    _validate_observation_artifact(original_calibration)
    _validate_composition_observations(composition_calibration)
    baseline_payload = {
        key: value for key, value in baseline_pack.items() if key != "pack_digest"
    }
    if baseline_pack.get("pack_digest") != stable_json_digest(baseline_payload):
        raise ValueError("baseline transfer pack digest drifted")
    if baseline_pack.get("source", {}).get("holdout_or_p3_read") is not False:
        raise ValueError("baseline transfer pack discloses validation leakage")
    rows = [
        *[
            row
            for row in original_calibration["rows"]
            if row["purpose"] == "completion_surface"
        ],
        *composition_calibration["rows"],
    ]
    candidates = _candidate_families(rows, baseline_pack)
    eligible = [
        item
        for item in candidates
        if item["metrics"]["over_25_percent_count"] == 0
        and item["metrics"]["maximum_absolute_relative_error"] <= 0.25
    ]
    selected = min(eligible, key=lambda item: item["complexity_rank"]) if eligible else min(
        candidates, key=lambda item: _score(item["metrics"])
    )
    passed = bool(eligible)

    by_source: dict[str, list[Mapping[str, Any]]] = {
        "original_calibration": [
            row
            for row in original_calibration["rows"]
            if row["purpose"] == "completion_surface"
        ],
        "composition_calibration": list(composition_calibration["rows"]),
    }
    overlap_functions = {
        "complete_overlap": _overlap_complete,
        "fixed_partial_overlap": _overlap_fixed,
        "log_round_partial_overlap": _overlap_log_round,
    }
    source_metrics = {
        name: _metrics(
            source_rows,
            baseline=baseline_pack,
            overlap=overlap_functions[selected["family"]],
            parameters=selected["parameters"],
        )
        for name, source_rows in by_source.items()
    }
    grouped_rows: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        stimulus = row["stimulus"]
        for label in (
            f"rounds={stimulus['max_accesses_per_thread']}",
            f"participants={stimulus['participating_threads']}",
            f"width={stimulus['semantic_access_bytes']}",
            f"grid={stimulus['grid_ctas']}",
        ):
            grouped_rows[label].append(row)
    group_metrics = {
        label: _metrics(
            values,
            baseline=baseline_pack,
            overlap=overlap_functions[selected["family"]],
            parameters=selected["parameters"],
        )
        for label, values in sorted(grouped_rows.items())
    }
    pack = {
        "schema_version": "h200-direct-global-store-model/v2",
        "status": (
            "frozen_for_composition_v2_holdout"
            if passed
            else "calibration_gate_failed"
        ),
        "target": baseline_pack["target"],
        "supported_workload": baseline_pack["supported_workload"],
        "local_completion": baseline_pack["local_completion"],
        "resource_service": {
            **{
                key: value
                for key, value in baseline_pack["resource_service"].items()
                if key != "completion_relation"
            },
            "completion_relation_policy": (
                "deferred when physical bytes per CTA <= "
                "largest_demonstrated_cta_acceptance_bytes; otherwise "
                "completion-visible with calibrated phase overlap"
            ),
        },
        "finite_acceptance": baseline_pack["finite_acceptance"],
        "phase_composition": {
            key: value
            for key, value in selected.items()
            if key in {"family", "formula", "parameters"}
        },
        "source": {
            "original_calibration_artifact_digest": original_calibration[
                "artifact_digest"
            ],
            "composition_calibration_artifact_digest": composition_calibration[
                "artifact_digest"
            ],
            "baseline_pack_digest": baseline_pack["pack_digest"],
            "fitter_source_sha256": file_sha256(Path(__file__)),
            "retired_holdout_read_for_fit": False,
            "new_holdout_read_for_fit": False,
        },
        "validity": {
            "bound": "achievable",
            "calibration_gate_passed": passed,
            "product_installation_allowed": False,
            "next_gate": "composition_v2_one_shot_holdout" if passed else None,
        },
    }
    pack["pack_digest"] = stable_json_digest(pack)
    report = {
        "schema_version": "h200-transfer-composition-fit-report/v2",
        "status": "pass" if passed else "fail",
        "retired_holdout_read_for_fit": False,
        "new_holdout_read_for_fit": False,
        "candidate_families": candidates,
        "selection_rule": "lowest complexity family satisfying every 25% calibration gate",
        "selected_family": selected["family"],
        "selected_parameters": selected["parameters"],
        "overall_metrics": selected["metrics"],
        "source_metrics": source_metrics,
        "group_metrics": group_metrics,
        "model_pack_digest": pack["pack_digest"],
    }
    report["report_digest"] = stable_json_digest(report)
    return pack, report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--original-calibration", type=Path, required=True)
    parser.add_argument("--composition-calibration", type=Path, required=True)
    parser.add_argument("--baseline-pack", type=Path, required=True)
    parser.add_argument("--output-pack", type=Path, required=True)
    parser.add_argument("--output-report", type=Path, required=True)
    arguments = parser.parse_args()
    pack, report = fit_composition_v2(
        original_calibration=json.loads(
            arguments.original_calibration.read_text(encoding="utf-8")
        ),
        composition_calibration=json.loads(
            arguments.composition_calibration.read_text(encoding="utf-8")
        ),
        baseline_pack=json.loads(arguments.baseline_pack.read_text(encoding="utf-8")),
    )
    arguments.output_pack.parent.mkdir(parents=True, exist_ok=True)
    arguments.output_report.parent.mkdir(parents=True, exist_ok=True)
    arguments.output_pack.write_text(
        json.dumps(pack, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    arguments.output_report.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
