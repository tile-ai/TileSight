"""Build spatial-v4 with discrete execution and continuous memory service.

The retired v3 holdout showed that an overflow CTA does not form an isolated
single-SM memory-service round after all resident traffic drains.  V4 retains
discrete occupancy waves for CTA-local completion.  Memory service has two
parts: assignment cohorts inside the initial resident window, followed by the
continuous device-resource demand of overflow CTAs as resident slots release.
No free parameter is introduced.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

if __package__:
    from tools.fit_h200_transfer_calibration import _validate_observation_artifact
    from tools.fit_h200_transfer_composition_v2 import (
        _validate_composition_observations,
    )
    from tools.tileops_cupti_validation import file_sha256, stable_json_digest
else:
    from fit_h200_transfer_calibration import _validate_observation_artifact
    from fit_h200_transfer_composition_v2 import _validate_composition_observations
    from tileops_cupti_validation import file_sha256, stable_json_digest


def _validate_baseline_pack(pack: Mapping[str, Any]) -> None:
    payload = {key: value for key, value in pack.items() if key != "pack_digest"}
    if pack.get("pack_digest") != stable_json_digest(payload):
        raise ValueError("baseline transfer pack digest drifted")
    if pack.get("schema_version") != "h200-direct-global-store-model/v1":
        raise ValueError("v4 requires the reviewed v1 transfer calibration")
    if pack.get("source", {}).get("holdout_or_p3_read") is not False:
        raise ValueError("baseline transfer pack discloses validation leakage")


def _local_per_execution_wave_s(
    stimulus: Mapping[str, Any], pack: Mapping[str, Any]
) -> float:
    local = pack["local_completion"]
    active_warps = math.ceil(int(stimulus["participating_threads"]) / 32)
    return (
        int(local["startup_cycles"])
        + int(local["cycles_per_access_round"])
        * int(stimulus["max_accesses_per_thread"])
        + int(local["cycles_per_active_warp"]) * active_warps
    ) / int(local["sm_clock_hz"])


def _initial_resident_service_cohorts(
    stimulus: Mapping[str, Any], pack: Mapping[str, Any]
) -> list[dict[str, Any]]:
    """Project cohorts already resident when the finite launch is established."""

    service = pack["resource_service"]
    sm_count = int(stimulus["target"]["sm_count"])
    single_cta_rate = float(
        service["per_sm_bandwidth_bytes_per_s_by_residency"]["1"]
    )
    device_rate = float(service["device_bandwidth_bytes_per_s"])
    physical_bytes_per_cta = (
        math.ceil(int(stimulus["total_logical_bytes_per_cta"]) / 128) * 128
    )
    residency = int(stimulus["requested_resident_ctas_per_sm"])
    resident_capacity = sm_count * residency
    remaining = min(int(stimulus["grid_ctas"]), resident_capacity)
    rounds: list[dict[str, Any]] = []
    while remaining:
        active_ctas = min(remaining, sm_count)
        capacity = min(device_rate, active_ctas * single_cta_rate)
        duration_s = physical_bytes_per_cta * active_ctas / capacity
        rounds.append(
            {
                "cohort_index": len(rounds),
                "active_ctas": active_ctas,
                "active_physical_sms": active_ctas,
                "effective_bandwidth_bytes_per_s": capacity,
                "resource_service_s": duration_s,
            }
        )
        remaining -= active_ctas
    return rounds


def predict_spatial_v4_body_s(
    stimulus: Mapping[str, Any], pack: Mapping[str, Any]
) -> dict[str, Any]:
    """Return finite-launch body cost without device admission."""

    sm_count = int(stimulus["target"]["sm_count"])
    residency = int(stimulus["requested_resident_ctas_per_sm"])
    execution_wave_capacity = sm_count * residency
    execution_wave_count = math.ceil(
        int(stimulus["grid_ctas"]) / execution_wave_capacity
    )
    local_per_wave_s = _local_per_execution_wave_s(stimulus, pack)
    local_wave_sum_s = local_per_wave_s * execution_wave_count
    resident_cohorts = _initial_resident_service_cohorts(stimulus, pack)
    resident_service_sum_s = sum(
        float(item["resource_service_s"]) for item in resident_cohorts
    )
    physical_bytes_per_cta = (
        math.ceil(int(stimulus["total_logical_bytes_per_cta"]) / 128) * 128
    )
    overflow_ctas = max(
        int(stimulus["grid_ctas"]) - execution_wave_capacity,
        0,
    )
    overflow_service_s = (
        physical_bytes_per_cta
        * overflow_ctas
        / float(pack["resource_service"]["device_bandwidth_bytes_per_s"])
    )
    service_total_s = resident_service_sum_s + overflow_service_s
    acceptance = int(
        pack["finite_acceptance"][
            "largest_demonstrated_cta_acceptance_bytes"
        ]
    )
    if physical_bytes_per_cta <= acceptance:
        predicted_s = local_wave_sum_s
        completion_policy = "local_completion_with_deferred_resource_service"
    else:
        predicted_s = max(local_wave_sum_s, service_total_s)
        completion_policy = "complete_overlap_of_distinct_spatial_clocks"
    return {
        "predicted_body_s": predicted_s,
        "completion_policy": completion_policy,
        "physical_bytes_per_cta": physical_bytes_per_cta,
        "execution_wave_capacity": execution_wave_capacity,
        "execution_wave_count": execution_wave_count,
        "local_completion_per_execution_wave_s": local_per_wave_s,
        "local_completion_wave_sum_s": local_wave_sum_s,
        "initial_resident_service_cohort_count": len(resident_cohorts),
        "initial_resident_service_sum_s": resident_service_sum_s,
        "initial_resident_service_cohorts": resident_cohorts,
        "overflow_ctas": overflow_ctas,
        "overflow_resource_service_s": overflow_service_s,
        "resource_service_total_s": service_total_s,
    }


def _metrics(rows: Sequence[Mapping[str, Any]], pack: Mapping[str, Any]) -> dict[str, Any]:
    errors: list[float] = []
    signed: list[float] = []
    for row in rows:
        predicted = float(
            predict_spatial_v4_body_s(row["stimulus"], pack)["predicted_body_s"]
        )
        observed = float(row["summary"]["paired_delta_median_s"])
        error = (predicted - observed) / observed
        errors.append(abs(error))
        signed.append(error)
    return {
        "case_count": len(rows),
        "over_25_percent_count": sum(error > 0.25 for error in errors),
        "median_absolute_relative_error": statistics.median(errors),
        "mean_absolute_relative_error": statistics.fmean(errors),
        "maximum_absolute_relative_error": max(errors),
        "mean_signed_relative_error": statistics.fmean(signed),
    }


def fit_spatial_v4(
    *,
    original_calibration: Mapping[str, Any],
    composition_calibration: Mapping[str, Any],
    baseline_pack: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    _validate_observation_artifact(original_calibration)
    _validate_composition_observations(composition_calibration)
    _validate_baseline_pack(baseline_pack)

    original_completion = [
        row
        for row in original_calibration["rows"]
        if row["purpose"] == "completion_surface"
    ]
    composition_rows = list(composition_calibration["rows"])
    service_above_acceptance = [
        row
        for row in original_calibration["rows"]
        if row["purpose"] == "service_surface"
        and int(row["stimulus"]["total_logical_bytes_per_cta"])
        > int(
            baseline_pack["finite_acceptance"][
                "largest_demonstrated_cta_acceptance_bytes"
            ]
        )
    ]
    acceptance_rows = [*original_completion, *composition_rows]
    acceptance_metrics = _metrics(acceptance_rows, baseline_pack)
    service_audit_metrics = _metrics(service_above_acceptance, baseline_pack)
    passed = (
        acceptance_metrics["over_25_percent_count"] == 0
        and acceptance_metrics["maximum_absolute_relative_error"] <= 0.25
        and service_audit_metrics["over_25_percent_count"] == 0
        and service_audit_metrics["maximum_absolute_relative_error"] <= 0.25
    )

    group_rows: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in acceptance_rows:
        stimulus = row["stimulus"]
        source = (
            "composition"
            if row["purpose"] == "composition_surface"
            else "original_completion"
        )
        for label in (
            f"source={source}",
            f"grid={stimulus['grid_ctas']}",
            f"residency={stimulus['requested_resident_ctas_per_sm']}",
            f"rounds={stimulus['max_accesses_per_thread']}",
            f"width={stimulus['semantic_access_bytes']}",
        ):
            group_rows[label].append(row)
    group_metrics = {
        label: _metrics(rows, baseline_pack)
        for label, rows in sorted(group_rows.items())
    }

    pack = {
        "schema_version": "h200-direct-global-store-model/v4",
        "status": (
            "frozen_for_spatial_v4_holdout" if passed else "calibration_gate_failed"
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
            "finite_launch_projection": (
                "sum assignment cohorts inside the initial resident window; "
                "overflow CTAs join continuous device-resource service as slots release"
            ),
            "completion_relation_policy": (
                "service is deferred at or below the demonstrated per-CTA "
                "acceptance; otherwise compose after finite spatial projection"
            ),
        },
        "finite_acceptance": baseline_pack["finite_acceptance"],
        "phase_composition": {
            "family": "resident_cohorts_plus_continuous_overflow",
            "formula": "max(local_completion_wave_sum_s, initial_resident_service_sum_s + overflow_resource_service_s)",
            "parameters": {},
            "local_clock": "occupancy_execution_wave",
            "service_clock": "initial_resident_assignment_cohort_then_continuous_device_resource",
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
            "retired_v1_holdout_read_for_fit": False,
            "retired_v3_holdout_read_for_structural_diagnosis": True,
            "retired_v3_holdout_read_for_parameter_fit": False,
            "new_holdout_read_for_fit": False,
        },
        "validity": {
            "bound": "achievable",
            "calibration_gate_passed": passed,
            "product_installation_allowed": False,
            "next_gate": "spatial_v4_one_shot_holdout" if passed else None,
        },
    }
    pack["pack_digest"] = stable_json_digest(pack)
    report = {
        "schema_version": "h200-transfer-spatial-fit-report/v4",
        "status": "pass" if passed else "fail",
        "retired_v1_holdout_read_for_fit": False,
        "retired_v3_holdout_read_for_structural_diagnosis": True,
        "retired_v3_holdout_read_for_parameter_fit": False,
        "new_holdout_read_for_fit": False,
        "selection": {
            "family": "resident_cohorts_plus_continuous_overflow",
            "free_parameter_count": 0,
            "derived_after_failed_v3_holdout": True,
            "holdout_unrevealed": True,
        },
        "acceptance_metrics": acceptance_metrics,
        "service_surface_above_acceptance_audit": service_audit_metrics,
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
    pack, report = fit_spatial_v4(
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
