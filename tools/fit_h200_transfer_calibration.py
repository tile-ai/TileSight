"""Fit the frozen H200 direct-store completion/service calibration only.

The fitter deliberately accepts the calibration observation artifact rather
than a generic table.  It therefore cannot consume holdout or P3 timings by
accident.  The resulting pack is eligible for the one-shot holdout, but is not
installed into the product profile by this tool.
"""

from __future__ import annotations

import argparse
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


TIMING_QUANTUM_S = 32e-9
SM_CLOCK_HZ = 1_500_000_000
SERVICE_LARGE_LAUNCH_BYTES = 20 * 2**20
SERVICE_TAIL_PHYSICAL_SMS = 44


def _median(values: Sequence[float], label: str) -> float:
    if not values:
        raise ValueError(f"no calibration rows identify {label}")
    return statistics.median(values)


def _observed_s(row: Mapping[str, Any]) -> float:
    value = float(row["summary"]["paired_delta_median_s"])
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"non-positive fitted observation: {row['case_id']}")
    return value


def _active_physical_sms(row: Mapping[str, Any]) -> int:
    stimulus = row["stimulus"]
    residency = int(stimulus["requested_resident_ctas_per_sm"])
    active_slots = min(
        int(stimulus["grid_ctas"]),
        132 * residency,
    )
    return min(132, math.ceil(active_slots / residency))


def _validate_observation_artifact(observations: Mapping[str, Any]) -> None:
    expected = build_transfer_inventories()["calibration"]
    if observations.get("schema_version") != (
        "h200-transfer-calibration-observations/v1"
    ):
        raise ValueError("unsupported transfer observation schema")
    if observations.get("selection_or_fit_performed") is not False:
        raise ValueError("input observations have already selected or fitted a model")
    if observations.get("holdout_or_p3_read") is not False:
        raise ValueError("input observations disclose holdout or P3 access")
    if observations.get("inventory_digest") != expected["inventory_digest"]:
        raise ValueError("fitter accepts the frozen calibration inventory only")
    if observations.get("program_contract_digest") != expected["program_contract"][
        "program_contract_digest"
    ]:
        raise ValueError("transfer program contract drifted")
    if observations.get("case_count") != expected["case_count"]:
        raise ValueError("transfer calibration case count is incomplete")
    analyzer_digest = observations.get("analyzer_source_sha256")
    if (
        not isinstance(analyzer_digest, str)
        or len(analyzer_digest) != 64
        or any(character not in "0123456789abcdef" for character in analyzer_digest)
    ):
        raise ValueError("transfer analyzer source digest is missing or malformed")
    payload = {
        key: value for key, value in observations.items() if key != "artifact_digest"
    }
    if observations.get("artifact_digest") != stable_json_digest(payload):
        raise ValueError("transfer observation artifact digest drifted")
    rows = observations.get("rows")
    if not isinstance(rows, list) or len(rows) != expected["case_count"]:
        raise ValueError("transfer calibration rows are incomplete")
    expected_ids = [case["case_id"] for case in expected["cases"]]
    if [row.get("case_id") for row in rows] != expected_ids:
        raise ValueError("transfer calibration row order drifted")
    for row, case in zip(rows, expected["cases"], strict=True):
        if row.get("stimulus") != case["stimulus"]:
            raise ValueError(f"transfer calibration stimulus drifted: {case['case_id']}")
        _observed_s(row)


def _device_bandwidth(rows: Sequence[Mapping[str, Any]]) -> tuple[float, list[str]]:
    selected = [
        row
        for row in rows
        if row["purpose"] == "service_surface"
        and int(row["launch_logical_bytes"]) >= SERVICE_LARGE_LAUNCH_BYTES
        and int(row["stimulus"]["max_accesses_per_thread"]) >= 32
        and _active_physical_sms(row) == 132
    ]
    rates = [int(row["launch_logical_bytes"]) / _observed_s(row) for row in selected]
    return _median(rates, "saturated device store bandwidth"), [
        str(row["case_id"]) for row in selected
    ]


def _per_sm_bandwidth_by_residency(
    rows: Sequence[Mapping[str, Any]],
) -> tuple[dict[int, float], dict[int, list[str]]]:
    rates: dict[int, float] = {}
    sources: dict[int, list[str]] = {}
    for residency in (1, 4, 8):
        selected = [
            row
            for row in rows
            if row["purpose"] == "service_surface"
            and int(row["stimulus"]["requested_resident_ctas_per_sm"])
            == residency
            and int(row["stimulus"]["grid_ctas"])
            == SERVICE_TAIL_PHYSICAL_SMS * residency
            and int(row["stimulus"]["max_accesses_per_thread"]) in {32, 128}
        ]
        values = [
            int(row["launch_logical_bytes"])
            / _observed_s(row)
            / SERVICE_TAIL_PHYSICAL_SMS
            for row in selected
        ]
        rates[residency] = _median(values, f"residency-{residency} per-SM bandwidth")
        sources[residency] = [str(row["case_id"]) for row in selected]

    # Residency two is present in the one-wave completion matrix.  Restrict
    # selection to the large, 128-round tail rows so instruction completion is
    # not mistaken for a memory-capacity slope.
    selected = [
        row
        for row in rows
        if row["purpose"] == "completion_surface"
        and int(row["stimulus"]["requested_resident_ctas_per_sm"]) == 2
        and int(row["stimulus"]["grid_ctas"]) == 88
        and int(row["stimulus"]["max_accesses_per_thread"]) == 128
        and int(row["launch_logical_bytes"]) >= SERVICE_LARGE_LAUNCH_BYTES
    ]
    values = [
        int(row["launch_logical_bytes"])
        / _observed_s(row)
        / SERVICE_TAIL_PHYSICAL_SMS
        for row in selected
    ]
    rates[2] = _median(values, "residency-2 per-SM bandwidth")
    sources[2] = [str(row["case_id"]) for row in selected]
    return dict(sorted(rates.items())), dict(sorted(sources.items()))


def _service_capacity(
    row: Mapping[str, Any],
    *,
    device_bandwidth: float,
    per_sm_bandwidth: Mapping[int, float],
) -> float:
    residency = int(row["stimulus"]["requested_resident_ctas_per_sm"])
    return min(
        device_bandwidth,
        _active_physical_sms(row) * float(per_sm_bandwidth[residency]),
    )


def _relative_error(predicted_s: float, observed_s: float) -> float:
    return abs(predicted_s - observed_s) / max(observed_s, TIMING_QUANTUM_S)


def _fit_local_completion_cycles(
    rows: Sequence[Mapping[str, Any]],
    *,
    device_bandwidth: float,
    per_sm_bandwidth: Mapping[int, float],
) -> tuple[dict[str, int], dict[str, Any]]:
    selected = [row for row in rows if row["purpose"] == "completion_surface"]
    candidates: list[tuple[tuple[float, ...], tuple[int, int, int]]] = []
    for startup_cycles in range(150, 221):
        for round_cycles in range(30, 51):
            for active_warp_cycles in range(13):
                errors: list[float] = []
                for row in selected:
                    stimulus = row["stimulus"]
                    derived = row["derived_context"]
                    local_s = (
                        startup_cycles
                        + round_cycles
                        * int(stimulus["max_accesses_per_thread"])
                        + active_warp_cycles
                        * int(derived["active_warps_per_cta"])
                    ) / SM_CLOCK_HZ
                    service_s = int(row["launch_logical_bytes"]) / _service_capacity(
                        row,
                        device_bandwidth=device_bandwidth,
                        per_sm_bandwidth=per_sm_bandwidth,
                    )
                    errors.append(
                        _relative_error(max(local_s, service_s), _observed_s(row))
                    )
                score = (
                    float(sum(error > 0.25 for error in errors)),
                    statistics.median(errors),
                    statistics.fmean(errors),
                    max(errors),
                )
                candidates.append(
                    (score, (startup_cycles, round_cycles, active_warp_cycles))
                )
    candidates.sort()
    score, values = candidates[0]
    parameters = {
        "startup_cycles": values[0],
        "cycles_per_access_round": values[1],
        "cycles_per_active_warp": values[2],
    }
    metrics = {
        "case_count": len(selected),
        "over_25_percent_count": int(score[0]),
        "median_absolute_relative_error": score[1],
        "mean_absolute_relative_error": score[2],
        "maximum_absolute_relative_error": score[3],
        "case_ids": [str(row["case_id"]) for row in selected],
        "candidate_domain": {
            "startup_cycles": [150, 220],
            "cycles_per_access_round": [30, 50],
            "cycles_per_active_warp": [0, 12],
        },
        "selection_order": [
            "over_25_percent_count",
            "median_absolute_relative_error",
            "mean_absolute_relative_error",
            "maximum_absolute_relative_error",
        ],
    }
    return parameters, metrics


def _deferred_service_evidence(
    rows: Sequence[Mapping[str, Any]],
    *,
    device_bandwidth: float,
    per_sm_bandwidth: Mapping[int, float],
) -> dict[str, Any]:
    service_rows = [row for row in rows if row["purpose"] == "service_surface"]
    violations: list[Mapping[str, Any]] = []
    backlog_lower_bounds: list[float] = []
    for row in service_rows:
        capacity = _service_capacity(
            row,
            device_bandwidth=device_bandwidth,
            per_sm_bandwidth=per_sm_bandwidth,
        )
        blocking_s = int(row["launch_logical_bytes"]) / capacity
        observed_s = _observed_s(row)
        if observed_s < 0.75 * blocking_s:
            violations.append(row)
            backlog_lower_bounds.append(
                max(0.0, int(row["launch_logical_bytes"]) - capacity * observed_s)
            )
    if not violations:
        raise ValueError("calibration does not distinguish deferred store service")
    anchor_bytes = max(
        int(row["stimulus"]["total_logical_bytes_per_cta"])
        for row in violations
    )
    lower_bound = math.floor(max(backlog_lower_bounds) / 128) * 128
    return {
        "classification": "deferred_hbm_service_with_finite_acceptance",
        "universal_blocking_hypothesis_rejected": True,
        "rejection_rule": "observed < 0.75 * full-launch service time",
        "rejection_case_ids": [str(row["case_id"]) for row in violations],
        "largest_demonstrated_cta_acceptance_bytes": anchor_bytes,
        "global_acceptance_backlog_lower_bound_bytes": lower_bound,
        "exact_global_buffer_capacity_identified": False,
        "interpretation": (
            "kernel completion can precede HBM drain; HBM demand remains a "
            "resource service and must constrain steady recurrence/backpressure"
        ),
    }


def fit_transfer_model(
    observations: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return a frozen holdout candidate pack and its calibration report."""

    _validate_observation_artifact(observations)
    rows = observations["rows"]
    device_bandwidth, device_sources = _device_bandwidth(rows)
    per_sm_bandwidth, per_sm_sources = _per_sm_bandwidth_by_residency(rows)
    local_parameters, local_metrics = _fit_local_completion_cycles(
        rows,
        device_bandwidth=device_bandwidth,
        per_sm_bandwidth=per_sm_bandwidth,
    )
    if local_metrics["over_25_percent_count"]:
        raise ValueError("completion calibration does not satisfy its 25% fit gate")
    deferred = _deferred_service_evidence(
        rows,
        device_bandwidth=device_bandwidth,
        per_sm_bandwidth=per_sm_bandwidth,
    )
    expected = build_transfer_inventories()["calibration"]
    pack = {
        "schema_version": "h200-direct-global-store-model/v1",
        "status": "frozen_for_one_shot_holdout",
        "target": expected["target"],
        "supported_workload": {
            "direction": "write",
            "dependency_chain": "independent_accesses",
            "address_layout": "lane_major_contiguous_disjoint",
            "coalescing_policy": "ideal_contiguous",
            "semantic_access_bytes": [4, 8, 16],
            "participating_threads": [8, 512],
            "max_accesses_per_thread": [1, 512],
            "block_threads": [128, 512],
            "requested_resident_ctas_per_sm": [1, 8],
        },
        "local_completion": {
            "formula": (
                "(startup_cycles + cycles_per_access_round * "
                "max_accesses_per_thread + cycles_per_active_warp * "
                "ceil(participating_threads / 32)) / sm_clock_hz"
            ),
            "sm_clock_hz": SM_CLOCK_HZ,
            **local_parameters,
        },
        "resource_service": {
            "resource": "memory.ddr",
            "formula": (
                "physical_bytes * active_logical_slots / "
                "min(device_bandwidth_bytes_per_s, active_physical_sms * "
                "interpolated_per_sm_bandwidth_bytes_per_s(residency))"
            ),
            "device_bandwidth_bytes_per_s": device_bandwidth,
            "per_sm_bandwidth_bytes_per_s_by_residency": {
                str(key): value for key, value in per_sm_bandwidth.items()
            },
            "residency_interpolation": "piecewise_linear_between_measured_anchors",
            "physical_bytes_owner": "cache_hierarchy_projector",
            "completion_relation": "deferred",
        },
        "finite_acceptance": {
            key: value
            for key, value in deferred.items()
            if key
            in {
                "largest_demonstrated_cta_acceptance_bytes",
                "global_acceptance_backlog_lower_bound_bytes",
                "exact_global_buffer_capacity_identified",
            }
        },
        "source": {
            "inventory_digest": observations["inventory_digest"],
            "program_contract_digest": observations["program_contract_digest"],
            "observation_artifact_digest": observations["artifact_digest"],
            "compilation_digest": observations["compilation_digest"],
            "run_identity_digest": observations["run_identity_digest"],
            "gpu_uuid": observations["gpu_uuid"],
            "analyzer_source_sha256": observations["analyzer_source_sha256"],
            "fitter_source_sha256": file_sha256(Path(__file__)),
            "timing_source": "paired_external_cupti_activity_timestamp",
            "holdout_or_p3_read": False,
        },
        "validity": {
            "bound": "achievable",
            "buffer_capacity_is_lower_bound_only": True,
            "product_installation_allowed": False,
            "next_gate": "one_shot_holdout",
        },
    }
    pack["pack_digest"] = stable_json_digest(pack)
    report = {
        "schema_version": "h200-transfer-calibration-fit-report/v1",
        "selection_or_fit_performed": True,
        "holdout_or_p3_read": False,
        "input_observation_artifact_digest": observations["artifact_digest"],
        "model_pack_digest": pack["pack_digest"],
        "local_completion_fit": local_metrics,
        "service_fit": {
            "device_bandwidth_source_case_ids": device_sources,
            "per_sm_bandwidth_source_case_ids_by_residency": {
                str(key): value for key, value in per_sm_sources.items()
            },
            "device_bandwidth_bytes_per_s": device_bandwidth,
            "per_sm_bandwidth_bytes_per_s_by_residency": {
                str(key): value for key, value in per_sm_bandwidth.items()
            },
        },
        "service_hypothesis": deferred,
    }
    report["report_digest"] = stable_json_digest(report)
    return pack, report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--observations", type=Path, required=True)
    parser.add_argument("--output-pack", type=Path, required=True)
    parser.add_argument("--output-report", type=Path, required=True)
    arguments = parser.parse_args()
    observations = json.loads(arguments.observations.read_text(encoding="utf-8"))
    pack, report = fit_transfer_model(observations)
    arguments.output_pack.parent.mkdir(parents=True, exist_ok=True)
    arguments.output_report.parent.mkdir(parents=True, exist_ok=True)
    arguments.output_pack.write_text(
        json.dumps(pack, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    arguments.output_report.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
