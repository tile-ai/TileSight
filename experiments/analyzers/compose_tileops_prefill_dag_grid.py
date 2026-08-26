"""Compose a calibrated TileSight periodic-II envelope with persistent grid work."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dag-report", type=Path, required=True)
    parser.add_argument("--grid-breakdown", type=Path, required=True)
    parser.add_argument("--cupti-comparison", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def _relative_error(predicted: float, actual: float) -> float:
    return (predicted - actual) / actual


def main() -> None:
    args = _parse_args()
    dag = json.loads(args.dag_report.read_text(encoding="utf-8"))
    grid = json.loads(args.grid_breakdown.read_text(encoding="utf-8"))
    cupti = json.loads(args.cupti_comparison.read_text(encoding="utf-8"))

    best_ii_ns = float(dag["schedule"]["best_ii_ns"])
    worst_ii_ns = float(dag["schedule"]["worst_ii_ns"])
    actual_by_sequence = {
        int(point["sequence"]): float(point["cupti_average_us"])
        for point in cupti["points"]
    }

    points = []
    for source in grid["points"]:
        sequence = int(source["sequence"])
        actual_us = actual_by_sequence[sequence]
        steady_iterations = int(source["critical_kv_iterations"]) - int(
            source["critical_tiles"]
        )
        prologue_us = float(source["prologue_us"])
        epilogue_us = float(source["epilogue_us"])
        best_us = (
            prologue_us
            + steady_iterations * best_ii_ns * 1.0e-3
            + epilogue_us
        )
        worst_us = (
            prologue_us
            + steady_iterations * worst_ii_ns * 1.0e-3
            + epilogue_us
        )
        inferred_actual_ii_ns = (
            (actual_us - prologue_us - epilogue_us)
            * 1.0e3
            / steady_iterations
        )
        points.append(
            {
                "sequence": sequence,
                "steady_iterations_on_critical_sm": steady_iterations,
                "retained_boundary_us": {
                    "prologue": prologue_us,
                    "epilogue": epilogue_us,
                },
                "prediction_us": {
                    "model_optimistic_best": best_us,
                    "legal_order_worst": worst_us,
                },
                "cupti_kernel_body_us": actual_us,
                "cupti_within_predicted_envelope": best_us <= actual_us <= worst_us,
                "relative_error": {
                    "model_optimistic_best": _relative_error(best_us, actual_us),
                    "legal_order_worst": _relative_error(worst_us, actual_us),
                },
                "inferred_actual_steady_ii_ns": inferred_actual_ii_ns,
                "actual_position_between_best_and_worst": (
                    (inferred_actual_ii_ns - best_ii_ns)
                    / (worst_ii_ns - best_ii_ns)
                ),
            }
        )

    output = {
        "experiment": "tileops_h200_prefill_dual_wg_dag_grid_validation",
        "timing_source": "CUPTI activity for kernel body; no CUDA events",
        "architecture": "locked H200, SM clock 1500 MHz",
        "dag_scope": dag["scope"],
        "periodic_ii_ns": {
            "model_optimistic_best": best_ii_ns,
            "legal_order_worst": worst_ii_ns,
            "resource_lower_bound": float(dag["lower_bounds_ns"]["resource"]),
        },
        "composition": {
            "formula": (
                "retained_prologue + (critical_kv_iterations - critical_tiles) "
                "* new_api_ii + retained_epilogue"
            ),
            "persistent_scheduler": grid["points"][0]["scheduler"],
            "physical_ctas": int(grid["points"][0]["physical_ctas"]),
            "boundary_source": (
                "TileSight legacy persistent-grid composer; periodic II replaced "
                "by the calibrated dual-consumer new API DAG"
            ),
            "launch_time_included": False,
        },
        "interpretation": {
            "best_is_achievable_bound_not_actual_point_prediction": True,
            "order_envelope_is_static_without_whole_kernel_fitting": True,
            "point_prediction_missing_fact": (
                "actual consumer-compute arbitration or a calibrated shared "
                "warp-issue resource coupling tensor and CUDA/SFU work"
            ),
        },
        "points": points,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(output, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
