"""Compare TileSight finite-DAG predictions with an external CUPTI K-sweep."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cupti-dir", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--block-k", type=int, default=32)
    parser.add_argument("--k-values", type=int, nargs="+", default=(1024, 2048, 4096, 8192))
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def _fit_payload(fit) -> dict[str, float | int]:
    return {
        "intercept_us": fit.intercept_s * 1.0e6,
        "slope_ns_per_k_tile": fit.slope_s_per_iteration * 1.0e9,
        "r_squared": fit.r_squared,
        "point_count": fit.point_count,
    }


def main() -> None:
    args = _parse_args()
    from tilesight_for_tilelang.gemm_validation import (
        CuptiSweepPoint,
        fit_cupti_k_sweep,
        read_nsys_kernel_summary,
    )

    cupti_points = tuple(
        read_nsys_kernel_summary(
            args.cupti_dir / f"grid132_k{k}.kernel-summary.csv",
            k=k,
            block_k=args.block_k,
        )
        for k in args.k_values
    )
    model_reports = tuple(
        json.loads((args.model_dir / f"model_grid132_k{k}.json").read_text(encoding="utf-8"))
        for k in args.k_values
    )
    model_points = tuple(
        CuptiSweepPoint(
            k=k,
            block_k=args.block_k,
            average_s=report["model"]["kernel_body_us"] * 1.0e-6,
            median_s=report["model"]["kernel_body_us"] * 1.0e-6,
            minimum_s=0.0,
            maximum_s=0.0,
            standard_deviation_s=0.0,
            instances=1,
            source=str(args.model_dir / f"model_grid132_k{k}.json"),
        )
        for k, report in zip(args.k_values, model_reports)
    )
    cupti_fit = fit_cupti_k_sweep(cupti_points)
    model_fit = fit_cupti_k_sweep(model_points)
    cases = []
    for measured, modeled, report in zip(cupti_points, model_points, model_reports):
        cases.append(
            {
                "k": measured.k,
                "k_tiles": measured.iterations,
                "cupti_average_us": measured.average_s * 1.0e6,
                "cupti_median_us": measured.median_s * 1.0e6,
                "cupti_stddev_us": measured.standard_deviation_s * 1.0e6,
                "model_kernel_body_us": modeled.average_s * 1.0e6,
                "model_over_cupti_average": modeled.average_s / measured.average_s,
                "model_minus_cupti_us": (
                    modeled.average_s - measured.average_s
                )
                * 1.0e6,
                "absolute_percentage_error": abs(
                    modeled.average_s - measured.average_s
                )
                / measured.average_s,
                "model_first_completed_iteration_ns": report["model"][
                    "first_completed_iteration_ns"
                ],
                "model_steady_ii_ns": report["model"]["steady_ii_ns"],
                "model_pre_loop_ns": report["model"]["pre_loop_ns"],
                "model_drain_ns": report["model"]["drain_ns"],
                "model_post_loop_ns": report["model"]["post_loop_ns"],
                "model_wgmma_phase_latency_ns": report["model"].get(
                    "wgmma_phase_latency_ns"
                ),
            }
        )
    report = {
        "experiment": "h200_tilelang_gemm_workload_dag_vs_cupti",
        "timing_source": "CUPTI activity timestamps",
        "cupti_affine_fit": _fit_payload(cupti_fit),
        "model_affine_fit": _fit_payload(model_fit),
        "steady_slope_ratio_model_over_cupti": (
            model_fit.slope_s_per_iteration / cupti_fit.slope_s_per_iteration
        ),
        "intercept_delta_us_model_minus_cupti": (
            model_fit.intercept_s - cupti_fit.intercept_s
        )
        * 1.0e6,
        "cases": cases,
    }
    rendered = json.dumps(report, indent=2, sort_keys=True)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
