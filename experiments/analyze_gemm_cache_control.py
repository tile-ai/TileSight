"""Fit paired cold/hot GEMM K-sweeps to localize a memory-model gap."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cold-dir", type=Path, required=True)
    parser.add_argument("--hot-dir", type=Path, required=True)
    parser.add_argument("--k-values", type=int, nargs="+", default=(256, 512, 1024))
    parser.add_argument("--block-k", type=int, default=32)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    from tilesight_for_tilelang.gemm_validation import (
        fit_cupti_k_sweep,
        read_nsys_kernel_summary,
    )

    def load(directory: Path):
        return tuple(
            read_nsys_kernel_summary(
                directory / f"grid132_k{k}.kernel-summary.csv",
                k=k,
                block_k=args.block_k,
            )
            for k in args.k_values
        )

    cold = load(args.cold_dir)
    hot = load(args.hot_dir)
    cold_average = fit_cupti_k_sweep(cold, statistic="average")
    cold_median = fit_cupti_k_sweep(cold, statistic="median")
    hot_average = fit_cupti_k_sweep(hot, statistic="average")
    hot_median = fit_cupti_k_sweep(hot, statistic="median")

    def fit_payload(fit):
        return {
            "intercept_us": fit.intercept_s * 1.0e6,
            "slope_ns_per_k_tile": fit.slope_s_per_iteration * 1.0e9,
            "r_squared": fit.r_squared,
        }

    report = {
        "experiment": "paired_cold_hot_tilelang_gemm_k_sweep",
        "cold": {
            "average_fit": fit_payload(cold_average),
            "median_fit": fit_payload(cold_median),
        },
        "hot": {
            "average_fit": fit_payload(hot_average),
            "median_fit": fit_payload(hot_median),
        },
        "median_cold_over_hot_slope": (
            cold_median.slope_s_per_iteration / hot_median.slope_s_per_iteration
        ),
        "cases": [
            {
                "k": cold_point.k,
                "cold_median_us": cold_point.median_s * 1.0e6,
                "hot_median_us": hot_point.median_s * 1.0e6,
                "cold_minus_hot_median_us": (
                    cold_point.median_s - hot_point.median_s
                )
                * 1.0e6,
            }
            for cold_point, hot_point in zip(cold, hot)
        ],
    }
    rendered = json.dumps(report, indent=2, sort_keys=True)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
