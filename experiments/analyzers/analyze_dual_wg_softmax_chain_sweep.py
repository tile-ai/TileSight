"""Fit the two-consumer online-softmax advance time from CUPTI data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from tilesight_for_tilelang.gemm_validation import (  # noqa: E402
    fit_cupti_k_sweep,
    read_nsys_kernel_summary,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input_dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--statistic", choices=("average", "median"), default="average")
    parser.add_argument("--sm-clock-mhz", type=int)
    parser.add_argument("--memory-clock-mhz", type=int)
    parser.add_argument(
        "--single-wg-latency-ns",
        type=float,
        help="Optional independently measured one-WG dependent latency.",
    )
    args = parser.parse_args()

    records = []
    for metadata_path in args.input_dir.glob("*.metadata.json"):
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        count = int(metadata["chain_iterations_per_cta"])
        summary_path = metadata_path.with_name(
            metadata_path.name.replace(".metadata.json", ".kernel-summary.csv")
        )
        point = read_nsys_kernel_summary(summary_path, k=count, block_k=1)
        records.append((count, metadata, point))
    records.sort(key=lambda item: item[0])
    if len(records) < 2:
        raise ValueError("need at least two dual-WG softmax sweep points")

    reference = records[0][1]
    invariants = (
        "grid_ctas",
        "softmax_operations_per_chain_iteration",
        "fragment_shape_per_consumer_wg",
        "score_dtype",
        "qk_input_dtype",
        "state_dtype",
        "implementation",
        "physical_threads",
        "producer_warpgroups_per_cta",
        "consumer_warpgroups_per_cta",
        "register_allocation_per_thread",
        "captured_iterations",
        "gpu_name",
        "sm_count",
        "scale",
        "includes_causal_mask_loop",
        "includes_probability_cast",
        "includes_output_rescale",
        "layout_anchor",
    )
    for _count, metadata, _point in records[1:]:
        for field in invariants:
            if metadata[field] != reference[field]:
                raise ValueError(f"dual-WG softmax sweep disagrees on {field}")

    fit = fit_cupti_k_sweep(
        tuple(item[2] for item in records),
        statistic=args.statistic,
    )
    operations_per_iteration = int(
        reference["softmax_operations_per_chain_iteration"]
    )
    aggregate_service_ns_per_op = (
        fit.slope_s_per_iteration * 1.0e9 / operations_per_iteration
    )
    output = {
        "experiment": "h200_tileops_dual_wg_online_softmax_service_calibration",
        "key": {
            field: reference[field]
            for field in invariants
            if field != "captured_iterations"
        },
        "dual_wg_advance_s_per_iteration": fit.slope_s_per_iteration,
        "dual_wg_advance_ns_per_iteration": fit.slope_s_per_iteration * 1.0e9,
        "aggregate_service_ns_per_softmax_op": aggregate_service_ns_per_op,
        "aggregate_service_interpretation": (
            "dual-WG elapsed slope divided by two operations; use as a "
            "shared-resource service estimate only when the dual-WG slope "
            "exceeds the independently measured single-WG latency"
        ),
        "single_wg_dependent_latency_ns": args.single_wg_latency_ns,
        "dual_to_single_latency_ratio": (
            None
            if args.single_wg_latency_ns is None
            else fit.slope_s_per_iteration
            * 1.0e9
            / args.single_wg_latency_ns
        ),
        "fitted_intercept_s": fit.intercept_s,
        "r_squared": fit.r_squared,
        "fit_iteration_min": records[0][0],
        "fit_iteration_max": records[-1][0],
        "repetitions_per_point": int(reference["captured_iterations"]),
        "statistic": args.statistic,
        "timing_source": "CUPTI activity",
        "provenance": {
            "kind": "local_workload_microbenchmark",
            "source": "TileOps dual-consumer online-softmax service sweep",
            "gpu_name": reference["gpu_name"],
            "sm_clock_mhz": args.sm_clock_mhz,
            "memory_clock_mhz": args.memory_clock_mhz,
            "timing_source": "CUPTI activity",
            "tags": {
                "expected_clock_guard_used": args.sm_clock_mhz is not None,
                "generated_cuda_audited": True,
                "disjoint_slab_per_launch": True,
            },
        },
        "affine_intercept_not_applied": True,
        "points": [
            {
                "chain_iterations": count,
                "average_us": point.average_s * 1.0e6,
                "median_us": point.median_s * 1.0e6,
                "stddev_us": point.standard_deviation_s * 1.0e6,
            }
            for count, _metadata, point in records
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(output, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
