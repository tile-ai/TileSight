"""Fit a WGMMA dependent macro-iteration latency from CUPTI K-sweep data."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from tilesight_for_tilelang.calibration import (
    CalibrationProvenance,
    WgmmaWorkloadCalibration,
    WgmmaWorkloadKey,
)
from tilesight_for_tilelang.gemm_validation import (
    fit_cupti_k_sweep,
    read_nsys_kernel_summary,
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("input_dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--architecture", default="h200")
    parser.add_argument("--sm-clock-mhz", type=int, default=1500)
    parser.add_argument("--statistic", choices=("average", "median"), default="average")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    records = []
    for metadata_path in args.input_dir.glob("*.metadata.json"):
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        iterations = int(metadata["macro_iterations_per_cta"])
        summary_path = metadata_path.with_name(
            metadata_path.name.replace(".metadata.json", ".kernel-summary.csv")
        )
        point = read_nsys_kernel_summary(summary_path, k=iterations, block_k=1)
        records.append((iterations, metadata, point))
    records.sort(key=lambda item: item[0])
    if len(records) < 2:
        raise ValueError("need at least two WGMMA sweep points")

    reference = records[0][1]
    invariants = (
        "grid_ctas",
        "tile",
        "instruction_shape",
        "instructions_per_macro_iteration",
        "operand_mode",
        "transpose_a",
        "transpose_b",
        "input_dtype",
        "accumulator_dtype",
        "consumer_warpgroups_per_cta",
        "wait_group",
        "captured_iterations",
        "gpu_name",
        "sm_count",
    )
    for _iterations, metadata, _point in records[1:]:
        for field in invariants:
            if metadata[field] != reference[field]:
                raise ValueError(f"WGMMA sweep disagrees on {field}")
    fit = fit_cupti_k_sweep(
        tuple(item[2] for item in records),
        statistic=args.statistic,
    )
    im, inn, ik = (int(item) for item in reference["instruction_shape"])
    profile = WgmmaWorkloadCalibration(
        key=WgmmaWorkloadKey(
            architecture=args.architecture,
            instruction_m=im,
            instruction_n=inn,
            instruction_k=ik,
            instructions_per_iteration=int(
                reference["instructions_per_macro_iteration"]
            ),
            operand_mode=str(reference["operand_mode"]),
            input_dtype=str(reference["input_dtype"]),
            accumulator_dtype=str(reference["accumulator_dtype"]),
            consumer_warpgroups_per_cta=int(reference["consumer_warpgroups_per_cta"]),
            active_ctas=int(reference["grid_ctas"]),
            resident_ctas_per_sm=1,
            wait_group=int(reference["wait_group"]),
        ),
        dependent_latency_s_per_iteration=fit.slope_s_per_iteration,
        fitted_intercept_s=fit.intercept_s,
        r_squared=fit.r_squared,
        fit_iteration_min=records[0][0],
        fit_iteration_max=records[-1][0],
        repetitions_per_point=int(reference["captured_iterations"]),
        statistic=args.statistic,
        provenance=CalibrationProvenance(
            kind="local_workload_microbenchmark",
            source=(
                f"TileLang {reference['operand_mode']} WGMMA dependency-chain K-sweep"
            ),
            timing_source="CUPTI activity",
            gpu_name=str(reference["gpu_name"]),
            sm_clock_mhz=args.sm_clock_mhz,
            tags={
                "disjoint_slab_per_launch": True,
                "generated_cuda_audited": True,
                "affine_intercept_not_applied": True,
                "transpose_a": bool(reference.get("transpose_a", False)),
                "transpose_b": bool(reference.get("transpose_b", True)),
            },
        ),
    )
    output = {
        "experiment": "h200_tilelang_wgmma_dependency_latency_calibration",
        "profile": asdict(profile),
        "points": [
            {
                "macro_iterations": iterations,
                "average_us": point.average_s * 1.0e6,
                "median_us": point.median_s * 1.0e6,
                "stddev_us": point.standard_deviation_s * 1.0e6,
            }
            for iterations, _metadata, point in records
        ],
        "modeling_note": (
            "The slope binds Timing.latency. Tensor ResourceTiming.service_time "
            "continues to come from the independent sustained GEMM calibration."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(output, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
