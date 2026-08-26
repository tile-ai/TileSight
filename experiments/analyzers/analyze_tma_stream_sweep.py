"""Fit workload-level TMA stream profiles from Nsight Systems CSV output."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from tilesight_for_tilelang.calibration import (  # noqa: E402
    CalibrationProvenance,
    TmaStreamCalibration,
    TmaStreamWorkloadKey,
)
from tilesight_for_tilelang.gemm_validation import (  # noqa: E402
    fit_cupti_k_sweep,
    read_nsys_kernel_summary,
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("input_dirs", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--architecture", default="h200")
    parser.add_argument("--sm-clock-mhz", type=int, default=1500)
    parser.add_argument("--statistic", choices=("average", "median"), default="average")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    grouped = {}
    for input_dir in args.input_dirs:
        for metadata_path in input_dir.glob("*.metadata.json"):
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            mode = str(metadata["stream_mode"])
            consumer_mode = str(metadata.get("consumer_mode", "minimal"))
            iterations = int(metadata["k_iterations_per_cta"])
            summary_path = metadata_path.with_name(
                metadata_path.name.replace(".metadata.json", ".kernel-summary.csv")
            )
            point = read_nsys_kernel_summary(
                summary_path,
                k=iterations * int(metadata["block_k"]),
                block_k=int(metadata["block_k"]),
            )
            grouped.setdefault((mode, consumer_mode), []).append(
                (iterations, metadata, point)
            )

    reports = {}
    for (mode, consumer_mode), records in sorted(grouped.items()):
        records.sort(key=lambda item: item[0])
        if len(records) < 2:
            raise ValueError(f"need at least two {mode} TMA sweep points")
        reference = records[0][1]
        invariant_fields = (
            "bytes_per_request",
            "requests_per_k_iteration",
            "private_requests_per_k_iteration",
            "grid_ctas",
            "num_stages",
            "captured_iterations",
            "gpu_name",
            "sm_count",
        )
        for _iterations, metadata, _point in records[1:]:
            for field in invariant_fields:
                if metadata[field] != reference[field]:
                    raise ValueError(f"{mode} sweep disagrees on {field}")
        points = tuple(item[2] for item in records)
        fit = fit_cupti_k_sweep(points, statistic=args.statistic)
        key = TmaStreamWorkloadKey(
            architecture=args.architecture,
            bytes_per_request=int(reference["bytes_per_request"]),
            requests_per_iteration=int(reference["requests_per_k_iteration"]),
            private_requests_per_iteration=int(
                reference["private_requests_per_k_iteration"]
            ),
            active_ctas=int(reference["grid_ctas"]),
            resident_ctas_per_sm=1,
            pipeline_stages=int(reference["num_stages"]),
            producer_threads=128,
            consumer_threads=128,
            consumer_mode={
                "minimal": "minimal_dependency",
                "full_smem": "full_tile_smem_read_proxy",
                "full_smem_minimal_boundary": "serial_dependency_diagnostic",
                "gemm_boundary_minimal": "minimal_dependency",
            }[consumer_mode],
            boundary_mode={
                "minimal": "minimal",
                "full_smem": "full_accumulator_and_epilogue_proxy",
                "full_smem_minimal_boundary": "minimal",
                "gemm_boundary_minimal": "gemm_clear_and_epilogue",
            }[consumer_mode],
            consumer_smem_bytes_per_iteration=int(
                reference.get(
                    "consumer_smem_bytes_per_k_iteration",
                    2 * 128 * 2 if consumer_mode == "minimal" else 2 * 8192,
                )
            ),
            consumer_flops_per_iteration=int(
                reference.get(
                    "consumer_flops_per_k_iteration",
                    2 * 128 if consumer_mode == "minimal" else 2 * 128 * 32,
                )
            ),
        )
        profile = TmaStreamCalibration(
            key=key,
            steady_service_s_per_iteration=fit.slope_s_per_iteration,
            fitted_intercept_s=fit.intercept_s,
            r_squared=fit.r_squared,
            fit_iteration_min=records[0][0],
            fit_iteration_max=records[-1][0],
            repetitions_per_point=int(reference["captured_iterations"]),
            statistic=args.statistic,
            provenance=CalibrationProvenance(
                kind="local_workload_microbenchmark",
                source="TileLang warp-specialized TMA stream K-sweep",
                timing_source="CUPTI activity",
                gpu_name=str(reference["gpu_name"]),
                sm_clock_mhz=args.sm_clock_mhz,
                tags={
                    "disjoint_slab_per_launch": True,
                    "consumer": key.consumer_mode,
                    "generated_cuda_audited": True,
                },
            ),
        )
        profile_name = mode if consumer_mode == "minimal" else f"{mode}_{consumer_mode}"
        reports[profile_name] = {
            "profile": asdict(profile),
            "effective_total_bandwidth_tb_per_s": (
                profile.effective_total_bandwidth_bytes_per_s / 1.0e12
            ),
            "points": [
                {
                    "k_iterations": iterations,
                    "average_us": point.average_s * 1.0e6,
                    "median_us": point.median_s * 1.0e6,
                    "stddev_us": point.standard_deviation_s * 1.0e6,
                }
                for iterations, _metadata, point in records
            ],
        }

    output = {
        "experiment": "h200_tilelang_tma_stream_workload_calibration",
        "profiles": reports,
        "modeling_note": (
            "The affine intercept includes benchmark boundary work and is not "
            "silently applied as a periodic phase cost."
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
