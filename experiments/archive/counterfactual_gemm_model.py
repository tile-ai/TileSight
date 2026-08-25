"""Historical test of physical-execution hypotheses against saved GEMM reports.

This is deliberately an experiment rather than a stable adapter API.  It lets
us separate occupancy information derivable from lowered code from an
efficiency factor that currently has no analytical model in TileSight.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("reports", nargs="+", type=Path)
    parser.add_argument("--tilesight-python-path", type=Path)
    parser.add_argument("--occupancy", type=int, default=1)
    parser.add_argument(
        "--efficiencies",
        type=float,
        nargs="+",
        default=(1.0, 0.5, 0.4912),
        help="Effective tensor-throughput multipliers to test",
    )
    return parser.parse_args()


def _predict(model_input: dict, occupancy: int, efficiency: float) -> dict:
    import tilesight.fused_op_pipeline_wave.matmul_pipeline_wave as matmul_model
    from tilesight.arch import H200_SXM

    original_occupancy = matmul_model.compute_occupancy
    matmul_model.compute_occupancy = lambda *args, **kwargs: occupancy
    try:
        arch = H200_SXM().set_to_microbench()
        arch.fp16_tensor_flops *= efficiency
        result = matmul_model.calculate_matmul_pipeline_wave(
            tuple(model_input["op_shape"]),
            tuple(model_input["tb_shape"]),
            tuple(model_input["wp_shape"]),
            model_input["stage_num"],
            arch,
            model_input["mem_levels"],
            row_panel=model_input["row_panel"],
            batch=model_input["batch"],
            mma_type=model_input["mma_type"],
            column_panel=model_input["column_panel"],
            raster_axis=model_input["raster_axis"],
        )
    finally:
        matmul_model.compute_occupancy = original_occupancy
    return {
        "latency_us": result.total_latency * 1e6,
        "tiles_per_sm": result.tiles_per_sm,
        "waves": result.waves,
        "compute_time_per_iter_ns": result.pipeline_detail.compute_time_per_iter * 1e9,
        "memory_time_per_iter_ns": result.pipeline_detail.mem_time_per_iter * 1e9,
    }


def main() -> None:
    args = _parse_args()
    if args.tilesight_python_path:
        sys.path.insert(0, str(args.tilesight_python_path.resolve()))

    rows = []
    for report_path in args.reports:
        report = json.loads(report_path.read_text(encoding="utf-8"))
        model_input = report["profile_outcome"]["model_input"]
        measured_us = report["benchmark"]["latency_ms"] * 1e3
        for efficiency in args.efficiencies:
            prediction = _predict(model_input, args.occupancy, efficiency)
            predicted_us = prediction["latency_us"]
            rows.append(
                {
                    "case": report_path.stem,
                    "occupancy": args.occupancy,
                    "tensor_efficiency": efficiency,
                    "measured_us": measured_us,
                    "predicted_us": predicted_us,
                    "relative_error": predicted_us / measured_us - 1,
                    **prediction,
                }
            )
    print(json.dumps(rows, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
