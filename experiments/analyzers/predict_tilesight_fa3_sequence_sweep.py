"""Run TileSight's audited FA3 whole-kernel composer over sequence lengths."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sequences", type=int, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    from case_study.flash_atten.fa3_model import model_fa3_us
    from tilesight.arch.h200_sxm import H200_SXM

    arch = H200_SXM().set_to_microbench()
    points = []
    for sequence in args.sequences:
        total_us, breakdown = model_fa3_us(
            1,
            32,
            sequence,
            128,
            arch=arch,
            kv_h=32,
            causal=True,
            dtype_bytes=2,
            accum_bytes=4,
            max_util=0.85,
            host_dispatch_overhead_us=0.0,
            scheduler_model="source",
            inner_schedule_model="periodic_best",
        )
        points.append(
            {
                "sequence": sequence,
                "kernel_body_us": float(breakdown["gpu_body_us"]),
                "total_including_fixed_launch_us": float(total_us),
                "fixed_launch_us": float(breakdown["kernel_launch_us"]),
                "selected_inner_ii_ns": float(breakdown["ii_selected_ns"]),
                "resource_ii_lower_bound_ns": float(
                    breakdown["resource_ii_lb_ns"]
                ),
                "serial_iteration_body_ns": float(breakdown["serial_body_ns"]),
                "kv_l2_hit_fraction": float(breakdown["kv_l2_hit_fraction"]),
                "mma_pv_is_rs": bool(breakdown["mma_pv_is_rs"]),
                "intra_wg_overlap": bool(breakdown["intra_wg_overlap"]),
                "ii_metadata": breakdown["ii_metadata"],
                "prologue_us": float(breakdown["t_prologue_us"]),
                "steady_us": float(breakdown["t_steady_us"]),
                "epilogue_us": float(breakdown["t_epilogue_us"]),
                "work_tiles": int(breakdown["grid_work_tiles"]),
                "physical_ctas": int(breakdown["launched_persistent_ctas"]),
                "critical_tiles": int(breakdown["critical_tiles"]),
                "critical_kv_iterations": int(breakdown["critical_kv_iters"]),
                "scheduler": str(breakdown["scheduler"]),
            }
        )
    payload = {
        "case_family": {
            "batch": 1,
            "heads": 32,
            "heads_kv": 32,
            "head_dim": 128,
            "causal": True,
            "dtype_bytes": 2,
            "max_util": 0.85,
            "architecture": "H200_SXM.microbench",
        },
        "points": points,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
