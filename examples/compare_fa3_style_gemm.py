"""Model the validation GEMMs through TileSight's generic action-DAG API.

This intentionally does not call the GEMM convenience model.  It represents
one CTA tile as load -> WGMMA inside a three-stage K loop, followed by store,
which is the same HardwareUsage/OpGroup/LoopNode abstraction used for fused
programs such as the paper's FA-3 description.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from types import ModuleType


CASES = (
    (1024, 1024, 1024, 14.127069999999968),
    (1024, 1024, 4096, 47.539635416666584),
    (2048, 2048, 1024, 27.540051020408175),
    (2048, 2048, 2048, 49.46815053763437),
    (4096, 4096, 1024, 97.82493478260878),
)

TB_M, TB_N, TB_K = 128, 128, 32
MEM_LEVELS = {
    "in1": [1, 1, 1, 2],
    "in2": [1, 1, 1, 2],
    "out1": [1, 1, 1, 2],
}


def _mount_source_package(source_root: Path) -> None:
    package = ModuleType("tilesight")
    package.__path__ = [str((source_root / "tilesight").resolve())]
    package.__package__ = "tilesight"
    sys.modules["tilesight"] = package


def _predict(m: int, n: int, k: int, max_util: float) -> dict:
    from tilesight.arch import H200_SXM
    from tilesight.fused_op_pipeline_wave.overlap_analysis import (
        make_loop,
        make_loop_group,
        make_op_group,
        overlap_analysis,
    )
    from tilesight.tile_cache.cache_model import multi_level_hit_rate

    arch = H200_SXM().set_to_microbench()
    cache = multi_level_hit_rate(
        m,
        n,
        k,
        TB_M,
        TB_N,
        TB_K,
        arch,
        MEM_LEVELS,
        row_panel=10,
        raster_axis="legacy",
    )

    load_bytes = TB_K * (TB_M * 2 + TB_N * 2)
    l2_bytes = load_bytes * (1 - cache["l1_5_hit_rate"])
    ddr_bytes = l2_bytes * (1 - cache["l2_hit_rate"])
    load = make_op_group(
        "tma_load_a_b",
        arch,
        ddr_io=ddr_bytes,
        l2_io=l2_bytes,
        l1_5_io=load_bytes,
        smem_io=2 * load_bytes,
        max_util=max_util,
    )
    wgmma = make_op_group(
        "wgmma",
        arch,
        tensor_flops=TB_M * TB_N * TB_K * 2,
        max_util=max_util,
        depends_on=[load],
    )
    k_loop = make_loop(
        "k_loop",
        [load, wgmma],
        num_iters=math.ceil(k / TB_K),
        sw_pipeline_stage=3,
        is_inner=True,
    )
    k_loop_group = make_loop_group("k_loop_group", k_loop)

    output_bytes = TB_M * TB_N * 2
    store = make_op_group(
        "tma_store_c",
        arch,
        ddr_io=output_bytes,
        l2_io=output_bytes,
        smem_io=output_bytes,
        max_util=max_util,
    )
    root = make_loop(
        "cta_tile",
        [k_loop_group, store],
        num_iters=1,
        sw_pipeline_stage=1,
        is_inner=False,
    )

    per_tile_s, utilization = overlap_analysis(root, tiles_per_sm=1)
    total_tiles = math.ceil(m / TB_M) * math.ceil(n / TB_N)
    integer_waves = math.ceil(total_tiles / arch.sm_count)
    total_s = per_tile_s * integer_waves
    return {
        "latency_us": total_s * 1e6,
        "per_tile_us": per_tile_s * 1e6,
        "integer_waves": integer_waves,
        "l1_5_hit_rate": cache["l1_5_hit_rate"],
        "l2_hit_rate": cache["l2_hit_rate"],
        "action_resource_times_us": {
            key: value * 1e6 for key, value in utilization.items()
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tilesight-python-path", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    _mount_source_package(args.tilesight_python_path)

    rows = []
    for max_util in (1.0, 0.9):
        for m, n, k, measured_us in CASES:
            prediction = _predict(m, n, k, max_util)
            rows.append(
                {
                    "case": f"m{m}_n{n}_k{k}",
                    "max_util": max_util,
                    "measured_us": measured_us,
                    "relative_error": prediction["latency_us"] / measured_us - 1,
                    **prediction,
                }
            )

    output = json.dumps(rows, indent=2, sort_keys=True)
    if args.output:
        args.output.write_text(output + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
