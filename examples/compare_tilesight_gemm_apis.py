"""Compare supported TileSight GEMM APIs without monkey-patching the model.

The saved measurements are deliberately embedded as a small validation corpus:
they were collected from the same TileLang GEMM schedule on an H200 NVL.  Every
prediction below is produced only through public function arguments and an
unmodified TileSight architecture object.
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

TB_SHAPE = (128, 128, 32)
STAGES = 3
MEM_LEVELS = {
    "in1": [1, 1, 1, 2],
    "in2": [1, 1, 1, 2],
    "out1": [1, 1, 1, 2],
}

# These are semantic interpretations of information visible in lowered code,
# not fitted efficiency constants.
WP_CANDIDATES = {
    "tilelang_logical_warp": (32, 128, 32),
    "wgmma_instruction_atom": (64, 128, 16),
    "consumer_warpgroup_macro": (128, 128, 32),
}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tilesight-python-path", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def _mount_source_package(source_root: Path) -> None:
    """Load the source tree without TileSight's unrelated eager imports.

    TileSight's top-level ``__init__`` eagerly imports plotting/NCU helpers.
    The checkout has no package metadata declaring those optional dependencies,
    so this audit mounts the package namespace and then imports the exact model
    modules used by DeepStack.  No model source or model state is changed.
    """
    package = ModuleType("tilesight")
    package.__path__ = [str((source_root / "tilesight").resolve())]
    package.__package__ = "tilesight"
    sys.modules["tilesight"] = package


def _pipeline_prediction(
    op_shape: tuple[int, int, int],
    wp_shape: tuple[int, int, int],
    raster_name: str,
) -> dict:
    from tilesight.arch import H200_SXM
    from tilesight.fused_op_pipeline_wave.matmul_pipeline_wave import (
        calculate_matmul_pipeline_wave,
    )

    m, n, _ = op_shape
    grid_m = math.ceil(m / TB_SHAPE[0])
    grid_n = math.ceil(n / TB_SHAPE[1])
    rasters = {
        # What the adapter currently emits.
        "adapter_current": dict(
            row_panel=10, column_panel=None, raster_axis="legacy"
        ),
        # The nearest representation available in TileSight: M-fast traversal
        # over an M-height panel. It omits TileLang's odd-panel N reversal.
        "tilelang_row_nearest": dict(
            row_panel=grid_n, column_panel=10, raster_axis="along_m"
        ),
        # Native CUDA block order (N/x changes fastest), used as a baseline.
        "native_n_fast": dict(
            row_panel=grid_n, column_panel=grid_m, raster_axis="along_n"
        ),
    }
    raster = rasters[raster_name]
    arch = H200_SXM().set_to_microbench()
    result = calculate_matmul_pipeline_wave(
        op_shape,
        TB_SHAPE,
        wp_shape,
        STAGES,
        arch,
        MEM_LEVELS,
        batch=1,
        mma_type="wgmma",
        **raster,
    )
    return {
        "latency_us": float(result.total_latency * 1e6),
        "l2_hit_rate": float(result.l2_hit_rate),
        "tiles_per_sm": int(result.tiles_per_sm),
        "waves": float(result.waves),
        **raster,
    }


def _artifact_prediction(
    op_shape: tuple[int, int, int], wp_shape: tuple[int, int, int]
) -> dict:
    """Reproduce DeepStack ae/fig08.py's TileSight call chain."""
    from tilesight.arch import H200_SXM
    from tilesight.fused_op_dtype_wave.matmul_fused_op_new_api_wave import (
        calculate_matmul_resource_utilization_new,
    )
    from tilesight.fusion_support.hete_post_process_single_op import (
        hete_post_process_tensor_core_op,
    )
    from tilesight.fusion_support.hete_reg_fusion import hete_reg_fusion
    from tilesight.fusion_support.hete_smem_fusion import hete_smem_fusion

    m, n, _ = op_shape
    arch = H200_SXM().set_to_microbench()
    raw = calculate_matmul_resource_utilization_new(
        op_shape,
        TB_SHAPE,
        wp_shape,
        STAGES,
        arch,
        MEM_LEVELS,
        row_panel=10,
        batch=1,
        mma_type="wgmma",
    )
    post = hete_post_process_tensor_core_op(raw, arch, 2)
    fused_register = hete_reg_fusion([post], arch)
    fused_smem = hete_smem_fusion(
        [fused_register], [m / TB_SHAPE[0], n / TB_SHAPE[1], 1], arch
    )
    return {"latency_us": float(fused_smem[0] * 1e6), "row_panel": 10}


def main() -> None:
    args = _parse_args()
    _mount_source_package(args.tilesight_python_path)
    rows = []
    for m, n, k, measured_us in CASES:
        op_shape = (m, n, k)
        for wp_name, wp_shape in WP_CANDIDATES.items():
            for raster_name in (
                "adapter_current",
                "tilelang_row_nearest",
                "native_n_fast",
            ):
                try:
                    prediction = _pipeline_prediction(
                        op_shape, wp_shape, raster_name
                    )
                    predicted_us = prediction["latency_us"]
                    rows.append(
                        {
                            "case": f"m{m}_n{n}_k{k}",
                            "api": "pipeline_wave",
                            "wp_semantics": wp_name,
                            "wp_shape": wp_shape,
                            "raster": raster_name,
                            "measured_us": measured_us,
                            "relative_error": predicted_us / measured_us - 1,
                            **prediction,
                        }
                    )
                except Exception as error:  # comparison should retain failures
                    rows.append(
                        {
                            "case": f"m{m}_n{n}_k{k}",
                            "api": "pipeline_wave",
                            "wp_semantics": wp_name,
                            "wp_shape": wp_shape,
                            "raster": raster_name,
                            "error": f"{type(error).__name__}: {error}",
                        }
                    )
            try:
                prediction = _artifact_prediction(op_shape, wp_shape)
                predicted_us = prediction["latency_us"]
                rows.append(
                    {
                        "case": f"m{m}_n{n}_k{k}",
                        "api": "fig08_artifact_chain",
                        "wp_semantics": wp_name,
                        "wp_shape": wp_shape,
                        "raster": "row_panel_10",
                        "measured_us": measured_us,
                        "relative_error": predicted_us / measured_us - 1,
                        **prediction,
                    }
                )
            except Exception as error:
                rows.append(
                    {
                        "case": f"m{m}_n{n}_k{k}",
                        "api": "fig08_artifact_chain",
                        "wp_semantics": wp_name,
                        "wp_shape": wp_shape,
                        "raster": "row_panel_10",
                        "error": f"{type(error).__name__}: {error}",
                    }
                )

    output = json.dumps(rows, indent=2, sort_keys=True)
    if args.output:
        args.output.write_text(output + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
