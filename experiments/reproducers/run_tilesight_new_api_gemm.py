"""Run TileSight's new GEMM API without using this project's KernelPlan.

The experiment deliberately constructs TileSight ``GemmOpSpec`` and
``KernelIR`` objects by hand.  Its purpose is to establish the downstream API
contract before redesigning the TileLang-facing intermediate representation.
No GPU is required; architecture microbenchmark profiles provide the costs.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any


def _mount_tilesight(source_root: Path) -> None:
    source_root = source_root.resolve()
    if not (source_root / "tilesight" / "tilesight_new_api").is_dir():
        raise ValueError(
            f"{source_root} does not contain tilesight/tilesight_new_api"
        )
    sys.path.insert(0, str(source_root))


def _make_arch(name: str) -> Any:
    if name == "h100_pcie":
        from tilesight.arch.h100_pcie import H100_PCIE

        arch = H100_PCIE()
    elif name == "h100_sxm":
        from tilesight.arch.h100_sxm import H100_SXM

        arch = H100_SXM()
    elif name == "h200_sxm":
        from tilesight.arch.h200_sxm import H200_SXM

        arch = H200_SXM()
    else:  # pragma: no cover - argparse constrains this value
        raise ValueError(f"unsupported architecture {name!r}")
    calibrated = arch.set_to_microbench()
    return arch if calibrated is None else calibrated


def _build_gemm_ir(
    *,
    m: int,
    n: int,
    k: int,
    tile: tuple[int, int, int],
    warp_tile: tuple[int, int, int],
    stages: int,
    row_panel: int,
) -> Any:
    from tilesight.tilesight_new_api import Kernel

    tm, tn, tk = tile
    wm, wn, _wk = warp_tile
    grid = ((m + tm - 1) // tm, (n + tn - 1) // tn, 1)
    logical_threads = (tm // wm) * (tn // wn) * 32
    dtype_bytes = 2

    kernel = Kernel(
        "manual_tilelang_shape_gemm",
        params={
            "shape": (m, n, k),
            "tile": tile,
            "warp_tile": warp_tile,
            "mma_type": "wgmma",
            "dtype": "fp16",
            "accumulator_dtype": "fp32",
            "mem_levels": {
                "in1": (1, 1, 1, dtype_bytes),
                "in2": (1, 1, 1, dtype_bytes),
                "out1": (1, 1, 1, dtype_bytes),
            },
            "row_panel": row_panel,
            "column_panel": None,
            "raster_axis": "legacy",
            "batch": 1,
            "launch": "main",
            "mainloop": "ko",
        },
    )

    with kernel.launch(
        work_grid=grid,
        physical_grid=grid,
        threads=logical_threads,
        cluster=(1, 1, 1),
        residency="auto",
        scheduler="static",
        name="main",
    ) as launch:
        with launch.periodic(
            "ko",
            iterations=(k + tk - 1) // tk,
            stages=stages,
        ) as ko:
            a_shared = ko.buffer(
                "A_shared",
                scope="smem",
                shape=(tm, tk),
                dtype="fp16",
                slots=stages,
                execution_scope="cta",
            )
            b_shared = ko.buffer(
                "B_shared",
                scope="smem",
                shape=(tk, tn),
                dtype="fp16",
                slots=stages,
                execution_scope="cta",
            )
            accumulator_buffer = ko.buffer(
                "C_accumulator",
                scope="fragment",
                shape=(tm, tn),
                dtype="fp32",
                slots=1,
                execution_scope="warpgroup",
            )

            with ko.actor("producer") as producer:
                load_a = producer.load(
                    "load_A",
                    bytes=tm * tk * dtype_bytes,
                    source="ddr",
                    destination="smem",
                    engine="tma",
                    writes=(a_shared,),
                    attrs={"dtype": "fp16"},
                )
                load_b = producer.load(
                    "load_B",
                    bytes=tk * tn * dtype_bytes,
                    source="ddr",
                    destination="smem",
                    engine="tma",
                    writes=(b_shared,),
                    attrs={"dtype": "fp16"},
                )
                producer.sequence(load_a.at(0), load_b.at(0), resource="tma")

            with ko.actor("consumer") as consumer:
                mma = consumer.compute(
                    "mma",
                    flops=2 * tm * tn * tk,
                    engine="tensor",
                    op="gemm",
                    reads=(a_shared, b_shared, accumulator_buffer),
                    writes=(accumulator_buffer,),
                    attrs={
                        "shape": tile,
                        "input_dtype": "fp16",
                        "accumulator_dtype": "fp32",
                    },
                )

            ko.pipeline_buffer(
                a_shared,
                acquire=load_a.start,
                release=mma.done,
                capacity=stages,
            )
            ko.pipeline_buffer(
                b_shared,
                acquire=load_b.start,
                release=mma.done,
                capacity=stages,
            )
            accumulator = ko.state("accumulator", storage=accumulator_buffer)
            ko.carry(
                accumulator,
                source=mma.done,
                target=mma.start,
                distance=1,
            )

    return kernel.build()


def _witness_dict(witness: Any) -> dict[str, Any]:
    return {
        "ii_s": witness.ii,
        "ii_ns": witness.ii * 1e9,
        "phase_starts_s": dict(witness.phase_starts),
        "phase_starts_ns": {
            key: value * 1e9 for key, value in witness.phase_starts.items()
        },
        "resource_orders": {
            key: list(value) for key, value in witness.resource_orders.items()
        },
    }


def _run_case(
    *,
    size: int,
    arch: Any,
    tile: tuple[int, int, int],
    warp_tile: tuple[int, int, int],
    stages: int,
    row_panel: int,
    cache_sample_budget: int,
) -> dict[str, Any]:
    from tilesight.tilesight_new_api import (
        GeneralGemmOptions,
        make_gemm,
        model_general_gemm,
    )

    op = make_gemm(
        m=size,
        n=size,
        k=size,
        a_storage_dtype="fp16",
        b_storage_dtype="fp16",
        result_storage_dtype="fp16",
        compute_dtype="fp16",
        accumulation_dtype="fp32",
    )
    ir = _build_gemm_ir(
        m=size,
        n=size,
        k=size,
        tile=tile,
        warp_tile=warp_tile,
        stages=stages,
        row_panel=row_panel,
    )
    common = {
        "cache_policy": "stable_shadow",
        "cache_sample_budget": cache_sample_budget,
    }
    periodic_best = model_general_gemm(
        op,
        ir,
        arch,
        GeneralGemmOptions(
            profile="native_periodic",
            ii_mode="periodic_best",
            **common,
        ),
    )
    periodic_worst = model_general_gemm(
        op,
        ir,
        arch,
        GeneralGemmOptions(
            profile="native_periodic",
            ii_mode="periodic_worst",
            **common,
        ),
    )
    legacy = model_general_gemm(
        op,
        ir,
        arch,
        GeneralGemmOptions(profile="legacy_calibrated", **common),
    )

    envelope = periodic_best.envelope
    bounds = envelope.lower_bounds
    service = periodic_best.breakdown.service
    footprint = periodic_best.breakdown.footprint
    cache = periodic_best.breakdown.cache
    return {
        "input": {
            "shape": [size, size, size],
            "tile": list(tile),
            "warp_tile": list(warp_tile),
            "stages": stages,
            "logical_threads": (tile[0] // warp_tile[0])
            * (tile[1] // warp_tile[1])
            * 32,
            "work_grid": [
                (size + tile[0] - 1) // tile[0],
                (size + tile[1] - 1) // tile[1],
                1,
            ],
            "row_panel": row_panel,
            "raster_axis": "legacy",
            "dtype": "fp16",
            "accumulator_dtype": "fp32",
        },
        "cost_binding": {
            "cache_backend": cache.backend,
            "l2_hit_rate": cache.l2_hit_rate,
            "memory_service_ns": service.memory_s * 1e9,
            "tensor_service_ns": service.tensor_s * 1e9,
            "resource_ii_ns": service.resource_ii_s * 1e9,
            "smem_bytes_per_cta": footprint.smem_bytes_per_cta,
            "legacy_registers_per_thread": footprint.legacy_registers_per_thread,
            "warps_per_cta": footprint.warps_per_cta,
            "resident_ctas_per_sm": footprint.resident_ctas_per_sm,
        },
        "periodic": {
            "lower_bounds_ns": {
                "resource": bounds.resource_ii * 1e9,
                "recurrence": bounds.recurrence_ii * 1e9,
                "credit": bounds.credit_ii * 1e9,
                "overall": bounds.overall * 1e9,
            },
            "best": _witness_dict(periodic_best.ii.witness),
            "worst": _witness_dict(periodic_worst.ii.witness),
            "search_complete": envelope.search_complete,
            "orderings_explored": envelope.orderings_explored,
            "infeasible_orderings": envelope.infeasible_orderings,
            "unsupported_orderings": envelope.unsupported_orderings,
            "overlap_sensitivity_ns": envelope.overlap_sensitivity * 1e9,
            "best_natural_boundary_us": (
                periodic_best.natural_boundary.latency_s * 1e6
            ),
            "worst_natural_boundary_us": (
                periodic_worst.natural_boundary.latency_s * 1e6
            ),
            "full_grid_body_s": periodic_best.kernel_body_s,
        },
        "legacy_calibrated": {
            "per_tile_us": legacy.legacy_calibrated.per_tile_latency_s * 1e6,
            "kernel_body_us": legacy.kernel_body_s * 1e6,
            "waves": legacy.legacy_calibrated.waves,
            "resident_ctas_per_sm": (
                legacy.legacy_calibrated.resident_ctas_per_sm
            ),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--tilesight-python-path",
        type=Path,
        default=os.getenv("TILESIGHT_NEW_API_PYTHON_PATH"),
        required=os.getenv("TILESIGHT_NEW_API_PYTHON_PATH") is None,
        help="TileSight repository root containing tilesight/tilesight_new_api",
    )
    parser.add_argument(
        "--arch",
        choices=("h100_pcie", "h100_sxm", "h200_sxm"),
        default="h100_sxm",
    )
    parser.add_argument("--sizes", type=int, nargs="+", default=(4096, 8192))
    parser.add_argument("--tile", type=int, nargs=3, default=(128, 128, 32))
    parser.add_argument("--warp-tile", type=int, nargs=3, default=(64, 64, 32))
    parser.add_argument("--stages", type=int, default=3)
    parser.add_argument("--row-panel", type=int, default=10)
    parser.add_argument("--cache-sample-budget", type=int, default=256)
    parser.add_argument("--json-output", type=Path)
    args = parser.parse_args()

    _mount_tilesight(args.tilesight_python_path)
    arch = _make_arch(args.arch)
    tile = tuple(args.tile)
    warp_tile = tuple(args.warp_tile)
    report = {
        "experiment": "standalone_tilesight_new_api_gemm",
        "kernel_plan_used": False,
        "arch": args.arch,
        "arch_core": arch.core,
        "arch_sm_count": arch.sm_count,
        "cases": [
            _run_case(
                size=size,
                arch=arch,
                tile=tile,
                warp_tile=warp_tile,
                stages=args.stages,
                row_panel=args.row_panel,
                cache_sample_budget=args.cache_sample_budget,
            )
            for size in args.sizes
        ],
    }
    rendered = json.dumps(report, indent=2, sort_keys=True)
    if args.json_output is not None:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
