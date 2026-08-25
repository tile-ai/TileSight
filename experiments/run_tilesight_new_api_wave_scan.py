"""Run the generic TileSight new-API native executor on a GEMM grid scan.

This is intentionally independent of KernelPlan.  It builds TileSight
``KernelIR`` directly, binds the general-GEMM cost oracle, then calls the
generic ``model_native`` grid executor.  Both automatic residency and an
explicit residency override can be exercised.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from run_tilesight_new_api_gemm import _build_gemm_ir


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tilesight-python-path", type=Path, required=True)
    parser.add_argument("--arch", default="h100_pcie")
    parser.add_argument("--grid-ctas", type=int, nargs="+", required=True)
    parser.add_argument("--k", type=int, default=8192)
    parser.add_argument("--tile", type=int, nargs=3, default=(128, 128, 32))
    parser.add_argument("--warp-tile", type=int, nargs=3, default=(32, 128, 32))
    parser.add_argument("--stages", type=int, default=3)
    parser.add_argument("--row-panel", type=int, default=10)
    parser.add_argument(
        "--resident-ctas-per-sm",
        type=int,
        help="Leave unset to exercise the native executor's auto policy",
    )
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def _provenance(result) -> dict[str, object]:
    return dict(result.provenance)


def main() -> None:
    args = _parse_args()
    sys.path.insert(0, str(args.tilesight_python_path.resolve()))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

    from tilesight.tilesight_new_api import (
        GeneralGemmOptions,
        LoopRegion,
        NativeModelOptions,
        PeriodicAxisIR,
        PhaseRegion,
        SequenceRegion,
        bind_general_gemm,
        make_gemm,
        model_native,
    )
    from tilesight_for_tilelang.architecture import make_tilesight_arch

    arch = make_tilesight_arch(args.arch, "microbench")
    tm, tn, _tk = args.tile
    cases = []
    for grid_ctas in args.grid_ctas:
        if grid_ctas <= 0:
            raise ValueError("all --grid-ctas values must be positive")
        m = tm
        n = grid_ctas * tn
        ir = _build_gemm_ir(
            m=m,
            n=n,
            k=args.k,
            tile=tuple(args.tile),
            warp_tile=tuple(args.warp_tile),
            stages=args.stages,
            row_panel=args.row_panel,
        )
        op = make_gemm(
            m=m,
            n=n,
            k=args.k,
            a_storage_dtype="fp16",
            b_storage_dtype="fp16",
            result_storage_dtype="fp16",
            compute_dtype="fp16",
            accumulation_dtype="fp32",
        )
        oracle = bind_general_gemm(
            op,
            ir,
            arch,
            GeneralGemmOptions(
                cache_policy="stable_shadow",
                cache_sample_budget=256,
            ),
        )
        loop = ir.periodic_loop("ko")
        region = LoopRegion(
            "gemm_tile",
            trip_count=loop.iterations,
            body=SequenceRegion(
                "k_body",
                tuple(PhaseRegion(phase) for phase in loop.phases),
            ),
            periodic_axis=PeriodicAxisIR(
                loop_name="ko",
                ii_mode="periodic_best",
                summary_policy="macro",
            ),
        )
        result = model_native(
            ir,
            region,
            arch,
            NativeModelOptions(
                ii_mode="periodic_best",
                resident_ctas_per_sm=args.resident_ctas_per_sm,
            ),
            oracle=oracle,
        )
        provenance = _provenance(result)
        cases.append(
            {
                "grid_ctas": grid_ctas,
                "shape": [m, n, args.k],
                "resident_ctas_per_sm": result.resident_ctas_per_sm,
                "residency_source": provenance["residency_source"],
                "wave_capacity": provenance["wave_capacity_work_units"],
                "waves": result.grid.waves,
                "full_waves": result.grid.full_waves,
                "tail_work_units": result.grid.tail_work_units,
                "per_work_unit_us": result.per_work_unit_s * 1e6,
                "tail_wave_us": result.tail_wave_s * 1e6,
                "kernel_body_us": result.kernel_body_s * 1e6,
                "total_us": result.total_s * 1e6,
                "primary_context_binding": provenance["primary_context_binding"],
                "tail_context_binding": provenance.get("tail_context_binding"),
                "underfilled_adjustment": provenance["underfilled_adjustment"],
            }
        )

    report = {
        "experiment": "standalone_tilesight_new_api_native_gemm_wave_scan",
        "kernel_plan_used": False,
        "arch": args.arch,
        "sm_count": arch.sm_count,
        "arch_compatibility_shims": list(
            getattr(arch, "tilesight_compat_shims", ())
        ),
        "requested_resident_ctas_per_sm": args.resident_ctas_per_sm,
        "tile": list(args.tile),
        "warp_tile": list(args.warp_tile),
        "stages": args.stages,
        "cases": cases,
    }
    rendered = json.dumps(report, indent=2, sort_keys=True)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + os.linesep, encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
