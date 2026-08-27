"""Run a synthetic TileLang-shaped semantic plan through the new-API bridge."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tilesight-python-path", type=Path, required=True)
    parser.add_argument("--grid-ctas", type=int, default=114)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def _mount_tilesight(path: Path) -> None:
    root = path.resolve()
    if not (root / "tilesight" / "tilesight_new_api").is_dir():
        raise ValueError(f"invalid TileSight source root: {root}")
    sys.path.insert(0, str(root))


def build_semantic_gemm_plan(grid_ctas: int):
    from tilesight_for_tilelang.models import (
        BufferPlan,
        CopyOp,
        CoverageReport,
        DependencyEdge,
        KernelPlan,
        LaunchPlan,
        LoopPlan,
        MatmulOp,
        Provenance,
        RegionPlan,
    )

    m, n, k = 128, grid_ctas * 128, 8192
    buffers = (
        BufferPlan("A", "A", (m, k), "float16", "global", "input"),
        BufferPlan("B", "B", (n, k), "float16", "global", "input"),
        BufferPlan("C", "C", (m, n), "float16", "global", "output"),
        BufferPlan("A_shared", "A_shared", (128, 32), "float16", "shared.dyn", "workspace"),
        BufferPlan("B_shared", "B_shared", (128, 32), "float16", "shared.dyn", "workspace"),
        BufferPlan("C_local", "C_local", (128, 128), "float32", "local.fragment", "workspace"),
    )
    load_a = CopyOp(
        "op_000",
        "body.tileop[000]",
        ("ko_semantic",),
        RegionPlan("A", ((0, 128), (0, 32))),
        RegionPlan("A_shared", ((0, 128), (0, 32))),
        {},
    )
    load_b = CopyOp(
        "op_001",
        "body.tileop[001]",
        ("ko_semantic",),
        RegionPlan("B", ((0, 128), (0, 32))),
        RegionPlan("B_shared", ((0, 128), (0, 32))),
        {},
    )
    mma = MatmulOp(
        "op_002",
        "body.tileop[002]",
        ("ko_semantic",),
        RegionPlan("A_shared", ((0, 128), (0, 32))),
        RegionPlan("B_shared", ((0, 128), (0, 32))),
        RegionPlan("C_local", ((0, 128), (0, 128))),
        m,
        n,
        k,
        128,
        128,
        32,
        32,
        128,
        32,
        False,
        True,
        3,
        "wgmma",
    )
    store = CopyOp(
        "op_003",
        "body.tileop[003]",
        (),
        RegionPlan("C_local", ((0, 128), (0, 128))),
        RegionPlan("C", ((0, 128), (0, 128))),
        {},
    )
    return KernelPlan(
        schema_version="0.1",
        kernel_id="synthetic_tilelang_gemm",
        provenance=Provenance(
            tilelang_version="synthetic-contract",
            tilelang_commit=None,
            target_arch="sm_90a",
            checkpoint="semantic_tir",
            specialization={
                "block_M": 128,
                "block_N": 128,
                "block_K": 32,
                "num_stages": 3,
                "thread_num": 128,
            },
            structural_hash="contract:synthetic_tilelang_gemm",
        ),
        # Raw TileLang/CUDA axis order is N, M, batch.
        launch=LaunchPlan((grid_ctas, 1, 1), (128, 1, 1)),
        buffers=buffers,
        loops=(
            LoopPlan(
                "ko_semantic",
                None,
                "serial",
                256,
                None,
                {"num_stages": 3},
            ),
        ),
        operations=(load_a, load_b, mma, store),
        dependencies=(
            DependencyEdge("op_000", "op_002", "raw", "A_shared"),
            DependencyEdge("op_001", "op_002", "raw", "B_shared"),
            DependencyEdge("op_002", "op_003", "raw", "C_local"),
        ),
        schedule_attributes={"threadblock_swizzle": {"pattern": "rasterization2DRow", "panel_size": 10}},
        coverage=CoverageReport(
            total_components=4,
            decoded_components=4,
            opaque_components=0,
            unsupported_components=0,
            unknown_op_names=(),
            unconsumed_annotations=(),
            semantic_complete=True,
            dependency_complete=True,
        ),
        diagnostics=(),
    )


def main() -> None:
    args = _parse_args()
    _mount_tilesight(args.tilesight_python_path)

    from tilesight.fused_op_pipeline_wave.periodic_schedule import (
        schedule_periodic_dag,
    )
    from tilesight.tilesight_new_api import GeneralGemmOptions
    from tilesight_for_tilelang.api import model_gemm_analysis_bundle
    from tilesight_for_tilelang.gemm_schedule import build_gemm_analysis_bundle
    from tilesight_for_tilelang.models import (
        FactSource,
        OccupancyEstimate,
        PhysicalLaunchFacts,
        PhysicalThreadGroupPlan,
    )
    from tilesight_for_tilelang.plan_validation import validate_analysis_plan
    from tilesight_for_tilelang.architecture import make_tilesight_arch
    from tilesight_for_tilelang.tilesight_new_api_bridge import lower_periodic_dags

    semantic = build_semantic_gemm_plan(args.grid_ctas)
    source = FactSource(
        "enriched_fact",
        "synthetic_hopper_lowering_contract",
        "generated_device_source",
        "exact",
    )
    physical = PhysicalLaunchFacts(
        # Canonical model axes; raw CUDA grid is retained in semantic.launch.
        physical_grid=(1, args.grid_ctas, 1),
        physical_block=(256, 1, 1),
        thread_groups=(
            PhysicalThreadGroupPlan("producer", 128, 4, 24, "setmaxnreg", source),
            PhysicalThreadGroupPlan("consumer", 128, 4, 240, "setmaxnreg", source),
        ),
        dynamic_smem_bytes=49152,
        cluster=(1, 1, 1),
        sources=(source,),
    )
    occupancy = OccupancyEstimate(1, ("registers",), {"register_limit": 1}, source)
    bundle = build_gemm_analysis_bundle(
        semantic,
        physical=physical,
        occupancy=occupancy,
    )
    validation = validate_analysis_plan(bundle)
    if not validation.valid:
        raise AssertionError(validation.diagnostics)
    arch = make_tilesight_arch("h100_pcie", "microbench")
    program, result = model_gemm_analysis_bundle(
        bundle,
        arch=arch,
        general_gemm_options=GeneralGemmOptions(
            cache_policy="stable_shadow",
            cache_sample_budget=64,
        ),
    )
    dag = lower_periodic_dags(program)["ko"]
    envelope = schedule_periodic_dag(dag)
    provenance = dict(result.provenance)
    report = {
        "experiment": "synthetic_tilelang_semantic_plan_to_new_api",
        "analysis_plan_valid": validation.valid,
        "semantic_threads": 128,
        "physical_threads": program.input_summary["threads"],
        "resident_ctas_per_sm": result.resident_ctas_per_sm,
        "residency_source": provenance["residency_source"],
        "resource_ii_ns": envelope.lower_bounds.resource_ii * 1e9,
        "best_ii_ns": envelope.best.ii * 1e9,
        "worst_ii_ns": envelope.worst.ii * 1e9,
        "resource_orders": {
            key: list(value) for key, value in envelope.best.resource_orders.items()
        },
        "waves": result.grid.waves,
        "tail_work_units": result.grid.tail_work_units,
        "kernel_body_us": result.kernel_body_s * 1e6,
        "total_us": result.total_s * 1e6,
        "tail_context_binding": provenance["tail_context_binding"],
    }
    rendered = json.dumps(report, indent=2, sort_keys=True)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + os.linesep, encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
