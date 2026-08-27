"""Compile a real TileLang GEMM and run the adapter-owned new-API path.

This script performs no timing.  Use ``tilelang_gemm_wave_cupti.py`` under
Nsight Systems for the matching CUPTI activity measurement.
"""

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
    parser.add_argument("--k", type=int, default=8192)
    parser.add_argument("--block-m", type=int, default=128)
    parser.add_argument("--block-n", type=int, default=128)
    parser.add_argument("--block-k", type=int, default=32)
    parser.add_argument("--num-stages", type=int, default=3)
    parser.add_argument("--threads", type=int, default=128)
    parser.add_argument("--target-arch", default="sm_90a")
    parser.add_argument("--tilesight-arch", default="h100_pcie")
    parser.add_argument("--tensor-throughput-tflops", type=float)
    parser.add_argument(
        "--tensor-calibration-source",
        default="external GEMM workload calibration",
    )
    parser.add_argument("--sm-clock-mhz", type=int)
    parser.add_argument("--tma-stream-profile", type=Path)
    parser.add_argument("--wgmma-workload-profile", type=Path)
    parser.add_argument(
        "--tma-profile-mode",
        choices=("mixed", "private", "mixed_full_smem"),
        default="mixed",
    )
    parser.add_argument("--dynamic-smem-bytes", type=int, default=49152)
    parser.add_argument("--kernel-source-output", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    sys.path.insert(0, str(args.tilesight_python_path.resolve()))
    if args.grid_ctas <= 0 or args.k <= 0:
        raise ValueError("grid and K must be positive")
    if args.k % args.block_k:
        raise ValueError("K must be divisible by block K")

    import tilelang
    from tilesight.fused_op_pipeline_wave.periodic_schedule import schedule_periodic_dag
    from tilesight.tilesight_new_api import GeneralGemmOptions, NativeModelOptions
    from tilesight_for_tilelang.api import (
        analyze_gemm_primfunc,
        model_gemm_analysis_bundle,
    )
    from tilesight_for_tilelang.calibration import (
        CalibrationProvenance,
        ResourceCapacity,
        bind_profile_to_tilesight_arch,
        profile_from_tilesight_arch,
        tma_stream_calibration_from_mapping,
        wgmma_workload_calibration_from_mapping,
    )
    from tilesight_for_tilelang.physical_extractor import PhysicalArchLimits
    from tilesight_for_tilelang.plan_validation import validate_analysis_plan
    from tilesight_for_tilelang.outcome import profile_analysis_bundle
    from tilesight_for_tilelang.serialization import to_jsonable
    from tilesight_for_tilelang.architecture import make_tilesight_arch
    from tilesight_for_tilelang.tilesight_new_api_bridge import lower_periodic_dags

    from official_gemm_kernel import build_kernel

    m = args.block_m
    n = args.grid_ctas * args.block_n
    specialization = {
        "block_M": args.block_m,
        "block_N": args.block_n,
        "block_K": args.block_k,
        "num_stages": args.num_stages,
        "thread_num": args.threads,
        "enable_rasteration": True,
    }
    os.environ.setdefault("TILELANG_DISABLE_CACHE", "1")
    kernel = build_kernel(m, n, args.k)
    prim_func = kernel.get_tir(**specialization)
    compiled = tilelang.compile(
        prim_func,
        target={"kind": "cuda", "arch": args.target_arch},
    )
    args.kernel_source_output.parent.mkdir(parents=True, exist_ok=True)
    compiled.export_sources(kernel_path=str(args.kernel_source_output))
    device_source = args.kernel_source_output.read_text(encoding="utf-8")

    snapshot, census, bundle = analyze_gemm_primfunc(
        prim_func,
        kernel_id=f"official_gemm_grid{args.grid_ctas}_k{args.k}",
        target_arch=args.target_arch,
        specialization=specialization,
        source_ref="experiments/reproducers/profile_official_gemm_new_api.py",
        generated_device_source=device_source,
        # Schedule/TileSight canonical axes are M, N, batch.
        physical_grid=(1, args.grid_ctas, 1),
        dynamic_smem_bytes=args.dynamic_smem_bytes,
        physical_arch_limits=PhysicalArchLimits(
            max_threads_per_sm=2048,
            max_ctas_per_sm=32,
            registers_per_sm=65536,
            shared_memory_bytes_per_sm=227328,
        ),
    )
    validation = validate_analysis_plan(bundle)
    if not validation.valid:
        raise AssertionError(validation.diagnostics)
    base_arch = make_tilesight_arch(args.tilesight_arch, "microbench")
    overrides = ()
    if args.tensor_throughput_tflops is not None:
        if args.tensor_throughput_tflops <= 0.0:
            raise ValueError("--tensor-throughput-tflops must be positive")
        overrides = (
            ResourceCapacity(
                "tensor.fp16",
                args.tensor_throughput_tflops * 1.0e12,
                "flop",
                CalibrationProvenance(
                    kind="local_workload_microbenchmark",
                    source=args.tensor_calibration_source,
                    timing_source="CUPTI activity",
                    gpu_name="NVIDIA H200",
                    sm_clock_mhz=args.sm_clock_mhz,
                ),
            ),
        )
    resource_profile = profile_from_tilesight_arch(
        base_arch,
        architecture=args.tilesight_arch,
        overrides=overrides,
    )
    arch = bind_profile_to_tilesight_arch(resource_profile, base_arch)
    tma_stream_calibration = None
    if args.tma_stream_profile is not None:
        tma_payload = json.loads(
            args.tma_stream_profile.read_text(encoding="utf-8")
        )
        tma_stream_calibration = tma_stream_calibration_from_mapping(
            tma_payload["profiles"][args.tma_profile_mode]["profile"]
        )
    wgmma_workload_calibration = None
    if args.wgmma_workload_profile is not None:
        wgmma_payload = json.loads(
            args.wgmma_workload_profile.read_text(encoding="utf-8")
        )
        wgmma_workload_calibration = wgmma_workload_calibration_from_mapping(
            wgmma_payload["profile"]
        )
    program, result = model_gemm_analysis_bundle(
        bundle,
        arch=arch,
        general_gemm_options=GeneralGemmOptions(
            cache_policy="stable_shadow",
            cache_sample_budget=64,
        ),
        native_options=NativeModelOptions(
            launch_name=bundle.schedule.launch_name,
            ii_mode="periodic_best",
            boundary_policy="finite_witness",
            max_finite_iterations=8192,
            resident_ctas_per_sm=bundle.occupancy.resident_ctas_per_sm,
        ),
        tma_stream_calibration=tma_stream_calibration,
        wgmma_workload_calibration=wgmma_workload_calibration,
    )
    _structured_program, structured_outcome = profile_analysis_bundle(
        bundle,
        arch=arch,
        cost_oracle=program.cost_oracle,
        lowered_program=program,
        native_options=NativeModelOptions(
            launch_name=bundle.schedule.launch_name,
            boundary_policy="finite_witness",
            max_finite_iterations=8192,
            resident_ctas_per_sm=bundle.occupancy.resident_ctas_per_sm,
        ),
    )
    dag = lower_periodic_dags(program)["ko"]
    envelope = schedule_periodic_dag(dag)
    provenance = dict(result.provenance)
    breakdown = program.cost_oracle.breakdown
    mma_phase = next(
        item for item in program.kernel_ir.periodic_loop("ko").phases
        if item.name == "mma"
    )
    mma_latency_s = program.cost_oracle.resolve(mma_phase).latency
    mainloop_result = next(
        item
        for item in (
            result.region.children if result.region.kind == "sequence" else (result.region,)
        )
        if item.kind == "loop" and item.selected_ii_s is not None
    )
    root_children = (
        result.region.children if result.region.kind == "sequence" else (mainloop_result,)
    )
    mainloop_index = root_children.index(mainloop_result)
    pre_loop_s = sum(item.total_s for item in root_children[:mainloop_index])
    post_loop_s = sum(item.total_s for item in root_children[mainloop_index + 1 :])
    first_completed_iteration_s = (
        pre_loop_s + mainloop_result.first_s + mma_latency_s
    )
    report = {
        "experiment": "real_tilelang_gemm_to_tilesight_new_api",
        "shape": [m, n, args.k],
        "semantic": {
            "checkpoint": snapshot.provenance.checkpoint,
            "census_tileops": census.call_op_counts,
            "launch": to_jsonable(bundle.semantic.launch),
            "coverage": to_jsonable(bundle.semantic.coverage),
        },
        "schedule": {
            "work_grid": list(bundle.schedule.work_grid),
            "loop_iterations": bundle.schedule.periodic_loops[0].iterations,
            "phase_ids": [
                item.id for item in bundle.schedule.periodic_loops[0].phases
            ],
            "resource_orders": {
                key: list(value) for key, value in envelope.best.resource_orders.items()
            },
        },
        "physical": to_jsonable(bundle.physical),
        "occupancy": to_jsonable(bundle.occupancy),
        "resource_profile": to_jsonable(resource_profile),
        "tma_stream_calibration": (
            None
            if tma_stream_calibration is None
            else to_jsonable(tma_stream_calibration)
        ),
        "wgmma_workload_calibration": (
            None
            if wgmma_workload_calibration is None
            else to_jsonable(wgmma_workload_calibration)
        ),
        "model": {
            "resource_ii_ns": envelope.lower_bounds.resource_ii * 1e9,
            "periodic_tma_service_ns": (
                None
                if tma_stream_calibration is None
                else tma_stream_calibration.steady_service_s_per_iteration * 1e9
            ),
            "wgmma_phase_latency_ns": mma_latency_s * 1e9,
            "per_iteration_service_ns": {
                "ddr": breakdown.service.ddr_s * 1e9,
                "l2": breakdown.service.l2_s * 1e9,
                "l1_5": breakdown.service.l1_5_s * 1e9,
                "smem": breakdown.service.smem_s * 1e9,
                "memory": breakdown.service.memory_s * 1e9,
                "tensor": breakdown.service.tensor_s * 1e9,
            },
            "cache_hit_rates": {
                "l1_5": breakdown.cache.l1_5_hit_rate,
                "l2": breakdown.cache.l2_hit_rate,
                "ddr_miss": breakdown.cache.ddr_miss_rate,
            },
            "best_ii_ns": envelope.best.ii * 1e9,
            "worst_ii_ns": envelope.worst.ii * 1e9,
            "profile_outcome": to_jsonable(structured_outcome),
            "resident_ctas_per_sm": result.resident_ctas_per_sm,
            "residency_source": provenance["residency_source"],
            "waves": result.grid.waves,
            "full_waves": result.grid.full_waves,
            "tail_work_units": result.grid.tail_work_units,
            "tail_context_binding": provenance["tail_context_binding"],
            "boundary_strategy": mainloop_result.strategy,
            "pre_loop_ns": pre_loop_s * 1e9,
            "warmup_to_first_mma_start_ns": mainloop_result.first_s * 1e9,
            "first_completed_iteration_ns": first_completed_iteration_s * 1e9,
            "steady_ii_ns": mainloop_result.selected_ii_s * 1e9,
            "steady_total_ns": mainloop_result.steady_s * 1e9,
            "drain_ns": mainloop_result.drain_s * 1e9,
            "post_loop_ns": post_loop_s * 1e9,
            "kernel_body_us": result.kernel_body_s * 1e6,
            "total_us": result.total_s * 1e6,
        },
    }
    rendered = json.dumps(report, indent=2, sort_keys=True)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
