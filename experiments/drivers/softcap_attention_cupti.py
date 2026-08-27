"""Extract a primitive DAG from a real TileLang softcap Attention kernel."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tilesight-python-path", type=Path)
    parser.add_argument("--tensor-throughput-tflops", type=float)
    parser.add_argument("--sm-clock-mhz", type=int)
    parser.add_argument("--kernel-source-output", type=Path)
    parser.add_argument("--capture-cupti", action="store_true")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--captured-iterations", type=int, default=20)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--heads", type=int, default=64)
    parser.add_argument("--seq-q", type=int, default=256)
    parser.add_argument("--seq-kv", type=int, default=256)
    parser.add_argument("--head-dim", type=int, default=64)
    parser.add_argument("--block-m", type=int, default=64)
    parser.add_argument("--block-n", type=int, default=64)
    parser.add_argument(
        "--variant",
        choices=("softcap", "softmax", "gemm_chain"),
        default="softcap",
        help=(
            "Performance ablation: original softcap Attention, online softmax "
            "without tanh, or the same QK/PV/TMA loop without normalization."
        ),
    )
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = _arguments()
    if args.tilesight_python_path is not None:
        sys.path.insert(0, str(args.tilesight_python_path.resolve()))

    import tilelang
    import tilelang.language as T

    from tilesight_for_tilelang.api import (
        analyze_primfunc,
        model_primitive_analysis_bundle,
    )
    from tilesight_for_tilelang.models import (
        FactSource,
        OccupancyEstimate,
        PhysicalLaunchFacts,
    )
    from tilesight_for_tilelang.primitive_graph import (
        PrimitiveGraphOptions,
        build_primitive_analysis_bundle,
        infer_primitive_graph_options,
    )

    batch = args.batch
    heads = args.heads
    seq_q = args.seq_q
    seq_kv = args.seq_kv
    dim = args.head_dim
    block_m = args.block_m
    block_n = args.block_n
    variant = args.variant
    if min(batch, heads, seq_q, seq_kv, dim, block_m, block_n) <= 0:
        raise ValueError("Attention shapes and tiles must be positive")
    if seq_q % block_m or seq_kv % block_n:
        raise ValueError("this validation sweep requires complete Q and KV tiles")
    num_stages = 2
    threads = 128
    softcap = 50.0
    scale = (1.0 / dim) ** 0.5 * 1.44269504
    dtype = T.float16
    accum_dtype = T.float32

    @tilelang.jit(out_idx=[3])
    def flashattn():
        @T.prim_func
        def main(
            Q: T.Tensor((batch, heads, seq_q, dim), dtype),
            K: T.Tensor((batch, heads, seq_kv, dim), dtype),
            V: T.Tensor((batch, heads, seq_kv, dim), dtype),
            Output: T.Tensor((batch, heads, seq_q, dim), dtype),
        ):
            with T.Kernel(T.ceildiv(seq_q, block_m), heads, batch, threads=threads) as (
                bx,
                by,
                bz,
            ):
                q_shared = T.alloc_shared((block_m, dim), dtype)
                k_shared = T.alloc_shared((block_n, dim), dtype)
                v_shared = T.alloc_shared((block_n, dim), dtype)
                o_shared = T.alloc_shared((block_m, dim), dtype)
                acc_s = T.alloc_fragment((block_m, block_n), accum_dtype)
                acc_s_cast = T.alloc_fragment((block_m, block_n), dtype)
                acc_o = T.alloc_fragment((block_m, dim), accum_dtype)
                if variant != "gemm_chain":
                    scores_max = T.alloc_fragment((block_m,), accum_dtype)
                    scores_max_prev = T.alloc_fragment((block_m,), accum_dtype)
                    scores_scale = T.alloc_fragment((block_m,), accum_dtype)
                    scores_sum = T.alloc_fragment((block_m,), accum_dtype)
                    logsum = T.alloc_fragment((block_m,), accum_dtype)

                T.copy(Q[bz, by, bx * block_m : (bx + 1) * block_m, :], q_shared)
                T.fill(acc_o, 0)
                if variant != "gemm_chain":
                    T.fill(logsum, 0)
                    T.fill(scores_max, -T.infinity(accum_dtype))

                for ko in T.Pipelined(T.ceildiv(seq_kv, block_n), num_stages=num_stages):
                    T.copy(
                        K[bz, by, ko * block_n : (ko + 1) * block_n, :],
                        k_shared,
                    )
                    for i, j in T.Parallel(block_m, block_n):
                        acc_s[i, j] = 0
                    T.gemm(
                        q_shared,
                        k_shared,
                        acc_s,
                        transpose_B=True,
                        policy=T.GemmWarpPolicy.FullRow,
                    )
                    if variant == "softcap":
                        for i, j in T.Parallel(block_m, block_n):
                            acc_s[i, j] = T.tanh(acc_s[i, j] / softcap) * softcap

                    if variant != "gemm_chain":
                        T.copy(scores_max, scores_max_prev)
                        T.fill(scores_max, -T.infinity(accum_dtype))
                        T.reduce_max(acc_s, scores_max, dim=1, clear=False)
                        for i in T.Parallel(block_m):
                            scores_max[i] = T.max(scores_max[i], scores_max_prev[i])
                        for i in T.Parallel(block_m):
                            scores_scale[i] = T.exp2(
                                scores_max_prev[i] * scale - scores_max[i] * scale
                            )
                        for i, j in T.Parallel(block_m, block_n):
                            acc_s[i, j] = T.exp2(
                                acc_s[i, j] * scale - scores_max[i] * scale
                            )
                        T.reduce_sum(acc_s, scores_sum, dim=1)
                        for i in T.Parallel(block_m):
                            logsum[i] = logsum[i] * scores_scale[i] + scores_sum[i]
                    T.copy(acc_s, acc_s_cast)
                    if variant != "gemm_chain":
                        for i, j in T.Parallel(block_m, dim):
                            acc_o[i, j] *= scores_scale[i]

                    T.copy(
                        V[bz, by, ko * block_n : (ko + 1) * block_n, :],
                        v_shared,
                    )
                    T.gemm(
                        acc_s_cast,
                        v_shared,
                        acc_o,
                        policy=T.GemmWarpPolicy.FullRow,
                    )

                if variant != "gemm_chain":
                    for i, j in T.Parallel(block_m, dim):
                        acc_o[i, j] /= logsum[i]
                T.copy(acc_o, o_shared)
                T.copy(
                    o_shared,
                    Output[bz, by, bx * block_m : (bx + 1) * block_m, :],
                )

        return main

    kernel = flashattn()
    _snapshot, census, plan = analyze_primfunc(
        kernel.prim_func,
        kernel_id="softcap_attention_specimen",
        target_arch="sm_90a",
    )
    source = FactSource(
        "decoded_fact",
        "softcap_attention_graph_contract",
        "semantic_tir",
        "high",
    )
    physical = PhysicalLaunchFacts(
        physical_grid=plan.launch.grid,
        physical_block=tuple(int(item) for item in plan.launch.block),
        sources=(),
    )
    occupancy = OccupancyEstimate(1, ("contract",), {"contract": 1}, source)
    compiled = None
    device_source = None
    physical_limits = None
    if args.kernel_source_output is not None or args.capture_cupti:
        from tilesight_for_tilelang.physical_extractor import (
            PhysicalArchLimits,
            estimate_residency_from_physical_facts,
            extract_cuda_physical_facts,
        )

        os.environ.setdefault("TILELANG_DISABLE_CACHE", "1")
        compiled = tilelang.compile(
            kernel.prim_func,
            target={"kind": "cuda", "arch": "sm_90a"},
        )
    if args.kernel_source_output is not None:
        assert compiled is not None
        args.kernel_source_output.parent.mkdir(parents=True, exist_ok=True)
        compiled.export_sources(kernel_path=str(args.kernel_source_output))
        device_source = args.kernel_source_output.read_text(encoding="utf-8")
        physical = extract_cuda_physical_facts(
            device_source,
            physical_grid=plan.launch.grid,
        )
        physical_limits = PhysicalArchLimits(
            max_threads_per_sm=2048,
            max_ctas_per_sm=32,
            registers_per_sm=65536,
            shared_memory_bytes_per_sm=227328,
        )
        occupancy = estimate_residency_from_physical_facts(
            physical,
            physical_limits,
        )
    capture_metadata = None
    if args.capture_cupti:
        if min(args.warmup, args.captured_iterations) <= 0:
            raise ValueError("warmup and captured iterations must be positive")
        import torch

        slab_count = args.warmup + args.captured_iterations
        q = torch.empty(
            (slab_count, batch, heads, seq_q, dim),
            device="cuda",
            dtype=torch.float16,
        )
        k = torch.empty(
            (slab_count, batch, heads, seq_kv, dim),
            device="cuda",
            dtype=torch.float16,
        )
        v = torch.empty_like(k)
        result = None
        for index in range(args.warmup):
            result = kernel(q[index], k[index], v[index])
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
        for index in range(args.warmup, slab_count):
            result = kernel(q[index], k[index], v[index])
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
        assert result is not None
        properties = torch.cuda.get_device_properties(torch.cuda.current_device())
        capture_metadata = {
            "timing_source": "external_cupti_activity",
            "warmup": args.warmup,
            "captured_iterations": args.captured_iterations,
            "disjoint_input_slab_per_launch": True,
            "gpu_name": properties.name,
            "sm_count": properties.multi_processor_count,
        }
    inferred_options = infer_primitive_graph_options(
        plan,
        launch_name="softcap_attention",
    )
    graph_options = PrimitiveGraphOptions(
        periodic_loop_id=inferred_options.periodic_loop_id,
        iterations=inferred_options.iterations,
        stages=inferred_options.stages,
        work_grid=inferred_options.work_grid,
        periodic_graph_id="kv_mainloop",
        launch_name="softcap_attention",
        boundary_anchor_operation_id=inferred_options.boundary_anchor_operation_id,
        selection_provenance=inferred_options.selection_provenance,
    )
    bundle = build_primitive_analysis_bundle(
        plan,
        graph_options,
        physical=physical,
        occupancy=occupancy,
    )
    schedule = bundle.schedule
    loop = schedule.periodic_loops[0]
    tilesight_result = None
    periodic_cost_coverage = None
    boundary_cost_coverage = None
    if args.tilesight_python_path is not None:
        from tilesight.tilesight_new_api import NativeModelOptions

        from tilesight_for_tilelang.architecture import make_tilesight_arch
        from tilesight_for_tilelang.calibration import (
            CalibrationProvenance,
            ResourceCapacity,
            profile_from_tilesight_arch,
        )
        from tilesight_for_tilelang.costs import (
            CompositePlanCostOracle,
            ModelFeasibleBoundPlanCostOracle,
        )
        from tilesight_for_tilelang import profile_tilelang_kernel
        from tilesight_for_tilelang.tilesight_new_api_bridge import (
            lower_periodic_dags,
        )

        all_phases = tuple(loop.phases) + tuple(schedule.standalone_phases)
        base_arch = make_tilesight_arch("h200", "microbench")
        overrides = ()
        if args.tensor_throughput_tflops is not None:
            overrides = (
                ResourceCapacity(
                    "tensor.fp16",
                    args.tensor_throughput_tflops * 1.0e12,
                    "flop",
                    CalibrationProvenance(
                        "local_workload_microbenchmark",
                        "locked H200 compute-bound GEMM",
                        timing_source="CUPTI activity",
                        gpu_name="NVIDIA H200",
                        sm_clock_mhz=args.sm_clock_mhz,
                    ),
                ),
            )
        capacity_profile = profile_from_tilesight_arch(
            base_arch,
            architecture="h200",
            overrides=overrides,
        )
        coverage_oracle = CompositePlanCostOracle(
            (
                ModelFeasibleBoundPlanCostOracle(
                    capacity_profile,
                    fallback_utilization=0.85,
                ),
            )
        )
        periodic_cost_coverage = asdict(coverage_oracle.coverage(tuple(loop.phases)))
        boundary_cost_coverage = asdict(
            coverage_oracle.coverage(tuple(schedule.standalone_phases))
        )
        program, result = model_primitive_analysis_bundle(
            bundle,
            arch=SimpleNamespace(
                sm_count=132,
                configurable_smem_capacity=228 * 1024,
                tmem_capacity_per_sm=0,
            ),
            cost_oracle=coverage_oracle,
            options=NativeModelOptions(
                launch_name="softcap_attention",
                ii_mode="periodic_best",
                boundary_policy="finite_witness",
                resident_ctas_per_sm=1,
                kernel_launch_s=0.0,
            ),
        )
        dag = lower_periodic_dags(program)[loop.id]
        public_report = profile_tilelang_kernel(
            kernel.prim_func,
            kernel_id="softcap_attention_specimen",
            target_arch="sm_90a",
            arch=SimpleNamespace(
                sm_count=132,
                configurable_smem_capacity=228 * 1024,
                tmem_capacity_per_sm=0,
            ),
            cost_oracle=coverage_oracle,
            graph_options=graph_options,
            generated_device_source=device_source,
            physical_grid=plan.launch.grid,
            physical_arch_limits=physical_limits,
            native_options=NativeModelOptions(
                launch_name="softcap_attention",
                boundary_policy="finite_witness",
                resident_ctas_per_sm=1,
                kernel_launch_s=0.0,
            ),
        )
        structured_outcome = public_report.outcome
        loop_result = next(
            item
            for item in (
                result.region.children
                if result.region.kind == "sequence"
                else (result.region,)
            )
            if item.kind == "loop"
        )
        tilesight_result = {
            "status": "tilesight_roofline_model_feasible_bound",
            "selected_ii_ns": loop_result.selected_ii_s * 1e9,
            "kernel_body_ns": result.kernel_body_s * 1e9,
            "dag_phase_count": len(dag.phases),
            "dag_dependency_count": len(dag.dependencies),
            "resources": sorted(
                {use.resource for phase in dag.phases for use in phase.resources}
            ),
            "periodic_phase_costs_ns": {
                phase.id: coverage_oracle.resolve(phase).latency_s * 1e9
                for phase in loop.phases
            },
            "profile_outcome": asdict(structured_outcome),
        }
    payload = {
        "census": asdict(census),
        "case": {
            "batch": batch,
            "heads": heads,
            "seq_q": seq_q,
            "seq_kv": seq_kv,
            "head_dim": dim,
            "block_m": block_m,
            "block_n": block_n,
            "variant": variant,
            "softcap": softcap,
        },
        "operations": [asdict(item) for item in plan.operations],
        "semantic_dependencies": [asdict(item) for item in plan.dependencies],
        "coverage": asdict(plan.coverage),
        "diagnostics": [asdict(item) for item in plan.diagnostics],
        "periodic_loop": asdict(loop),
        "standalone_phases": [asdict(item) for item in schedule.standalone_phases],
        "schedule_coverage": asdict(schedule.coverage),
        "physical": asdict(physical),
        "occupancy": asdict(occupancy),
        "cupti_capture": capture_metadata,
        "cost_coverage": {
            "periodic": periodic_cost_coverage,
            "boundary": boundary_cost_coverage,
        },
        "tilesight": tilesight_result,
    }
    encoded = json.dumps(payload, indent=2, sort_keys=True)
    if args.output is None:
        print(encoded)
    else:
        args.output.write_text(encoded + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
