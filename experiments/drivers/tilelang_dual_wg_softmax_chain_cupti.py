"""Measure two concurrent TileOps online-softmax chains with CUPTI.

This benchmark mirrors the physical consumer layout of the H200 TileOps
prefill kernel: one 384-thread CTA contains a 128-thread producer warpgroup
and two 128-thread consumer warpgroups.  The producer is idle during the
fitted loop, while each consumer carries an independent 64x128 FP32 score
fragment through the exact TileOps online-softmax implementation.

One SS-WGMMA per consumer establishes the real accumulator layout before the
serial loop.  All setup and final stores are affine-intercept work.  The
sweep slope is therefore the elapsed time for two concurrent softmax chains
to advance by one iteration.  No CUDA event is used.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def _build_kernel(
    grid_ctas: int,
    chain_iterations: int,
    block_rows: int,
    block_cols: int,
    scale: float,
):
    import tilelang
    import tilelang.language as T

    from tileops.kernels.online_softmax import (
        make_online_softmax_with_mask_guard,
    )

    @tilelang.jit(
        pass_configs={
            tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
            tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
        },
        compile_flags=["-O3", "--use_fast_math"],
    )
    def kernel(
        q,
        k,
        grid_ctas: int,
        chain_iterations: int,
        block_rows: int,
        block_cols: int,
        thread_num: int,
    ):
        q: T.Tensor((grid_ctas * 2 * block_rows, block_cols), T.float16)
        k: T.Tensor((grid_ctas * block_cols, block_cols), T.float16)
        output = T.empty(
            (grid_ctas * 2 * block_rows, block_cols), T.float32
        )

        online_softmax_1 = make_online_softmax_with_mask_guard(
            scale,
            "float",
            block_rows,
            block_cols,
        )
        online_softmax_2 = make_online_softmax_with_mask_guard(
            scale,
            "float",
            block_rows,
            block_cols,
        )
        with T.Kernel(grid_ctas, threads=thread_num) as bx:
            q_shared_1 = T.alloc_shared((block_rows, block_cols), T.float16)
            q_shared_2 = T.alloc_shared((block_rows, block_cols), T.float16)
            k_shared = T.alloc_shared((block_cols, block_cols), T.float16)

            acc_s_1 = T.alloc_fragment((block_rows, block_cols), T.float32)
            scores_max_1 = T.alloc_fragment((block_rows,), T.float32)
            scores_max_prev_1 = T.alloc_fragment((block_rows,), T.float32)
            scores_scale_1 = T.alloc_fragment((block_rows,), T.float32)
            scores_sum_1 = T.alloc_fragment((block_rows,), T.float32)
            logsum_1 = T.alloc_fragment((block_rows,), T.float32)

            acc_s_2 = T.alloc_fragment((block_rows, block_cols), T.float32)
            scores_max_2 = T.alloc_fragment((block_rows,), T.float32)
            scores_max_prev_2 = T.alloc_fragment((block_rows,), T.float32)
            scores_scale_2 = T.alloc_fragment((block_rows,), T.float32)
            scores_sum_2 = T.alloc_fragment((block_rows,), T.float32)
            logsum_2 = T.alloc_fragment((block_rows,), T.float32)

            # Setup is outside the fitted serial loop.  Using all CTA threads
            # for these synchronous copies changes only the affine intercept.
            T.copy(q[bx * 2 * block_rows, 0], q_shared_1)
            T.copy(q[(bx * 2 + 1) * block_rows, 0], q_shared_2)
            T.copy(k[bx * block_cols, 0], k_shared)
            T.sync_threads()

            tx = T.get_thread_binding()
            if tx < 128:
                T.dec_max_nreg(24)
            elif tx < 256:
                T.inc_max_nreg(240)
                T.wgmma_gemm(
                    q_shared_1,
                    k_shared,
                    acc_s_1,
                    transpose_B=True,
                    policy=T.GemmWarpPolicy.FullRow,
                    clear_accum=True,
                )
                T.wait_wgmma(0)
                T.warpgroup_fence_operand(acc_s_1, num_regs=64)
                T.fill(scores_max_1, -T.infinity(T.float32))
                T.clear(scores_max_prev_1)
                T.clear(scores_scale_1)
                T.clear(scores_sum_1)
                T.clear(logsum_1)
                for _ in T.serial(chain_iterations):
                    online_softmax_1(
                        acc_s_1,
                        scores_max_1,
                        scores_max_prev_1,
                        scores_scale_1,
                        scores_sum_1,
                        logsum_1,
                    )
                T.copy(acc_s_1, output[bx * 2 * block_rows, 0])
            else:
                T.inc_max_nreg(240)
                T.wgmma_gemm(
                    q_shared_2,
                    k_shared,
                    acc_s_2,
                    transpose_B=True,
                    policy=T.GemmWarpPolicy.FullRow,
                    clear_accum=True,
                )
                T.wait_wgmma(0)
                T.warpgroup_fence_operand(acc_s_2, num_regs=64)
                T.fill(scores_max_2, -T.infinity(T.float32))
                T.clear(scores_max_prev_2)
                T.clear(scores_scale_2)
                T.clear(scores_sum_2)
                T.clear(logsum_2)
                for _ in T.serial(chain_iterations):
                    online_softmax_2(
                        acc_s_2,
                        scores_max_2,
                        scores_max_prev_2,
                        scores_scale_2,
                        scores_sum_2,
                        logsum_2,
                    )
                T.copy(
                    acc_s_2,
                    output[(bx * 2 + 1) * block_rows, 0],
                )
        return output

    return kernel


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--grid-ctas", type=int, default=132)
    parser.add_argument("--chain-iterations", type=int, required=True)
    parser.add_argument("--threads", type=int, default=384)
    parser.add_argument("--block-rows", type=int, default=64)
    parser.add_argument("--block-cols", type=int, default=128)
    parser.add_argument("--scale", type=float, default=0.12751743)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--target-arch", default="sm_90a")
    parser.add_argument("--metadata-output", type=Path)
    parser.add_argument("--kernel-source-output", type=Path)
    parser.add_argument("--compile-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if min(
        args.grid_ctas,
        args.chain_iterations,
        args.threads,
        args.block_rows,
        args.block_cols,
        args.warmup,
        args.iterations,
    ) <= 0:
        raise ValueError("all sizes and iteration counts must be positive")
    if args.threads != 384:
        raise ValueError("physical dual-consumer benchmark requires 384 threads")

    specialization = {
        "grid_ctas": args.grid_ctas,
        "chain_iterations": args.chain_iterations,
        "block_rows": args.block_rows,
        "block_cols": args.block_cols,
        "thread_num": args.threads,
    }
    os.environ.setdefault("TILELANG_DISABLE_CACHE", "1")
    import tilelang
    import torch

    kernel = _build_kernel(
        args.grid_ctas,
        args.chain_iterations,
        args.block_rows,
        args.block_cols,
        args.scale,
    )
    prim_func = kernel.get_tir(**specialization)
    compiled = tilelang.compile(
        prim_func,
        target={"kind": "cuda", "arch": args.target_arch},
    )
    if args.kernel_source_output is not None:
        args.kernel_source_output.parent.mkdir(parents=True, exist_ok=True)
        compiled.export_sources(kernel_path=str(args.kernel_source_output))

    if args.compile_only:
        print(json.dumps({"compile_only": True}, indent=2))
        return

    slab_count = args.warmup + args.iterations
    q = torch.randn(
        (
            slab_count,
            args.grid_ctas * 2 * args.block_rows,
            args.block_cols,
        ),
        device="cuda",
        dtype=torch.float16,
    )
    k = torch.randn(
        (
            slab_count,
            args.grid_ctas * args.block_cols,
            args.block_cols,
        ),
        device="cuda",
        dtype=torch.float16,
    )
    result = None
    for index in range(args.warmup):
        result = compiled(q[index], k[index])
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    for index in range(args.warmup, slab_count):
        result = compiled(q[index], k[index])
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()
    assert result is not None

    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    metadata = {
        "experiment": "tileops_dual_wg_online_softmax_chain_cupti",
        "timing_source": "external_cupti_activity",
        "grid_ctas": args.grid_ctas,
        "chain_iterations_per_cta": args.chain_iterations,
        "softmax_operations_per_chain_iteration": 2,
        "fragment_shape_per_consumer_wg": [args.block_rows, args.block_cols],
        "score_dtype": "float32",
        "qk_input_dtype": "float16",
        "state_dtype": "float32",
        "implementation": "make_online_softmax_with_mask_guard",
        "physical_threads": args.threads,
        "producer_warpgroups_per_cta": 1,
        "consumer_warpgroups_per_cta": 2,
        "register_allocation_per_thread": {
            "producer": 24,
            "consumer_0": 240,
            "consumer_1": 240,
        },
        "warmup": args.warmup,
        "captured_iterations": args.iterations,
        "disjoint_slab_per_launch": True,
        "gpu_name": props.name,
        "sm_count": props.multi_processor_count,
        "target_arch": args.target_arch,
        "scale": args.scale,
        "includes_causal_mask_loop": False,
        "includes_probability_cast": False,
        "includes_output_rescale": False,
        "layout_anchor": "one_64x128x128_ss_wgmma_per_consumer_outside_fitted_loop",
    }
    rendered = json.dumps(metadata, indent=2, sort_keys=True)
    if args.metadata_output is not None:
        args.metadata_output.parent.mkdir(parents=True, exist_ok=True)
        args.metadata_output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
