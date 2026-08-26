"""Measure the exact TileOps online-softmax dependency chain with CUPTI.

The target is one H200 prefill consumer-warpgroup score fragment: 64 rows by
128 columns of FP32 QK accumulators.  One SS-WGMMA is executed before the
measured serial loop so TileLang assigns the score fragment the exact WGMMA
accumulator layout (64 FP32 values/thread with a four-thread row reduction).
That setup is affine-intercept work.  The score fragment and online state are
then carried across the serial loop, exposing dependent softmax latency as the
sweep slope.  No CUDA event is created; profiler start and stop only delimit
the external CUPTI activity capture.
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
        q: T.Tensor((grid_ctas * block_rows, block_cols), T.float16)
        k: T.Tensor((grid_ctas * block_cols, block_cols), T.float16)
        output = T.empty(
            (grid_ctas * block_rows, block_cols), T.float32
        )

        online_softmax = make_online_softmax_with_mask_guard(
            scale,
            "float",
            block_rows,
            block_cols,
        )
        with T.Kernel(grid_ctas, threads=thread_num) as bx:
            q_shared = T.alloc_shared((block_rows, block_cols), T.float16)
            k_shared = T.alloc_shared((block_cols, block_cols), T.float16)
            acc_s = T.alloc_fragment((block_rows, block_cols), T.float32)
            scores_max = T.alloc_fragment((block_rows,), T.float32)
            scores_max_prev = T.alloc_fragment((block_rows,), T.float32)
            scores_scale = T.alloc_fragment((block_rows,), T.float32)
            scores_sum = T.alloc_fragment((block_rows,), T.float32)
            logsum = T.alloc_fragment((block_rows,), T.float32)

            T.copy(q[bx * block_rows, 0], q_shared)
            T.copy(k[bx * block_cols, 0], k_shared)
            T.wgmma_gemm(
                q_shared,
                k_shared,
                acc_s,
                transpose_B=True,
                policy=T.GemmWarpPolicy.FullRow,
                clear_accum=True,
            )
            T.wait_wgmma(0)
            T.warpgroup_fence_operand(acc_s, num_regs=64)
            T.fill(scores_max, -T.infinity(T.float32))
            T.clear(scores_max_prev)
            T.clear(scores_scale)
            T.clear(scores_sum)
            T.clear(logsum)
            for _ in T.serial(chain_iterations):
                online_softmax(
                    acc_s,
                    scores_max,
                    scores_max_prev,
                    scores_scale,
                    scores_sum,
                    logsum,
                )
            T.copy(acc_s, output[bx * block_rows, 0])
        return output

    return kernel


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--grid-ctas", type=int, default=132)
    parser.add_argument("--chain-iterations", type=int, required=True)
    parser.add_argument("--threads", type=int, default=128)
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
            args.grid_ctas * args.block_rows,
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
        "experiment": "tileops_online_softmax_dependency_chain_cupti",
        "timing_source": "external_cupti_activity",
        "grid_ctas": args.grid_ctas,
        "chain_iterations_per_cta": args.chain_iterations,
        "fragment_shape": [args.block_rows, args.block_cols],
        "score_dtype": "float32",
        "qk_input_dtype": "float16",
        "state_dtype": "float32",
        "implementation": "make_online_softmax_with_mask_guard",
        "semantic_threads": args.threads,
        "consumer_warpgroups_per_cta": 1,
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
        "layout_anchor": "one_64x128x128_ss_wgmma_outside_fitted_loop",
    }
    rendered = json.dumps(metadata, indent=2, sort_keys=True)
    if args.metadata_output is not None:
        args.metadata_output.parent.mkdir(parents=True, exist_ok=True)
        args.metadata_output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
