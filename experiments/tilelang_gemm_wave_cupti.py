"""Launch one TileLang GEMM shape for external CUPTI activity tracing.

The experiment keeps the work performed by one CTA fixed and changes only the
number of output tiles in the grid.  Run one process per ``--grid-ctas`` value
under Nsight Systems with ``--capture-range=cudaProfilerApi``.  Kernel timing
comes exclusively from CUPTI activity timestamps; this driver creates no CUDA
events.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def _build_kernel(m: int, n: int, k: int):
    import tilelang
    import tilelang.language as T

    @tilelang.jit
    def kernel(
        A,
        B,
        block_M: int,
        block_N: int,
        block_K: int,
        num_stages: int,
        thread_num: int,
        enable_rasteration: bool,
    ):
        dtype = T.float16
        accum_dtype = T.float32
        A: T.Tensor((m, k), dtype)
        B: T.Tensor((n, k), dtype)
        C = T.empty((m, n), dtype)

        with T.Kernel(
            T.ceildiv(n, block_N),
            T.ceildiv(m, block_M),
            threads=thread_num,
        ) as (bx, by):
            A_shared = T.alloc_shared((block_M, block_K), dtype)
            B_shared = T.alloc_shared((block_N, block_K), dtype)
            C_local = T.alloc_fragment((block_M, block_N), accum_dtype)
            C_shared = T.alloc_shared((block_M, block_N), dtype)
            T.use_swizzle(panel_size=10, enable=enable_rasteration)
            T.clear(C_local)
            for ko in T.Pipelined(T.ceildiv(k, block_K), num_stages=num_stages):
                T.copy(A[by * block_M, ko * block_K], A_shared)
                T.copy(B[bx * block_N, ko * block_K], B_shared)
                T.gemm(A_shared, B_shared, C_local, transpose_B=True)
            T.copy(C_local, C_shared)
            T.copy(C_shared, C[by * block_M, bx * block_N])
        return C

    return kernel


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--grid-ctas", type=int, required=True)
    parser.add_argument("--k", type=int, default=8192)
    parser.add_argument("--block-m", type=int, default=128)
    parser.add_argument("--block-n", type=int, default=128)
    parser.add_argument("--block-k", type=int, default=32)
    parser.add_argument("--num-stages", type=int, default=3)
    parser.add_argument("--threads", type=int, default=128)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--flush-mb", type=int, default=256)
    parser.add_argument(
        "--source-policy",
        choices=("flush_reuse", "disjoint_slabs"),
        default="flush_reuse",
    )
    parser.add_argument("--target-arch", default="sm_90a")
    parser.add_argument("--metadata-output", type=Path)
    parser.add_argument("--kernel-source-output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if args.grid_ctas <= 0:
        raise ValueError("--grid-ctas must be positive")
    if min(args.block_m, args.block_n, args.block_k, args.k) <= 0:
        raise ValueError("tile sizes and K must be positive")
    if args.k % args.block_k:
        raise ValueError("K must be divisible by block K for this controlled scan")
    if min(args.warmup, args.iterations) <= 0:
        raise ValueError("warmup and iterations must be positive")

    # A single M tile makes grid_ctas equal to gridDim.x exactly.  N remains a
    # multiple of block N, so no boundary CTA is introduced at any scan point.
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
    import tilelang
    import torch

    kernel = _build_kernel(m, n, args.k)
    prim_func = kernel.get_tir(**specialization)
    compiled = tilelang.compile(
        prim_func,
        target={"kind": "cuda", "arch": args.target_arch},
    )
    if args.kernel_source_output is not None:
        args.kernel_source_output.parent.mkdir(parents=True, exist_ok=True)
        compiled.export_sources(kernel_path=str(args.kernel_source_output))

    slab_count = args.warmup + args.iterations
    if args.source_policy == "flush_reuse":
        # Zero inputs give a cheap correctness invariant without running a
        # second large reference GEMM.
        a = torch.zeros((m, args.k), device="cuda", dtype=torch.float16)
        b = torch.zeros((n, args.k), device="cuda", dtype=torch.float16)
        flush_numel = args.flush_mb * 1024 * 1024 // 4
        flush = torch.empty(flush_numel, device="cuda", dtype=torch.int32)
        inputs = tuple((a, b) for _ in range(slab_count))
    else:
        # No CUDA kernel initializes these inputs, and no address slab is ever
        # reused.  This matches the TMA calibration's cold-stream definition.
        a = torch.empty(
            (slab_count, m, args.k), device="cuda", dtype=torch.float16
        )
        b = torch.empty(
            (slab_count, n, args.k), device="cuda", dtype=torch.float16
        )
        flush = None
        inputs = tuple((a[index], b[index]) for index in range(slab_count))

    result = None
    for index in range(args.warmup):
        if flush is not None:
            flush.zero_()
        result = compiled(*inputs[index])
    torch.cuda.synchronize()
    assert result is not None
    if args.source_policy == "flush_reuse" and torch.count_nonzero(result).item() != 0:
        raise AssertionError("zero-input GEMM produced a non-zero output")
    torch.cuda.synchronize()

    # These APIs delimit the CUPTI capture range only.  They do not time the
    # kernel; durations are read later from CUDA kernel activity records.
    torch.cuda.cudart().cudaProfilerStart()
    for index in range(args.warmup, slab_count):
        if flush is not None:
            flush.zero_()
        result = compiled(*inputs[index])
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()

    device = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(device)
    metadata = {
        "experiment": "tilelang_gemm_grid_wave_cupti",
        "timing_source": "external_cupti_activity",
        "shape": [m, n, args.k],
        "tile": [args.block_m, args.block_n, args.block_k],
        "grid": [args.grid_ctas, 1, 1],
        "grid_ctas": args.grid_ctas,
        "k_iterations_per_cta": args.k // args.block_k,
        "semantic_threads": args.threads,
        "num_stages": args.num_stages,
        "warmup": args.warmup,
        "captured_iterations": args.iterations,
        "flush_mb_per_iteration": args.flush_mb,
        "source_policy": args.source_policy,
        "disjoint_slab_per_launch": args.source_policy == "disjoint_slabs",
        "gpu_name": props.name,
        "sm_count": props.multi_processor_count,
        "target_arch": args.target_arch,
        "correctness": (
            "zero_input_pass"
            if args.source_policy == "flush_reuse"
            else "not_checked_uninitialized_input"
        ),
    }
    rendered = json.dumps(metadata, indent=2, sort_keys=True)
    if args.metadata_output is not None:
        args.metadata_output.parent.mkdir(parents=True, exist_ok=True)
        args.metadata_output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
