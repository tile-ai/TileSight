"""Profile a TileLang Hopper TMA stream with CUPTI activity timestamps.

The benchmark preserves the GEMM producer/consumer software-pipeline shape but
removes tensor-core work.  Every captured launch receives a disjoint source
slab, so the private operand has no address reuse across CTAs, K iterations, or
launches.  CUDA events are intentionally not created.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def _build_kernel(grid_ctas: int, k: int, private_a: bool):
    import tilelang
    import tilelang.language as T

    block_rows = 128
    block_k = 32
    a_rows = grid_ctas * block_rows if private_a else block_rows

    @tilelang.jit
    def kernel(
        A,
        B,
        grid_ctas: int,
        k: int,
        a_rows: int,
        block_rows: int,
        block_k: int,
        private_a: bool,
        num_stages: int,
        thread_num: int,
    ):
        dtype = T.float16
        accum_dtype = T.float32
        A: T.Tensor((a_rows, k), dtype)
        B: T.Tensor((grid_ctas * block_rows, k), dtype)
        O = T.empty((grid_ctas * block_rows,), dtype)

        with T.Kernel(grid_ctas, threads=thread_num) as bx:
            A_shared = T.alloc_shared((block_rows, block_k), dtype)
            B_shared = T.alloc_shared((block_rows, block_k), dtype)
            Acc = T.alloc_fragment((block_rows,), accum_dtype)
            T.clear(Acc)
            for ko in T.Pipelined(k // block_k, num_stages=num_stages):
                a_row = bx * block_rows if private_a else 0
                T.copy(A[a_row, ko * block_k], A_shared)
                T.copy(B[bx * block_rows, ko * block_k], B_shared)
                # One scalar per consumer thread is enough to make both TMA
                # results observable while keeping consumer service far below
                # the 16 KiB global-memory transaction under calibration.
                for i in T.Parallel(block_rows):
                    Acc[i] += T.cast(A_shared[i, 0], accum_dtype)
                    Acc[i] += T.cast(B_shared[i, 0], accum_dtype)
            T.copy(Acc, O[bx * block_rows])
        return O

    return kernel


def _build_full_consumer_kernel(grid_ctas: int, k: int, private_a: bool):
    """Variant that reads every element of both staged tiles each iteration."""

    import tilelang
    import tilelang.language as T

    block_rows = 128
    block_k = 32
    a_rows = grid_ctas * block_rows if private_a else block_rows

    @tilelang.jit
    def kernel(
        A,
        B,
        grid_ctas: int,
        k: int,
        a_rows: int,
        block_rows: int,
        block_k: int,
        private_a: bool,
        num_stages: int,
        thread_num: int,
    ):
        dtype = T.float16
        accum_dtype = T.float32
        A: T.Tensor((a_rows, k), dtype)
        B: T.Tensor((grid_ctas * block_rows, k), dtype)
        O = T.empty((grid_ctas * block_rows, block_k), dtype)

        with T.Kernel(grid_ctas, threads=thread_num) as bx:
            A_shared = T.alloc_shared((block_rows, block_k), dtype)
            B_shared = T.alloc_shared((block_rows, block_k), dtype)
            Acc = T.alloc_fragment((block_rows, block_k), accum_dtype)
            O_shared = T.alloc_shared((block_rows, block_k), dtype)
            T.clear(Acc)
            for ko in T.Pipelined(k // block_k, num_stages=num_stages):
                a_row = bx * block_rows if private_a else 0
                T.copy(A[a_row, ko * block_k], A_shared)
                T.copy(B[bx * block_rows, ko * block_k], B_shared)
                for i, j in T.Parallel(block_rows, block_k):
                    Acc[i, j] += T.cast(A_shared[i, j], accum_dtype)
                    Acc[i, j] += T.cast(B_shared[i, j], accum_dtype)
            T.copy(Acc, O_shared)
            T.copy(O_shared, O[bx * block_rows, 0])
        return O

    return kernel


def _build_full_consumer_minimal_boundary_kernel(
    grid_ctas: int,
    k: int,
    private_a: bool,
):
    """Read both full tiles but retain only one accumulator per consumer thread."""

    import tilelang
    import tilelang.language as T

    block_rows = 128
    block_k = 32
    a_rows = grid_ctas * block_rows if private_a else block_rows

    @tilelang.jit
    def kernel(
        A,
        B,
        grid_ctas: int,
        k: int,
        a_rows: int,
        block_rows: int,
        block_k: int,
        private_a: bool,
        num_stages: int,
        thread_num: int,
    ):
        dtype = T.float16
        accum_dtype = T.float32
        A: T.Tensor((a_rows, k), dtype)
        B: T.Tensor((grid_ctas * block_rows, k), dtype)
        O = T.empty((grid_ctas * block_rows,), dtype)

        with T.Kernel(grid_ctas, threads=thread_num) as bx:
            A_shared = T.alloc_shared((block_rows, block_k), dtype)
            B_shared = T.alloc_shared((block_rows, block_k), dtype)
            Acc = T.alloc_fragment((block_rows,), accum_dtype)
            T.clear(Acc)
            for ko in T.Pipelined(k // block_k, num_stages=num_stages):
                a_row = bx * block_rows if private_a else 0
                T.copy(A[a_row, ko * block_k], A_shared)
                T.copy(B[bx * block_rows, ko * block_k], B_shared)
                for i in T.Parallel(block_rows):
                    for j in T.unroll(block_k):
                        Acc[i] += T.cast(A_shared[i, j], accum_dtype)
                        Acc[i] += T.cast(B_shared[i, j], accum_dtype)
            T.copy(Acc, O[bx * block_rows])
        return O

    return kernel


def _build_gemm_boundary_minimal_consumer_kernel(
    grid_ctas: int,
    k: int,
    private_a: bool,
):
    """Minimal periodic work with the real GEMM accumulator and epilogue."""

    import tilelang
    import tilelang.language as T

    block_rows = 128
    block_k = 32
    a_rows = grid_ctas * block_rows if private_a else block_rows

    @tilelang.jit
    def kernel(
        A,
        B,
        grid_ctas: int,
        k: int,
        a_rows: int,
        block_rows: int,
        block_k: int,
        private_a: bool,
        num_stages: int,
        thread_num: int,
    ):
        dtype = T.float16
        accum_dtype = T.float32
        A: T.Tensor((a_rows, k), dtype)
        B: T.Tensor((grid_ctas * block_rows, k), dtype)
        O = T.empty((grid_ctas * block_rows, block_rows), dtype)
        S = T.empty((grid_ctas * block_rows,), dtype)

        with T.Kernel(grid_ctas, threads=thread_num) as bx:
            A_shared = T.alloc_shared((block_rows, block_k), dtype)
            B_shared = T.alloc_shared((block_rows, block_k), dtype)
            C_local = T.alloc_fragment((block_rows, block_rows), accum_dtype)
            Acc = T.alloc_fragment((block_rows,), accum_dtype)
            C_shared = T.alloc_shared((block_rows, block_rows), dtype)
            T.clear(C_local)
            T.clear(Acc)
            for ko in T.Pipelined(k // block_k, num_stages=num_stages):
                a_row = bx * block_rows if private_a else 0
                T.copy(A[a_row, ko * block_k], A_shared)
                T.copy(B[bx * block_rows, ko * block_k], B_shared)
                for i in T.Parallel(block_rows):
                    Acc[i] += T.cast(A_shared[i, 0], accum_dtype)
                    Acc[i] += T.cast(B_shared[i, 0], accum_dtype)
            T.copy(C_local, C_shared)
            T.copy(C_shared, O[bx * block_rows, 0])
            T.copy(Acc, S[bx * block_rows])
        return O, S

    return kernel


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--grid-ctas", type=int, default=132)
    parser.add_argument("--k-iterations", type=int, required=True)
    parser.add_argument("--num-stages", type=int, default=3)
    parser.add_argument("--threads", type=int, default=128)
    parser.add_argument("--stream-mode", choices=("mixed", "private"), default="mixed")
    parser.add_argument(
        "--consumer-mode",
        choices=(
            "minimal",
            "full_smem",
            "full_smem_minimal_boundary",
            "gemm_boundary_minimal",
        ),
        default="minimal",
    )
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
        args.k_iterations,
        args.num_stages,
        args.threads,
        args.warmup,
        args.iterations,
    ) <= 0:
        raise ValueError("all sizes and iteration counts must be positive")

    block_rows = 128
    block_k = 32
    k = args.k_iterations * block_k
    private_a = args.stream_mode == "private"
    a_rows = args.grid_ctas * block_rows if private_a else block_rows
    specialization = {
        "grid_ctas": args.grid_ctas,
        "k": k,
        "a_rows": a_rows,
        "block_rows": block_rows,
        "block_k": block_k,
        "private_a": private_a,
        "num_stages": args.num_stages,
        "thread_num": args.threads,
    }

    os.environ.setdefault("TILELANG_DISABLE_CACHE", "1")
    import tilelang
    import torch

    kernel_builder = {
        "minimal": _build_kernel,
        "full_smem": _build_full_consumer_kernel,
        "full_smem_minimal_boundary": _build_full_consumer_minimal_boundary_kernel,
        "gemm_boundary_minimal": _build_gemm_boundary_minimal_consumer_kernel,
    }[args.consumer_mode]
    kernel = kernel_builder(args.grid_ctas, k, private_a)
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

    # Uninitialized slabs have not been populated by a CUDA kernel.  More
    # importantly, no slab is reused: warmup and every captured launch receive
    # a distinct base address and therefore a distinct TMA descriptor.
    slab_count = args.warmup + args.iterations
    a = torch.empty((slab_count, a_rows, k), device="cuda", dtype=torch.float16)
    b = torch.empty(
        (slab_count, args.grid_ctas * block_rows, k),
        device="cuda",
        dtype=torch.float16,
    )

    result = None
    for index in range(args.warmup):
        result = compiled(a[index], b[index])
    torch.cuda.synchronize()

    torch.cuda.cudart().cudaProfilerStart()
    for index in range(args.warmup, slab_count):
        result = compiled(a[index], b[index])
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()

    assert result is not None
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    bytes_per_request = block_rows * block_k * 2
    private_requests = 2 if private_a else 1
    metadata = {
        "experiment": "tilelang_tma_stream_cupti",
        "timing_source": "external_cupti_activity",
        "stream_mode": args.stream_mode,
        "consumer_mode": args.consumer_mode,
        "consumer_smem_bytes_per_k_iteration": (
            2 * block_rows * 2
            if args.consumer_mode in ("minimal", "gemm_boundary_minimal")
            else 2 * bytes_per_request
        ),
        "consumer_flops_per_k_iteration": (
            2 * block_rows
            if args.consumer_mode in ("minimal", "gemm_boundary_minimal")
            else 2 * block_rows * block_k
        ),
        "grid_ctas": args.grid_ctas,
        "k_iterations_per_cta": args.k_iterations,
        "block_rows": block_rows,
        "block_k": block_k,
        "bytes_per_request": bytes_per_request,
        "requests_per_k_iteration": 2,
        "private_requests_per_k_iteration": private_requests,
        "bytes_per_k_iteration": 2 * bytes_per_request,
        "private_bytes_per_k_iteration": private_requests * bytes_per_request,
        "unique_private_bytes_per_launch": (
            args.grid_ctas * args.k_iterations * private_requests * bytes_per_request
        ),
        "semantic_threads": args.threads,
        "num_stages": args.num_stages,
        "warmup": args.warmup,
        "captured_iterations": args.iterations,
        "disjoint_slab_per_launch": True,
        "gpu_name": props.name,
        "sm_count": props.multi_processor_count,
        "target_arch": args.target_arch,
    }
    rendered = json.dumps(metadata, indent=2, sort_keys=True)
    if args.metadata_output is not None:
        args.metadata_output.parent.mkdir(parents=True, exist_ok=True)
        args.metadata_output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
