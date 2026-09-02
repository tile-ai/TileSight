"""Measure a TileLang WGMMA consumer macro-iteration with CUPTI timestamps.

The benchmark copies one A/B tile to shared memory before the measured serial
loop.  Each loop iteration executes one configurable ``T.gemm``, waits at the
generated WGMMA iteration boundary, and carries the FP32 accumulator forward.
A sweep over macro-iteration count therefore
separates boundary work (affine intercept) from dependent WGMMA phase latency
(affine slope).  CUDA events are intentionally not created.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def _build_kernel(
    grid_ctas: int,
    macro_iterations: int,
    block_m: int,
    block_n: int,
    block_k: int,
    operand_mode: str,
    transpose_a: bool,
    transpose_b: bool,
):
    import tilelang
    import tilelang.language as T

    @tilelang.jit
    def kernel(
        A,
        B,
        grid_ctas: int,
        macro_iterations: int,
        block_m: int,
        block_n: int,
        block_k: int,
        thread_num: int,
    ):
        a_rows = block_k if transpose_a else block_m
        a_cols = block_m if transpose_a else block_k
        b_rows_per_cta = block_n if transpose_b else block_k
        b_cols = block_k if transpose_b else block_n
        A: T.Tensor((a_rows, a_cols), T.float16)
        B: T.Tensor((grid_ctas * b_rows_per_cta, b_cols), T.float16)
        O = T.empty((grid_ctas * block_m, block_n), T.float16)

        with T.Kernel(grid_ctas, threads=thread_num) as bx:
            A_shared = T.alloc_shared((a_rows, a_cols), T.float16)
            B_shared = T.alloc_shared((b_rows_per_cta, b_cols), T.float16)
            A_fragment = T.alloc_fragment((a_rows, a_cols), T.float16)
            C_local = T.alloc_fragment((block_m, block_n), T.float32)
            C_shared = T.alloc_shared((block_m, block_n), T.float16)
            T.copy(A, A_shared)
            T.copy(B[bx * b_rows_per_cta, 0], B_shared)
            if operand_mode == "register_shared":
                T.copy(A_shared, A_fragment)
            T.clear(C_local)
            for _ in T.serial(macro_iterations):
                if operand_mode == "shared_shared":
                    T.gemm(
                        A_shared,
                        B_shared,
                        C_local,
                        transpose_A=transpose_a,
                        transpose_B=transpose_b,
                    )
                else:
                    T.gemm(
                        A_fragment,
                        B_shared,
                        C_local,
                        transpose_A=transpose_a,
                        transpose_B=transpose_b,
                    )
            T.copy(C_local, C_shared)
            T.copy(C_shared, O[bx * block_m, 0])
        return O

    return kernel


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--grid-ctas", type=int, default=132)
    parser.add_argument("--macro-iterations", type=int, required=True)
    parser.add_argument("--threads", type=int, default=128)
    parser.add_argument("--block-m", type=int, default=128)
    parser.add_argument("--block-n", type=int, default=128)
    parser.add_argument("--block-k", type=int, default=32)
    parser.add_argument(
        "--operand-mode",
        choices=("shared_shared", "register_shared"),
        default="shared_shared",
    )
    parser.add_argument("--transpose-a", action="store_true")
    parser.add_argument("--no-transpose-b", dest="transpose_b", action="store_false")
    parser.set_defaults(transpose_b=True)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--target-arch", default="sm_90a")
    parser.add_argument("--metadata-output", type=Path)
    parser.add_argument("--kernel-source-output", type=Path)
    parser.add_argument("--compile-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if (
        min(
            args.grid_ctas,
            args.macro_iterations,
            args.threads,
            args.warmup,
            args.iterations,
        )
        <= 0
    ):
        raise ValueError("all sizes and iteration counts must be positive")

    block_m, block_n, block_k = args.block_m, args.block_n, args.block_k
    specialization = {
        "grid_ctas": args.grid_ctas,
        "macro_iterations": args.macro_iterations,
        "block_m": block_m,
        "block_n": block_n,
        "block_k": block_k,
        "thread_num": args.threads,
    }
    os.environ.setdefault("TILELANG_DISABLE_CACHE", "1")
    import tilelang
    import torch

    kernel = _build_kernel(
        args.grid_ctas,
        args.macro_iterations,
        block_m,
        block_n,
        block_k,
        args.operand_mode,
        args.transpose_a,
        args.transpose_b,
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

    # The global copies are boundary work and disappear from the fitted slope.
    # Distinct slabs prevent a prior launch from initializing the next input.
    slab_count = args.warmup + args.iterations
    a_rows = block_k if args.transpose_a else block_m
    a_cols = block_m if args.transpose_a else block_k
    b_rows_per_cta = block_n if args.transpose_b else block_k
    b_cols = block_k if args.transpose_b else block_n
    a = torch.empty(
        (slab_count, a_rows, a_cols),
        device="cuda",
        dtype=torch.float16,
    )
    b = torch.empty(
        (slab_count, args.grid_ctas * b_rows_per_cta, b_cols),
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
    metadata = {
        "experiment": "tilelang_wgmma_chain_cupti",
        "timing_source": "external_cupti_activity",
        "grid_ctas": args.grid_ctas,
        "macro_iterations_per_cta": args.macro_iterations,
        "tile": [block_m, block_n, block_k],
        "instruction_shape": [64, block_n, 16],
        "instructions_per_macro_iteration": (block_m // 64) * (block_k // 16),
        "operand_mode": args.operand_mode,
        "transpose_a": args.transpose_a,
        "transpose_b": args.transpose_b,
        "input_dtype": "float16",
        "accumulator_dtype": "float32",
        "consumer_warpgroups_per_cta": 1,
        "wait_group": 0,
        "semantic_threads": args.threads,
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
