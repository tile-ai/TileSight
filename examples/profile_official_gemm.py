"""Run the first TileLang -> KernelPlan -> TileSight GEMM vertical slice."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def _bootstrap_paths(args: argparse.Namespace) -> None:
    for value in (args.tilelang_python_path, args.tilesight_python_path):
        if value:
            sys.path.insert(0, str(Path(value).resolve()))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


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
    parser.add_argument("--tilelang-python-path", default=os.getenv("TILELANG_PYTHON_PATH"))
    parser.add_argument("--tilesight-python-path", default=os.getenv("TILESIGHT_PYTHON_PATH"))
    parser.add_argument("--tilesight-arch", default="h200")
    parser.add_argument("--target-arch", default="sm_90a")
    parser.add_argument("--calibration", default="microbench")
    parser.add_argument("--m", type=int, default=1024)
    parser.add_argument("--n", type=int, default=1024)
    parser.add_argument("--k", type=int, default=1024)
    parser.add_argument("--block-m", type=int, default=128)
    parser.add_argument("--block-n", type=int, default=128)
    parser.add_argument("--block-k", type=int, default=32)
    parser.add_argument("--num-stages", type=int, default=3)
    parser.add_argument("--threads", type=int, default=128)
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--benchmark-backend", default="cupti", choices=("event", "cupti", "cudagraph"))
    parser.add_argument(
        "--benchmark-repeats",
        type=int,
        default=0,
        help="Override TileLang's automatic repeat count; 0 keeps automatic sizing",
    )
    parser.add_argument(
        "--kernel-source-output",
        type=Path,
        help="Write the lowered device CUDA source when --benchmark is enabled",
    )
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    _bootstrap_paths(args)
    from tilesight_for_tilelang import profile_tilelang_kernel
    from tilesight_for_tilelang.serialization import to_jsonable

    specialization = {
        "block_M": args.block_m,
        "block_N": args.block_n,
        "block_K": args.block_k,
        "num_stages": args.num_stages,
        "thread_num": args.threads,
        "enable_rasteration": True,
    }
    if args.benchmark:
        # This validation runner wants deterministic ownership of JIT objects.
        # TileLang's global cache otherwise retains feature-suffixed CUDA Target
        # objects until interpreter shutdown in TileLang 0.1.12.
        os.environ.setdefault("TILELANG_DISABLE_CACHE", "1")
    kernel = _build_kernel(args.m, args.n, args.k)
    snapshot, census, plan, outcome = profile_tilelang_kernel(
        kernel,
        specialization=specialization,
        kernel_id=f"official_gemm_m{args.m}_n{args.n}_k{args.k}",
        target_arch=args.target_arch,
        tilesight_arch=args.tilesight_arch,
        calibration=args.calibration,
        source_ref="examples/profile_official_gemm.py",
    )
    report = {
        "census": to_jsonable(census),
        "kernel_plan": to_jsonable(plan),
        "profile_outcome": to_jsonable(outcome),
    }

    if args.benchmark:
        import tilelang
        import torch

        compiled = tilelang.compile(
            snapshot.prim_func,
            target={"kind": "cuda", "arch": args.target_arch},
        )
        if args.kernel_source_output:
            args.kernel_source_output.parent.mkdir(parents=True, exist_ok=True)
            compiled.export_sources(kernel_path=str(args.kernel_source_output))
        a = torch.randn((args.m, args.k), device="cuda", dtype=torch.float16)
        b = torch.randn((args.n, args.k), device="cuda", dtype=torch.float16)
        actual = compiled(a, b)
        expected = a @ b.T
        torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2)
        profiler = compiled.get_profiler()
        latency_ms = profiler.do_bench(
            input_tensors=[a, b],
            backend=args.benchmark_backend,
            n_repeat=args.benchmark_repeats,
        )
        predicted_seconds = (outcome.metrics or {}).get("total_latency")
        report["benchmark"] = {
            "backend": args.benchmark_backend,
            "latency_ms": latency_ms,
            "correctness": "pass",
            "predicted_latency_ms": (
                predicted_seconds * 1000 if predicted_seconds is not None else None
            ),
            "relative_error": (
                (predicted_seconds * 1000 - latency_ms) / latency_ms
                if predicted_seconds is not None and latency_ms
                else None
            ),
        }

    text = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)

    # TileLang 0.1.12's WGMMA semantic query leaves an FFI object that can
    # access-violate during standalone interpreter shutdown (after all output
    # has been safely written). Keep this workaround confined to the example;
    # exceptions before this point still propagate with a non-zero exit.
    if any(getattr(item, "mma_type", None) == "wgmma" for item in plan.operations):
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)


if __name__ == "__main__":
    main()
