"""Measure the device-side CTA wave boundary with CUPTI activity timestamps.

The kernel performs one observable store per CTA.  Static shared-memory demand
is varied to request a residency ceiling without adding a workload-sized loop.
No CUDA event is created; ``cudaProfilerStart/Stop`` only delimit the external
CUPTI capture range.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

H200_SMEM_BYTES_PER_SM = 227_328
SMEM_RESERVE_BYTES = 1_024


def _shared_bytes_for_residency(residency: int) -> int:
    if residency <= 0:
        raise ValueError("residency must be positive")
    available = H200_SMEM_BYTES_PER_SM - SMEM_RESERVE_BYTES
    return max(256, (available // residency) // 256 * 256)


def _build_kernel(*, grid_ctas: int, threads: int, shared_bytes: int):
    import tilelang
    import tilelang.language as T

    @tilelang.jit(out_idx=[0])
    def kernel(grid_arg: int, threads_arg: int, shared_bytes_arg: int):
        @T.prim_func
        def main(output: T.Tensor((grid_arg,), T.int32)):
            with T.Kernel(grid_arg, threads=threads_arg) as bx:
                scratch = T.alloc_shared((shared_bytes_arg,), T.uint8)
                tx = T.get_thread_binding(0)
                if tx == 0:
                    scratch[0] = T.cast(bx & 255, T.uint8)
                    output[bx] = T.cast(scratch[0], T.int32) + bx

        return main

    return kernel


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--grid-ctas", type=int, required=True)
    parser.add_argument("--threads", type=int, required=True)
    parser.add_argument("--requested-resident-ctas-per-sm", type=int, required=True)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--target-arch", default="sm_90a")
    parser.add_argument("--metadata-output", type=Path, required=True)
    parser.add_argument("--kernel-source-output", type=Path)
    parser.add_argument("--compile-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    arguments = _arguments()
    if min(
        arguments.grid_ctas,
        arguments.threads,
        arguments.requested_resident_ctas_per_sm,
        arguments.warmup,
        arguments.iterations,
    ) <= 0:
        raise ValueError("all integer parameters must be positive")
    if arguments.threads not in {32, 64, 128, 256}:
        raise ValueError("threads must be one of 32, 64, 128, 256")
    if arguments.requested_resident_ctas_per_sm not in {1, 2, 4, 8}:
        raise ValueError("requested residency must be one of 1, 2, 4, 8")

    os.environ.setdefault("TILELANG_DISABLE_CACHE", "1")
    import tilelang
    import torch

    shared_bytes = _shared_bytes_for_residency(
        arguments.requested_resident_ctas_per_sm
    )
    builder = _build_kernel(
        grid_ctas=arguments.grid_ctas,
        threads=arguments.threads,
        shared_bytes=shared_bytes,
    )
    specialization = {
        "grid_arg": arguments.grid_ctas,
        "threads_arg": arguments.threads,
        "shared_bytes_arg": shared_bytes,
    }
    prim_func = builder.get_tir(**specialization)
    compiled = tilelang.compile(
        prim_func,
        target={"kind": "cuda", "arch": arguments.target_arch},
    )
    source_hash = None
    if arguments.kernel_source_output is not None:
        arguments.kernel_source_output.parent.mkdir(parents=True, exist_ok=True)
        compiled.export_sources(kernel_path=str(arguments.kernel_source_output))
        source_hash = hashlib.sha256(
            arguments.kernel_source_output.read_bytes()
        ).hexdigest()
    if arguments.compile_only:
        print(json.dumps({"compile_only": True, "source_sha256": source_hash}))
        return

    outputs = [
        torch.empty(arguments.grid_ctas, device="cuda", dtype=torch.int32)
        for _ in range(arguments.warmup + arguments.iterations)
    ]
    for index in range(arguments.warmup):
        compiled(outputs[index])
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    for index in range(arguments.warmup, len(outputs)):
        compiled(outputs[index])
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()

    properties = torch.cuda.get_device_properties(torch.cuda.current_device())
    metadata = {
        "schema_version": "h200-device-wave-boundary-cupti/v1",
        "experiment": "device_wave_boundary",
        "timing_source": "external CUPTI activity",
        "grid_ctas": arguments.grid_ctas,
        "threads_per_cta": arguments.threads,
        "requested_resident_ctas_per_sm": (
            arguments.requested_resident_ctas_per_sm
        ),
        "static_shared_bytes_per_cta": shared_bytes,
        "warmup_launches": arguments.warmup,
        "captured_launches": arguments.iterations,
        "disjoint_output_per_launch": True,
        "gpu_name": properties.name,
        "sm_count": properties.multi_processor_count,
        "target_arch": arguments.target_arch,
        "generated_source_sha256": source_hash,
        "uses_cuda_event": False,
    }
    arguments.metadata_output.parent.mkdir(parents=True, exist_ok=True)
    arguments.metadata_output.write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(metadata, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
