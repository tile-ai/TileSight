"""Launch repeated PyTorch FP16 GEMMs for external CUPTI collection.

This driver intentionally contains no CUDA event timing.  Nsight Systems (or
another CUPTI activity consumer) is expected to provide kernel timestamps.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--m", type=int, required=True)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--k", type=int, required=True)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--metadata-output", type=Path)
    args = parser.parse_args()

    a = torch.randn((args.m, args.k), device="cuda", dtype=torch.float16)
    # Store B as N x K to match the TileLang test's RCR contract.
    b = torch.randn((args.n, args.k), device="cuda", dtype=torch.float16)

    result = None
    for _ in range(args.warmup):
        result = torch.mm(a, b.T)
    torch.cuda.synchronize()

    torch.cuda.cudart().cudaProfilerStart()
    for _ in range(args.iterations):
        result = torch.mm(a, b.T)
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()

    # Keep the result observable without triggering a device-to-host copy.
    assert result is not None and result.shape == (args.m, args.n)
    properties = torch.cuda.get_device_properties(torch.cuda.current_device())
    metadata = {
        "experiment": "fp16_gemm_workload_calibration",
        "timing_source": "external_cupti_activity",
        "shape": [args.m, args.n, args.k],
        "flops_per_launch": 2 * args.m * args.n * args.k,
        "warmup": args.warmup,
        "captured_iterations": args.iterations,
        "gpu_name": properties.name,
        "sm_count": properties.multi_processor_count,
    }
    if args.metadata_output is not None:
        args.metadata_output.parent.mkdir(parents=True, exist_ok=True)
        args.metadata_output.write_text(
            json.dumps(metadata, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    print(
        f"launched {args.iterations} FP16 GEMMs for external CUPTI collection: "
        f"M={args.m}, N={args.n}, K={args.k}"
    )


if __name__ == "__main__":
    main()
