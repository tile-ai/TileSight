"""CUPTI timing for the concrete GEMM selected by TileOps ``GemmFwdOp``.

``cudaProfilerStart/Stop`` delimit the Nsight Systems capture only.  Durations
must be read from CUPTI activity records in the resulting ``.nsys-rep``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--m", type=int, default=128)
    parser.add_argument("--n", type=int, default=16896)
    parser.add_argument("--k", type=int, default=8192)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--captures", type=int, default=20)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    if min(args.m, args.n, args.k, args.warmup, args.captures) <= 0:
        raise ValueError("shape, warmup and capture counts must be positive")

    import torch

    from tileops.kernels.gemm.dense import GemmKernel
    from tileops.ops.gemm.gemm import GemmFwdOp

    dtype = torch.float16
    slab_count = args.warmup + args.captures
    a = torch.empty((slab_count, args.m, args.k), dtype=dtype, device="cuda")
    b = torch.empty((slab_count, args.n, args.k), dtype=dtype, device="cuda")
    op = GemmFwdOp(trans_a=False, trans_b=True, tune=False)

    result = None
    for index in range(args.warmup):
        result = op(a[index], b[index])
    torch.cuda.synchronize()
    if not isinstance(op.kernel, GemmKernel):
        raise RuntimeError(f"expected GemmKernel, selected {type(op.kernel).__name__}")

    torch.cuda.cudart().cudaProfilerStart()
    for index in range(args.warmup, slab_count):
        result = op(a[index], b[index])
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()
    assert result is not None

    device = torch.cuda.current_device()
    properties = torch.cuda.get_device_properties(device)
    payload = {
        "schema_version": "tileops-gemm-cupti/v1",
        "case": {
            "m": args.m,
            "n": args.n,
            "k": args.k,
            "layout": "NT",
            "dtype": "float16",
        },
        "selected_kernel": {
            "module": type(op.kernel).__module__,
            "class": type(op.kernel).__qualname__,
            "config": dict(op.kernel.config),
        },
        "capture": {
            "timing_source": "external_cupti_activity",
            "warmup": args.warmup,
            "captured_launches": args.captures,
            "disjoint_input_slab_per_launch": True,
            "cuda_events_used": False,
        },
        "device": {
            "logical_index": device,
            "name": properties.name,
            "sm_count": properties.multi_processor_count,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
