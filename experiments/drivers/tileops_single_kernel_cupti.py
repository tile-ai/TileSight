"""CUPTI timing for observed single-kernel TileOps cases.

``cudaProfilerStart/Stop`` only delimit an Nsight Systems capture.  Kernel
durations come from CUPTI activity records; this driver creates no CUDA event.
Every measured launch reads a different preallocated input slab.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--case",
        choices=("relu", "gelu", "add_broadcast", "sum"),
        required=True,
    )
    parser.add_argument("--rows", type=int, default=4096)
    parser.add_argument("--cols", type=int, default=1024)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--captures", type=int, default=20)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    if min(args.rows, args.cols, args.warmup, args.captures) <= 0:
        raise ValueError("shape, warmup and capture counts must be positive")

    import torch

    slab_count = args.warmup + args.captures
    values = torch.empty(
        (slab_count, args.rows, args.cols),
        dtype=torch.float16,
        device="cuda",
    )
    slabs = (values,)
    if args.case == "relu":
        from tileops.ops.elementwise.activations import ReluFwdOp

        op = ReluFwdOp(tune=False)
    elif args.case == "gelu":
        from tileops.ops.elementwise.activations import GeluFwdOp

        op = GeluFwdOp(approximate="none", tune=False)
    elif args.case == "add_broadcast":
        from tileops.ops.elementwise.arithmetic import AddFwdOp

        biases = torch.empty(
            (slab_count, args.cols),
            dtype=torch.float16,
            device="cuda",
        )
        slabs = (values, biases)
        op = AddFwdOp(tune=False)
    else:
        from tileops.ops.reduction.reduce import SumFwdOp

        op = SumFwdOp(dim=-1, keepdim=False, tune=False)

    result = None
    for index in range(args.warmup):
        result = op(*(slab[index] for slab in slabs))
    torch.cuda.synchronize()
    held = tuple(op.iter_kernels())
    if len(held) != 1:
        raise RuntimeError(
            f"expected one TileOps kernel after warmup, got {[type(item).__name__ for item in held]}"
        )

    torch.cuda.cudart().cudaProfilerStart()
    for index in range(args.warmup, slab_count):
        result = op(*(slab[index] for slab in slabs))
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()
    assert result is not None

    selected = held[0]
    device = torch.cuda.current_device()
    properties = torch.cuda.get_device_properties(device)
    payload = {
        "schema_version": "tileops-single-kernel-cupti/v1",
        "case": {
            "name": args.case,
            "input_shapes": [list(slab.shape[1:]) for slab in slabs],
            "dtype": "float16",
        },
        "selected_kernel": {
            "module": type(selected).__module__,
            "class": type(selected).__qualname__,
            "config": dict(selected.config),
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
