"""CUPTI timing for the second real-operator TileOps scan batch.

``cudaProfilerStart/Stop`` delimit an Nsight Systems capture only.  Durations
come from CUPTI activity records; this driver creates no CUDA event.  Tensor
inputs use a distinct preallocated slab for every warmup and captured launch.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--case",
        choices=("rms_norm", "softmax", "conv2d_1x1", "dropout", "fft_c2c"),
        required=True,
    )
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--captures", type=int, default=20)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def _make_case(
    case: str, torch: Any, slab_count: int
) -> tuple[Any, tuple[Any, ...], dict[str, Any]]:
    if case == "rms_norm":
        from tileops.ops.norm.rms_norm import RMSNormFwdOp

        op = RMSNormFwdOp((4096,), eps=1.0e-6, tune=False)
        x = torch.empty((slab_count, 4096, 4096), dtype=torch.float16, device="cuda")
        weight = torch.empty((slab_count, 4096), dtype=torch.float16, device="cuda")
        return op, (x, weight), {"shape": [4096, 4096], "dtype": "float16"}
    if case == "softmax":
        from tileops.ops.reduction.softmax import SoftmaxFwdOp

        op = SoftmaxFwdOp(dim=-1, tune=False)
        x = torch.empty((slab_count, 4096, 1024), dtype=torch.float16, device="cuda")
        return op, (x,), {"shape": [4096, 1024], "dim": -1, "dtype": "float16"}
    if case == "conv2d_1x1":
        from tileops.ops.convolution import Conv2dFwdOp

        op = Conv2dFwdOp(stride=1, padding=0, dilation=1, groups=1, tune=False)
        x = torch.empty(
            (slab_count, 1, 128, 64, 64), dtype=torch.float16, device="cuda"
        )
        weight = torch.empty(
            (slab_count, 256, 128, 1, 1), dtype=torch.float16, device="cuda"
        )
        return op, (x, weight), {
            "input_shape": [1, 128, 64, 64],
            "weight_shape": [256, 128, 1, 1],
            "dtype": "float16",
        }
    if case == "dropout":
        from tileops.ops.dropout import DropoutFwdOp

        op = DropoutFwdOp(p=0.5, seed=123, training=True, tune=False)
        x = torch.empty((slab_count, 4096, 1024), dtype=torch.float16, device="cuda")
        return op, (x,), {"shape": [4096, 1024], "p": 0.5, "dtype": "float16"}

    from tileops.ops.fft import FFTC2CFwdOp

    op = FFTC2CFwdOp(tune=False)
    x = torch.empty((slab_count, 1024, 1024), dtype=torch.complex64, device="cuda")
    return op, (x,), {"shape": [1024, 1024], "dtype": "complex64"}


def main() -> int:
    args = _parse_args()
    if min(args.warmup, args.captures) <= 0:
        raise ValueError("warmup and capture counts must be positive")

    import torch

    slab_count = args.warmup + args.captures
    op, slabs, case_metadata = _make_case(args.case, torch, slab_count)
    result = None
    for index in range(args.warmup):
        result = op(*(slab[index] for slab in slabs))
    torch.cuda.synchronize()
    held = tuple(op.iter_kernels())
    if len(held) != 1:
        raise RuntimeError(
            f"expected one TileOps kernel after warmup, got "
            f"{[type(item).__name__ for item in held]}"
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
        "schema_version": "tileops-second-batch-cupti/v1",
        "case": {"name": args.case, **case_metadata},
        "selected_kernel": {
            "module": type(selected).__module__,
            "class": type(selected).__qualname__,
            "config": dict(selected.config),
        },
        "capture": {
            "timing_source": "external_cupti_activity",
            "warmup": args.warmup,
            "captured_op_calls": args.captures,
            "disjoint_tensor_input_slab_per_call": True,
            "cuda_events_used": False,
            "note": (
                "FFT op preparation may emit non-TileOps CUDA kernels; identify the "
                "recorded TileOps kernel by CUPTI kernel name."
                if args.case == "fft_c2c"
                else None
            ),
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
