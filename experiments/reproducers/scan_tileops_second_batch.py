"""Observe the second batch of real single-kernel TileOps entries.

Cases cover normalization, softmax, convolution, RNG and FFT.  The exact
TileOps ``Kernel.__call__`` boundary is recorded independently of any PyTorch
CUDA preparation performed by an Op.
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
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--gpu", default="h200")
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def _make_case(case: str, torch: Any, device: str) -> tuple[Any, tuple[Any, ...], str]:
    if case == "rms_norm":
        from tileops.ops.norm.rms_norm import RMSNormFwdOp

        op = RMSNormFwdOp((4096,), eps=1.0e-6, tune=False)
        x = torch.randn((4096, 4096), dtype=torch.float16, device=device)
        weight = torch.randn((4096,), dtype=torch.float16, device=device)
        return op, (x, weight), "tileops.RMSNormFwdOp.RMSNormKernel"
    if case == "softmax":
        from tileops.ops.reduction.softmax import SoftmaxFwdOp

        op = SoftmaxFwdOp(dim=-1, tune=False)
        x = torch.randn((4096, 1024), dtype=torch.float16, device=device)
        return op, (x,), "tileops.SoftmaxFwdOp.SoftmaxKernel"
    if case == "conv2d_1x1":
        from tileops.ops.convolution import Conv2dFwdOp

        op = Conv2dFwdOp(stride=1, padding=0, dilation=1, groups=1, tune=False)
        x = torch.randn((1, 128, 64, 64), dtype=torch.float16, device=device)
        weight = torch.randn((256, 128, 1, 1), dtype=torch.float16, device=device)
        return op, (x, weight), "tileops.Conv2dFwdOp.Conv2d1x1Kernel"
    if case == "dropout":
        from tileops.ops.dropout import DropoutOp

        op = DropoutOp(p=0.5, seed=123, training=True, tune=False)
        x = torch.randn((4096, 1024), dtype=torch.float16, device=device)
        return op, (x,), "tileops.DropoutOp.DropoutKernel"

    from tileops.ops.fft import FFTC2COp

    op = FFTC2COp(tune=False)
    x = torch.randn((1024, 1024), dtype=torch.complex64, device=device)
    return op, (x,), "tileops.FFTC2COp.FFTC2CKernel"


def _specialization(selected: Any, case: str) -> dict[str, Any]:
    config = dict(selected.config)
    if case in {"rms_norm", "softmax"}:
        return {"block_m": config["block_m"], "threads": config["threads"]}
    if case == "conv2d_1x1":
        return {
            "block_m": config["block_m"],
            "block_n": config["block_n"],
            "block_k": config["block_k"],
            "num_stages": config["num_stages"],
            "threads": config["threads"],
            "enable_rasterization": config["enable_rasterization"],
        }
    if case == "dropout":
        return {
            "threads_arg": config["threads"],
            "npt_arg": config["num_per_thread"],
        }
    return {"block_size": config["block_size"], "threads": config["threads"]}


def main() -> int:
    args = _parse_args()
    import torch
    from tileops.kernels.kernel_base import Kernel

    from tilesight_for_tilelang import profile_tilelang_kernel
    from tilesight_for_tilelang.api import analyze_primfunc
    from tilesight_for_tilelang.serialization import to_jsonable

    torch.cuda.set_device(args.device)
    op, inputs, kernel_id = _make_case(args.case, torch, f"cuda:{args.device}")
    calls: list[Kernel] = []
    original_call = Kernel.__call__

    def recording_call(self: Kernel, *call_args: Any, **call_kwargs: Any) -> Any:
        calls.append(self)
        return original_call(self, *call_args, **call_kwargs)

    Kernel.__call__ = recording_call
    try:
        output = op(*inputs)
        torch.cuda.synchronize(args.device)
    finally:
        Kernel.__call__ = original_call

    if len(calls) != 1:
        raise RuntimeError(
            f"{type(op).__name__} crossed {len(calls)} TileOps Kernel boundaries: "
            f"{[type(item).__name__ for item in calls]}"
        )
    selected = calls[0]
    held = tuple(op.iter_kernels())
    if len(held) != 1 or held[0] is not selected:
        raise RuntimeError(
            "the Op does not enumerate exactly the kernel executed by forward: "
            f"{[type(item).__name__ for item in held]}"
        )
    builder = getattr(selected, "kernel", None)
    if builder is None or not callable(getattr(builder, "get_tir", None)):
        raise RuntimeError("the selected kernel does not expose its actual TileLang builder")
    specialization = _specialization(selected, args.case)
    prim_func = builder.get_tir(**specialization)

    args.artifact_dir.mkdir(parents=True, exist_ok=True)
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    report = None
    adapter_exception = None
    try:
        report = profile_tilelang_kernel(
            builder,
            gpu=args.gpu,
            device=args.device,
            specialization=specialization,
            kernel_id=kernel_id,
            artifact_dir=str(args.artifact_dir),
            cache_dir=str(args.cache_dir),
        )
    except Exception as exc:  # noqa: BLE001 -- observation boundary records failures
        # This is an observation harness, not a production recovery path.  Keep
        # already-available semantic evidence auditable when a later adapter
        # boundary unexpectedly raises instead of returning an incomplete report.
        _snapshot, census, semantic = analyze_primfunc(
            prim_func,
            kernel_id=kernel_id,
            target_arch="sm_90a",
            specialization=specialization,
        )
        adapter_exception = {
            "type": f"{type(exc).__module__}.{type(exc).__qualname__}",
            "message": str(exc),
            "boundary_observed_by_harness": "profile_tilelang_kernel",
        }
    outputs = output if isinstance(output, tuple) else (output,)
    result = {
        "schema_version": "tileops-second-batch-scan/v1",
        "case": {
            "name": args.case,
            "op_class": f"{type(op).__module__}.{type(op).__qualname__}",
            "input_shapes": [list(item.shape) for item in inputs],
            "input_dtypes": [str(item.dtype) for item in inputs],
            "known_non_tileops_cuda_preparation": args.case == "fft_c2c",
        },
        "dispatch": {
            "kernel_call_count": len(calls),
            "selected_kernel_class": f"{type(selected).__module__}.{type(selected).__qualname__}",
            "op_enumerates_exact_executed_kernel": held[0] is selected,
            "specialization": specialization,
        },
        "execution_smoke": {
            "output_shapes": [list(item.shape) for item in outputs],
            "output_dtypes": [str(item.dtype) for item in outputs],
            "finite": all(bool(torch.isfinite(item).all().item()) for item in outputs),
        },
        "adapter": (
            {
                "stages": to_jsonable(report.stages),
                "census": to_jsonable(report.census),
                "plan": to_jsonable(report.plan),
                "outcome": to_jsonable(report.outcome),
            }
            if report is not None
            else {
                "exception": adapter_exception,
                "stages": [],
                "census": to_jsonable(census),
                "semantic": to_jsonable(semantic),
                "plan": None,
                "outcome": None,
            }
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
