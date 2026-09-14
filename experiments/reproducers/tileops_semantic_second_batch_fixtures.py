"""Shared TileOps fixtures for the semantic-preservation gate; no profiling entry."""
from __future__ import annotations
import argparse
from typing import Any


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
