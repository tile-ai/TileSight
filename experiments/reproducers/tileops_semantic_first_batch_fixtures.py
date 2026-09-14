"""Shared TileOps fixtures for the semantic-preservation gate; no profiling entry."""
from __future__ import annotations
import argparse
from typing import Any


def _make_case(args: argparse.Namespace, torch: Any) -> tuple[Any, tuple[Any, ...], str]:
    dtype = getattr(torch, args.dtype)
    device = f"cuda:{args.device}"
    if args.case == "relu":
        from tileops.ops.elementwise.activations import ReluFwdOp

        op = ReluFwdOp(tune=False)
        value = torch.randn((args.rows, args.cols), dtype=dtype, device=device)
        return op, (value,), "tileops.ReluFwdOp.ReluFwdKernel"
    if args.case == "gelu":
        from tileops.ops.elementwise.activations import GeluFwdOp

        op = GeluFwdOp(approximate="none", tune=False)
        value = torch.randn((args.rows, args.cols), dtype=dtype, device=device)
        return op, (value,), "tileops.GeluFwdOp.GeluFwdKernel"
    if args.case == "add_broadcast":
        from tileops.ops.elementwise.arithmetic import AddFwdOp

        op = AddFwdOp(tune=False)
        value = torch.randn((args.rows, args.cols), dtype=dtype, device=device)
        bias = torch.randn((args.cols,), dtype=dtype, device=device)
        return op, (value, bias), "tileops.AddFwdOp.AddFwdKernel"

    from tileops.ops.reduction.reduce import SumFwdOp

    op = SumFwdOp(dim=-1, keepdim=False, tune=False)
    value = torch.randn((args.rows, args.cols), dtype=dtype, device=device)
    return op, (value,), "tileops.SumFwdOp.ReduceKernel"


def _specialization(selected: Any, case: str) -> dict[str, Any]:
    config = dict(selected.config)
    if case == "add_broadcast":
        if selected.strategy == "direct":
            return {"threads": config["threads"]}
        return {
            "threads": config["threads"],
            "num_per_thread": config["num_per_thread"],
        }
    if case in {"relu", "gelu"}:
        if selected.strategy == "direct":
            return {"threads_arg": config["threads"]}
        return {
            "threads_arg": config["threads"],
            "npt_arg": config["num_per_thread"],
        }
    return {"block_m": config["block_m"], "threads": config["threads"]}
