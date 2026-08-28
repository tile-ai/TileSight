"""Observe real single-kernel TileOps entries without adding model hotfixes.

The scanner starts at a public TileOps ``Op`` and records the exact
``Kernel.__call__`` boundary crossed by ``forward``.  It then gives that
kernel's TileLang builder to the adapter and serializes the resulting facts,
graph, coverage and diagnostics.  It deliberately does not discover kernels
from a CUDA trace or change adapter semantics based on the selected case.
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
        choices=("relu", "gelu", "add_broadcast", "sum"),
        required=True,
    )
    parser.add_argument("--rows", type=int, default=4096)
    parser.add_argument("--cols", type=int, default=1024)
    parser.add_argument("--dtype", choices=("float16", "bfloat16"), default="float16")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--gpu", default="h200")
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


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


def _summarize_report(report: Any) -> dict[str, Any]:
    from tilesight_for_tilelang.serialization import to_jsonable

    return {
        "stages": to_jsonable(report.stages),
        "census": to_jsonable(report.census),
        "plan": to_jsonable(report.plan),
        "outcome": to_jsonable(report.outcome),
    }


def main() -> int:
    args = _parse_args()

    import torch
    from tileops.kernels.kernel_base import Kernel
    from tilesight_for_tilelang import profile_tilelang_kernel

    torch.cuda.set_device(args.device)
    calls: list[Kernel] = []
    forward_builders: list[Any] = []
    original_call = Kernel.__call__
    reduction_impl = None
    original_reduce_factories: tuple[Any, Any] | None = None

    if args.case == "sum":
        from tileops.kernels.reduction import reduce as reduction_impl

        original_reduce_factories = (
            reduction_impl._simple_reduce_kernel,
            reduction_impl._simple_reduce_kernel_tiled,
        )

        def recording_simple(*factory_args: Any, **factory_kwargs: Any) -> Any:
            builder = original_reduce_factories[0](*factory_args, **factory_kwargs)
            forward_builders.append(builder)
            return builder

        def recording_tiled(*factory_args: Any, **factory_kwargs: Any) -> Any:
            builder = original_reduce_factories[1](*factory_args, **factory_kwargs)
            forward_builders.append(builder)
            return builder

        reduction_impl._simple_reduce_kernel = recording_simple
        reduction_impl._simple_reduce_kernel_tiled = recording_tiled

    op, inputs, kernel_id = _make_case(args, torch)

    def recording_call(self: Kernel, *call_args: Any, **call_kwargs: Any) -> Any:
        calls.append(self)
        return original_call(self, *call_args, **call_kwargs)

    Kernel.__call__ = recording_call
    try:
        output = op(*inputs)
        torch.cuda.synchronize(args.device)
    finally:
        Kernel.__call__ = original_call
        if reduction_impl is not None and original_reduce_factories is not None:
            reduction_impl._simple_reduce_kernel = original_reduce_factories[0]
            reduction_impl._simple_reduce_kernel_tiled = original_reduce_factories[1]

    if len(calls) != 1:
        raise RuntimeError(
            f"{type(op).__name__} crossed {len(calls)} TileOps Kernel boundaries: "
            f"{[type(item).__name__ for item in calls]}"
        )
    selected = calls[0]
    held = tuple(op.iter_kernels())
    if len(held) != 1 or held[0] is not selected:
        raise RuntimeError(
            "the exact kernel executed by forward is not the unique kernel "
            f"enumerated by the Op: {[type(item).__name__ for item in held]}"
        )
    builder = forward_builders[-1] if forward_builders else getattr(selected, "kernel", None)
    if builder is None or not callable(getattr(builder, "get_tir", None)):
        raise RuntimeError("selected single-kernel entry does not expose a TileLang get_tir builder")
    specialization = _specialization(selected, args.case)
    # Fail at the observation boundary if the builder/config pair is not
    # independently reproducible; the adapter must not infer missing JIT args.
    builder.get_tir(**specialization)

    args.artifact_dir.mkdir(parents=True, exist_ok=True)
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    report = profile_tilelang_kernel(
        builder,
        gpu=args.gpu,
        device=args.device,
        specialization=specialization,
        kernel_id=kernel_id,
        artifact_dir=str(args.artifact_dir),
        cache_dir=str(args.cache_dir),
    )

    outputs = output if isinstance(output, tuple) else (output,)
    result = {
        "schema_version": "tileops-single-kernel-scan/v1",
        "case": {
            "name": args.case,
            "op_class": f"{type(op).__module__}.{type(op).__qualname__}",
            "input_shapes": [list(item.shape) for item in inputs],
            "dtype": str(inputs[0].dtype),
        },
        "dispatch": {
            "kernel_call_count": len(calls),
            "selected_kernel_class": (
                f"{type(selected).__module__}.{type(selected).__qualname__}"
            ),
            "op_enumerates_exact_executed_kernel": held[0] is selected,
            "specialization": specialization,
            "runtime_builder_factory_calls": len(forward_builders),
            "selected_kernel_exposes_actual_builder": (
                builder is getattr(selected, "kernel", None)
            ),
        },
        "execution_smoke": {
            "output_shapes": [list(item.shape) for item in outputs],
            "output_dtypes": [str(item.dtype) for item in outputs],
            "finite": all(bool(torch.isfinite(item).all().item()) for item in outputs),
        },
        "adapter": _summarize_report(report),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
