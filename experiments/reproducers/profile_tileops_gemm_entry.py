"""Validate the TileOps GEMM dispatch boundary before broad corpus scanning.

The experiment deliberately starts at ``GemmFwdOp``.  It records calls at
TileOps' ``Kernel.__call__`` boundary, verifies that GEMM dispatches exactly one
TileOps kernel, and passes that exact kernel's TileLang builder/config to the
public adapter API.

PyTorch CUDA work is not discovered from a profiler trace and therefore cannot
be mistaken for the TileOps kernel under analysis.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--m", type=int, default=128)
    parser.add_argument("--n", type=int, default=16896)
    parser.add_argument("--k", type=int, default=8192)
    parser.add_argument("--dtype", choices=("float16", "bfloat16"), default="float16")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--gpu", default="h200")
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def _report_summary(report: Any) -> dict[str, Any]:
    from tilesight_for_tilelang.serialization import to_jsonable

    if report.plan is None or report.outcome is None:
        raise RuntimeError(f"adapter returned no plan/outcome: {report.stages!r}")
    plan = report.plan.semantic
    outcome = report.outcome
    return {
        "status": outcome.status,
        "model_semantics": outcome.model_semantics,
        "physical_attainability_validated": outcome.physical_attainability_validated,
        "estimates": [
            {
                "scope": estimate.scope,
                "order_policy": estimate.order_policy,
                "value_s": estimate.value_s,
            }
            for estimate in outcome.estimates
        ],
        "order_envelopes": to_jsonable(outcome.order_envelopes),
        "semantic": {
            "grid": list(plan.launch.grid),
            "block": list(plan.launch.block),
            "operation_count": len(plan.operations),
            "decoded_components": plan.coverage.decoded_components,
            "total_components": plan.coverage.total_components,
            "semantic_complete": plan.coverage.semantic_complete,
            "opaque_components": plan.coverage.opaque_components,
            "unknown_op_names": list(plan.coverage.unknown_op_names),
            "operations": [to_jsonable(item) for item in plan.operations],
        },
        "census": (
            None
            if report.census is None
            else {
                "call_op_counts": report.census.call_op_counts,
                "annotation_key_counts": report.census.annotation_key_counts,
                "memory_scope_counts": report.census.memory_scope_counts,
            }
        ),
        "diagnostics": {
            "plan": to_jsonable(report.plan.diagnostics),
            "outcome": to_jsonable(outcome.diagnostics),
        },
        "lowering": report.lowering_summary,
        "stages": [
            {
                "stage": stage.stage,
                "status": stage.status,
            }
            for stage in report.stages
        ],
    }


def main() -> int:
    args = _parse_args()

    import torch
    from tileops.kernels.gemm import dense as dense_gemm
    from tileops.kernels.kernel_base import Kernel
    from tileops.ops.gemm.gemm import GemmFwdOp
    from tileops.trace import trace

    from tilesight_for_tilelang import profile_tilelang_kernel

    torch.cuda.set_device(args.device)
    dtype = getattr(torch, args.dtype)
    a = torch.randn((args.m, args.k), dtype=dtype, device=f"cuda:{args.device}")
    b = torch.randn((args.n, args.k), dtype=dtype, device=f"cuda:{args.device}")
    op = GemmFwdOp(trans_a=False, trans_b=True, tune=False)

    calls: list[Kernel] = []
    forward_builders: list[Any] = []
    original_call = Kernel.__call__
    original_gemm_factory = dense_gemm._gemm_kernel

    def recording_call(self: Kernel, *call_args: Any, **call_kwargs: Any) -> Any:
        calls.append(self)
        return original_call(self, *call_args, **call_kwargs)

    def recording_gemm_factory(*factory_args: Any, **factory_kwargs: Any) -> Any:
        builder = original_gemm_factory(*factory_args, **factory_kwargs)
        forward_builders.append(builder)
        return builder

    Kernel.__call__ = recording_call
    dense_gemm._gemm_kernel = recording_gemm_factory
    try:
        output = op(a, b)
        torch.cuda.synchronize(args.device)
    finally:
        Kernel.__call__ = original_call
        dense_gemm._gemm_kernel = original_gemm_factory

    if len(calls) != 1:
        raise RuntimeError(
            "GemmFwdOp did not cross exactly one TileOps Kernel boundary: "
            f"observed {[type(item).__name__ for item in calls]}"
        )
    selected = calls[0]
    if selected is not op.kernel:
        raise RuntimeError("the Kernel executed by forward is not the kernel exposed by GemmFwdOp")
    if not isinstance(selected, dense_gemm.GemmKernel):
        raise RuntimeError(f"expected GemmKernel dispatch, got {type(selected).__name__}")
    if len(forward_builders) != 2:
        raise RuntimeError(
            "the first GemmFwdOp call should request one stored builder during lazy "
            "Kernel construction and one execution builder in GemmKernel.forward: "
            f"observed {len(forward_builders)} requests"
        )
    if forward_builders[0] is not selected.kernel:
        raise RuntimeError("the lazy-construction builder is not the selected Kernel's builder")
    forward_builder = forward_builders[-1]

    specialization = dict(selected.config)
    import tvm

    stored_tir = selected.kernel.get_tir(**specialization)
    forward_tir = forward_builder.get_tir(**specialization)
    builder_tir_structural_equal = bool(tvm.ir.structural_equal(stored_tir, forward_tir))
    if not builder_tir_structural_equal:
        raise RuntimeError("stored and actual-forward builders produce different semantic TIR")
    args.artifact_dir.mkdir(parents=True, exist_ok=True)
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    report = profile_tilelang_kernel(
        forward_builder,
        gpu=args.gpu,
        device=args.device,
        specialization=specialization,
        kernel_id="tileops.GemmFwdOp.GemmKernel",
        artifact_dir=str(args.artifact_dir),
        cache_dir=str(args.cache_dir),
    )

    result = {
        "schema_version": "tileops-gemm-entry/v1",
        "case": {
            "op_class": f"{type(op).__module__}.{type(op).__qualname__}",
            "input_shapes": [list(a.shape), list(b.shape)],
            "dtype": str(dtype),
            "layout": "NT",
        },
        "dispatch": {
            "kernel_call_count": len(calls),
            "selected_kernel_class": (
                f"{type(selected).__module__}.{type(selected).__qualname__}"
            ),
            "op_kernel_identity_verified": selected is op.kernel,
            "actual_forward_builder_captured": True,
            "gemm_factory_request_count": len(forward_builders),
            "stored_builder_is_forward_builder": forward_builder is selected.kernel,
            "stored_and_forward_tir_structural_equal": builder_tir_structural_equal,
            "trace_enabled": trace.enabled,
            "jit_builder_name": getattr(forward_builder, "__name__", type(forward_builder).__name__),
            "specialization": specialization,
        },
        "execution_smoke": {
            "output_shape": list(output.shape),
            "output_dtype": str(output.dtype),
            "finite": bool(torch.isfinite(output).all().item()),
        },
        "adapter": _report_summary(report),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
