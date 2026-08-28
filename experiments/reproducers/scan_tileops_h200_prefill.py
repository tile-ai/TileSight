"""Observe TileOps' real single-kernel H200 square-causal prefill entry."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--heads", type=int, default=32)
    parser.add_argument("--heads-kv", type=int, default=32)
    parser.add_argument("--sequence", type=int, default=2048)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--gpu", default="h200")
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    import torch
    from tileops.kernels.attention import GQAFwdWsPersistentCausalKernel
    from tileops.kernels.kernel_base import Kernel
    from tileops.ops.attention.gqa import GroupedQueryAttentionPrefillFwdOp
    from tileops.ops.attention.selection import PACKED_PREFILL_KEYS
    from tilesight_for_tilelang import profile_tilelang_kernel
    from tilesight_for_tilelang.serialization import to_jsonable

    torch.cuda.set_device(args.device)
    dtype = torch.float16
    op = GroupedQueryAttentionPrefillFwdOp(
        batch=args.batch,
        heads=args.heads,
        heads_kv=args.heads_kv,
        dim=args.head_dim,
        max_seqlen_q=args.sequence,
        max_seqlen_kv=args.sequence,
        is_causal=True,
        dtype=dtype,
        backend="dense",
        validate_uniform_cu_seqlens=False,
        softcap=None,
        tune=False,
    )
    call = op.attention_call(is_fp8=False, is_uniform=True)
    selected_key = op.select_kernel_key(PACKED_PREFILL_KEYS, call)

    shape_q = (args.batch * args.sequence, args.heads, args.head_dim)
    shape_kv = (args.batch * args.sequence, args.heads_kv, args.head_dim)
    device = f"cuda:{args.device}"
    q = torch.empty(shape_q, device=device, dtype=dtype)
    k = torch.empty(shape_kv, device=device, dtype=dtype)
    v = torch.empty(shape_kv, device=device, dtype=dtype)
    cu_seqlens = torch.arange(args.batch + 1, device=device, dtype=torch.int32) * args.sequence
    scales = torch.ones((args.batch, args.heads_kv), device=device, dtype=torch.float32)

    calls: list[Kernel] = []
    original_call = Kernel.__call__

    def recording_call(self: Kernel, *call_args: Any, **call_kwargs: Any) -> Any:
        calls.append(self)
        return original_call(self, *call_args, **call_kwargs)

    Kernel.__call__ = recording_call
    try:
        output = op(q, k, v, cu_seqlens, cu_seqlens, scales, scales, scales)
        torch.cuda.synchronize(args.device)
    finally:
        Kernel.__call__ = original_call

    if len(calls) != 1:
        raise RuntimeError(
            "prefill forward did not execute exactly one TileOps kernel: "
            f"{[type(item).__name__ for item in calls]}"
        )
    selected = calls[0]
    held = tuple(op.iter_kernels())
    if not isinstance(selected, GQAFwdWsPersistentCausalKernel):
        raise RuntimeError(f"unexpected H200 prefill selection: {type(selected).__name__}")
    if len(held) != 1 or held[0] is not selected:
        raise RuntimeError(
            "the prefill Op does not enumerate exactly the kernel executed by forward: "
            f"{[type(item).__name__ for item in held]}"
        )
    specialization = {
        "block_m": selected.config["block_m"],
        "block_n": selected.config["block_n"],
    }
    selected.kernel.get_tir(**specialization)

    args.artifact_dir.mkdir(parents=True, exist_ok=True)
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    report = profile_tilelang_kernel(
        selected.kernel,
        gpu=args.gpu,
        device=args.device,
        specialization=specialization,
        kernel_id="tileops.GroupedQueryAttentionPrefillFwdOp.GQAFwdWsPersistentCausalKernel",
        artifact_dir=str(args.artifact_dir),
        cache_dir=str(args.cache_dir),
    )
    result = {
        "schema_version": "tileops-h200-prefill-scan/v1",
        "case": {
            "batch": args.batch,
            "heads": args.heads,
            "heads_kv": args.heads_kv,
            "sequence": args.sequence,
            "head_dim": args.head_dim,
            "causal": True,
            "dtype": str(dtype),
        },
        "dispatch": {
            "kernel_call_count": len(calls),
            "selected_key": selected_key,
            "selected_kernel_class": f"{type(selected).__module__}.{type(selected).__qualname__}",
            "op_enumerates_exact_executed_kernel": held[0] is selected,
            "specialization": specialization,
        },
        "execution_smoke": {
            "output_shape": list(output.shape),
            "output_dtype": str(output.dtype),
            "finite": bool(torch.isfinite(output).all().item()),
        },
        "adapter": {
            "stages": to_jsonable(report.stages),
            "census": to_jsonable(report.census),
            "plan": to_jsonable(report.plan),
            "outcome": to_jsonable(report.outcome),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
