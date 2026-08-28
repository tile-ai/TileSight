"""CUPTI capture driver for TileOps' H200 square-causal prefill fast path.

This script does not time with CUDA events.  ``cudaProfilerStart/Stop`` only
delimit the Nsight Systems capture range; kernel durations come from external
CUPTI activity records.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--heads", type=int, default=32)
    parser.add_argument("--heads-kv", type=int, default=32)
    parser.add_argument("--sequence", type=int, default=2048)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--captures", type=int, default=20)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--kernel-source-output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = _arguments()
    if min(
        args.batch,
        args.heads,
        args.heads_kv,
        args.sequence,
        args.head_dim,
        args.warmup,
        args.captures,
    ) <= 0:
        raise ValueError("all shape and capture parameters must be positive")
    if args.heads % args.heads_kv:
        raise ValueError("heads must be divisible by heads_kv")

    import torch

    from tileops.kernels.attention import GQAFwdWsPersistentCausalKernel
    from tileops.ops.attention.gqa import GroupedQueryAttentionPrefillFwdOp
    from tileops.ops.attention.selection import PACKED_PREFILL_KEYS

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

    slab_count = args.warmup + args.captures
    q = torch.empty(
        (slab_count, args.batch * args.sequence, args.heads, args.head_dim),
        device="cuda",
        dtype=dtype,
    )
    kv_shape = (
        slab_count,
        args.batch * args.sequence,
        args.heads_kv,
        args.head_dim,
    )
    k = torch.empty(kv_shape, device="cuda", dtype=dtype)
    v = torch.empty(kv_shape, device="cuda", dtype=dtype)
    cu_seqlens = torch.arange(
        args.batch + 1, device="cuda", dtype=torch.int32
    ) * args.sequence
    scales = torch.ones(
        (args.batch, args.heads_kv), device="cuda", dtype=torch.float32
    )

    def launch(index: int):
        return op(
            q[index],
            k[index],
            v[index],
            cu_seqlens,
            cu_seqlens,
            scales,
            scales,
            scales,
        )

    result = None
    for index in range(args.warmup):
        result = launch(index)
    torch.cuda.synchronize()
    held = tuple(op.iter_kernels())
    if len(held) != 1 or not isinstance(held[0], GQAFwdWsPersistentCausalKernel):
        raise RuntimeError(
            "expected exactly one TileOps H200 square prefill fast-path kernel, selected "
            f"{[f'{type(item).__module__}.{type(item).__qualname__}' for item in held]}"
        )
    selected = held[0]
    if args.kernel_source_output is not None:
        source = selected.kernel.get_kernel_source(
            selected.config["block_m"], selected.config["block_n"]
        )
        args.kernel_source_output.parent.mkdir(parents=True, exist_ok=True)
        args.kernel_source_output.write_text(source, encoding="utf-8")

    torch.cuda.cudart().cudaProfilerStart()
    for index in range(args.warmup, slab_count):
        result = launch(index)
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()
    assert result is not None

    device = torch.cuda.current_device()
    properties = torch.cuda.get_device_properties(device)
    payload = {
        "case": {
            "batch": args.batch,
            "heads": args.heads,
            "heads_kv": args.heads_kv,
            "sequence": args.sequence,
            "head_dim": args.head_dim,
            "causal": True,
            "softcap": 0.0,
            "dtype": "float16",
        },
        "selected_kernel": {
            "module": type(selected).__module__,
            "class": type(selected).__qualname__,
            "dispatch_key": selected_key,
            "expected": "GQAFwdWsPersistentCausalKernel",
        },
        "capture": {
            "timing_source": "external_cupti_activity",
            "warmup": args.warmup,
            "captured_launches": args.captures,
            "disjoint_input_slab_per_launch": True,
        },
        "device": {
            "logical_index": device,
            "name": properties.name,
            "sm_count": properties.multi_processor_count,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
