"""Inspect kernel-level TileOps discovery without calling ``Op.forward``."""

from __future__ import annotations

import inspect
import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class KernelScanFixture:
    """Explicit, auditable metadata for one TileOps dispatch experiment."""

    fixture_id: str
    op: Any
    workload_parameters: dict[str, Any]
    discover: Callable[[], Any]


def _describe(op):
    kernels = tuple(op.iter_kernels())
    return {
        "op": f"{type(op).__module__}.{type(op).__qualname__}",
        "kernel_count": len(kernels),
        "kernels": [
            {
                "class": f"{type(item).__module__}.{type(item).__qualname__}",
                "has_builder": callable(getattr(getattr(item, "kernel", None), "get_tir", None)),
                "config": dict(getattr(item, "config", {}) or {}),
            }
            for item in kernels
        ],
        "get_kernel_signature": (
            None
            if not callable(getattr(op, "_get_kernel", None))
            else str(inspect.signature(op._get_kernel))
        ),
        "default_kernel_map_signature": (
            None
            if not callable(getattr(op, "default_kernel_map", None))
            else str(inspect.signature(op.default_kernel_map))
        ),
    }


def build_kernel_scan_fixtures():
    import torch
    from tileops.ops.attention.gqa import GroupedQueryAttentionPrefillDenseFwdOp
    from tileops.ops.convolution import Conv2dFwdOp
    from tileops.ops.fft import FFTC2COp
    from tileops.ops.gemm import GemmOp
    from tileops.ops.reduction.reduce import SumFwdOp

    fixtures: list[KernelScanFixture] = []
    gemm = GemmOp(trans_a=False, trans_b=True, tune=False)
    fixtures.append(
        KernelScanFixture(
            fixture_id="gemm-m1024-n1024-k1024-fp16-nt",
            op=gemm,
            workload_parameters={
                "m": 1024,
                "n": 1024,
                "k": 1024,
                "dtype": "float16",
                "trans_a": False,
                "trans_b": True,
            },
            discover=lambda: gemm._get_kernel(1024, 1024, 1024, torch.float16),
        )
    )
    attention = GroupedQueryAttentionPrefillDenseFwdOp(
        batch=1,
        heads=32,
        heads_kv=32,
        seq_len=2048,
        dim=128,
        is_causal=True,
        dtype=torch.float16,
        softcap=None,
        tune=False,
    )
    fixtures.append(
        KernelScanFixture(
            fixture_id="gqa-prefill-b1-h32-hkv32-s2048-d128-fp16-causal",
            op=attention,
            workload_parameters={
                "batch": 1,
                "heads": 32,
                "heads_kv": 32,
                "seq_len": 2048,
                "dim": 128,
                "dtype": "float16",
                "causal": True,
                "softcap": None,
            },
            discover=lambda: attention._get_kernel(
                torch.float16, device=torch.device("cuda:0")
            ),
        )
    )
    reduce = SumFwdOp(dim=-1, keepdim=False, tune=False)
    fixtures.append(
        KernelScanFixture(
            fixture_id="sum-m4096-n1024-fp16-last-dim",
            op=reduce,
            workload_parameters={
                "m": 4096,
                "n": 1024,
                "dtype": "float16",
                "dim": -1,
                "keepdim": False,
            },
            discover=lambda: reduce._get_or_create_kernel(4096, 1024, torch.float16),
        )
    )
    conv = Conv2dFwdOp(
        stride=1, padding=0, dilation=1, groups=1, tune=False
    )
    fixtures.append(
        KernelScanFixture(
            fixture_id="conv2d-b1-ic128-ih64-iw64-oc256-k1-fp16",
            op=conv,
            workload_parameters={
                "batch": 1,
                "in_channels": 128,
                "in_height": 64,
                "in_width": 64,
                "out_channels": 256,
                "kernel_height": 1,
                "kernel_width": 1,
                "stride": 1,
                "padding": 0,
                "dilation": 1,
                "groups": 1,
                "dtype": "float16",
            },
            discover=lambda: conv._get_kernel_2d(
                1, 128, 64, 64, 256, 128, 1, 1, 0, 0, 64, 64,
                torch.float16, 1, False,
            ),
        )
    )
    fft = FFTC2COp(tune=False)
    fixtures.append(
        KernelScanFixture(
            fixture_id="fft-c2c-b1024-n1024-complex64-forward",
            op=fft,
            workload_parameters={
                "batch": 1024,
                "n": 1024,
                "dtype": "complex64",
                "direction": "forward",
            },
            discover=lambda: fft._get_kernel(1024, 1024, torch.complex64, 1),
        )
    )
    for fixture in fixtures:
        fixture.discover()
    return tuple(fixtures)


def build_discovered_ops():
    """Compatibility view used by older inspection callers."""

    return tuple(fixture.op for fixture in build_kernel_scan_fixtures())


def main() -> int:
    candidates = []
    try:
        ops = build_discovered_ops()
    except Exception as error:
        print(json.dumps({"discovery_error": f"{type(error).__name__}: {error}"}, indent=2))
        return 1
    for op in ops:
        try:
            candidates.append(_describe(op))
        except Exception as error:
            candidates.append(
                {
                    "op": f"{type(op).__module__}.{type(op).__qualname__}",
                    "constructor_signature": str(inspect.signature(type(op))),
                    "error": f"{type(error).__name__}: {error}",
                }
            )
    print(json.dumps(candidates, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
