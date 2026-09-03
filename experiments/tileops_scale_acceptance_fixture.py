"""External TileOps workload fixture used by the frozen scale inventory.

This is deliberately not a performance model or a microbenchmark.  Each case
instantiates an unchanged TileOps kernel builder with explicit parameters.  The
model and CUPTI runners execute one case per process by setting
``TILESIGHT_SCALE_CASE`` to a JSON object.
"""

from __future__ import annotations

import base64
import json
import os
from typing import Any

import pytest
import torch


def _case() -> dict[str, Any]:
    encoded = os.environ.get("TILESIGHT_SCALE_CASE_B64")
    text = (
        base64.b64decode(encoded).decode("utf-8")
        if encoded is not None
        else os.environ["TILESIGHT_SCALE_CASE"]
    )
    value = json.loads(text)
    if not isinstance(value, dict):
        raise TypeError("TILESIGHT_SCALE_CASE must contain one JSON object")
    return value


def _elementwise(case: dict[str, Any]) -> None:
    from tileops.kernels.elementwise import (
        AddFwdKernel,
        ExpFwdKernel,
        MishFwdKernel,
        NegFwdKernel,
        SoftplusFwdKernel,
    )

    n = int(case["element_count"])
    config = dict(case["kernel_config"])
    dtype = torch.float16
    if case["fixture_kind"] == "pointwise":
        kernel = AddFwdKernel((n,), (n,), dtype, config=config)
        a = torch.randn(n, dtype=dtype, device="cuda")
        b = torch.randn_like(a)
        kernel(a, b)
    elif case["fixture_kind"] == "coalesced_ldst":
        kernel = NegFwdKernel(n, dtype, config=config)
        kernel(torch.randn(n, dtype=dtype, device="cuda"))
    else:
        sfu_kernels = {
            "exp": ExpFwdKernel,
            "softplus": SoftplusFwdKernel,
            "mish": MishFwdKernel,
        }
        kernel = sfu_kernels[str(case["sfu_variant"])](n, dtype, config=config)
        kernel(torch.randn(n, dtype=dtype, device="cuda"))


def _reduction(case: dict[str, Any]) -> None:
    from tileops.kernels.reduction.reduce import ReduceKernel

    rows = int(case["rows"])
    columns = int(case["columns"])
    dtype = torch.float16
    kernel = ReduceKernel(
        rows,
        columns,
        "sum",
        dtype,
        config=dict(case["kernel_config"]),
    )
    kernel(torch.randn(rows, columns, dtype=dtype, device="cuda"))


def _gemm(case: dict[str, Any]) -> None:
    from tileops.kernels.gemm import GemmKernel

    m, n, k = (int(case[name]) for name in ("m", "n", "k"))
    dtype = torch.float16
    kernel = GemmKernel(m, n, k, dtype, config=dict(case["kernel_config"]))
    a = torch.randn(m, k, dtype=dtype, device="cuda")
    b = torch.randn(k, n, dtype=dtype, device="cuda")
    kernel(a, b)


def _composite_dag(case: dict[str, Any]) -> None:
    from tileops.kernels.attention.gqa_dense_prefill import GQAPrefillDenseFwdKernel

    batch = int(case["batch"])
    heads = int(case["heads"])
    heads_kv = int(case["heads_kv"])
    q_len = int(case["q_len"])
    kv_len = int(case["kv_len"])
    dim = int(case["head_dim"])
    dtype = torch.float16
    kernel = GQAPrefillDenseFwdKernel(
        batch,
        heads,
        heads_kv,
        q_len,
        kv_len,
        dim,
        False,
        dtype,
        config=dict(case["kernel_config"]),
    )
    q = torch.randn(batch, q_len, heads, dim, dtype=dtype, device="cuda")
    k = torch.randn(batch, kv_len, heads_kv, dim, dtype=dtype, device="cuda")
    v = torch.randn_like(k)
    dummy_rope = torch.empty((1, 1), dtype=dtype, device="cuda")
    kernel(q, k, v, rope_cos=dummy_rope, rope_sin=dummy_rope)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_scale_acceptance_case() -> None:
    case = _case()
    kind = case["fixture_kind"]
    if kind in {"pointwise", "coalesced_ldst", "sfu_chain"}:
        _elementwise(case)
    elif kind == "reduction":
        _reduction(case)
    elif kind in {"tma_transport", "wgmma"}:
        _gemm(case)
    elif kind == "composite_dag":
        _composite_dag(case)
    else:
        raise ValueError(f"unknown scale fixture kind: {kind!r}")
