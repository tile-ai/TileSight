"""Shared legality checks for the hand-written FlashAttention tile models."""
from __future__ import annotations

import math
from tilesight.arch.arch_base import Arch


def get_fa_smem_footprint_bytes(
    tb_m: int,
    tb_n: int,
    stages: int,
    head_dim: int,
    input_bytes: int,
    qk_rope_head_dim: int = 0,
) -> int:
    """Return the peak live SMEM bytes of one FA thread block.

    Q/K use ``head_dim + qk_rope_head_dim`` while V/output use ``head_dim``.
    Q (or output) is resident once and K/V use ``stages`` pipeline buffers;
    the stages execute sequentially, so their maximum—not their sum—is live.
    """
    qk_dim = head_dim + qk_rope_head_dim
    qk_stage = qk_dim * input_bytes * (tb_m + tb_n * stages)
    pv_stage = head_dim * input_bytes * (tb_m + tb_n * stages)
    return int(max(qk_stage, pv_stage))


def validate_fa_tiling(
    tiling_config: tuple,
    *,
    max_tb_m: int,
    max_tb_n: int,
    max_tb_k: int,
    head_dim: int,
    input_bytes: int,
    single_chip: Arch,
    qk_rope_head_dim: int = 0,
) -> None:
    if len(tiling_config) != 7:
        raise ValueError(
            "FA tiling_config must contain "
            "(tb_m, tb_n, tb_k, wp_m, wp_n, wp_k, stages)"
        )
    tb_m, tb_n, tb_k, wp_m, wp_n, wp_k, stages = tiling_config
    values = (tb_m, tb_n, tb_k, wp_m, wp_n, wp_k, stages)
    if any(value <= 0 or int(value) != value for value in values):
        raise ValueError(f"FA tile values must be positive integers, got {tiling_config}")
    if tb_m > max_tb_m or tb_n > max_tb_n or tb_k > max_tb_k:
        raise ValueError(
            f"FA TB tile {(tb_m, tb_n, tb_k)} exceeds shard limits "
            f"{(max_tb_m, max_tb_n, max_tb_k)}"
        )
    if wp_m > tb_m or wp_n > tb_n or wp_k > tb_k:
        raise ValueError(
            f"FA warp tile {(wp_m, wp_n, wp_k)} exceeds "
            f"TB tile {(tb_m, tb_n, tb_k)}"
        )
    footprint = get_fa_smem_footprint_bytes(
        tb_m, tb_n, stages, head_dim, input_bytes, qk_rope_head_dim
    )
    capacity = min(
        single_chip.configurable_smem_capacity,
        getattr(single_chip, "max_smem_per_block_bytes", float("inf")),
    )
    if footprint > capacity:
        raise ValueError(
            "FA tile exceeds available SMEM capacity: "
            f"tile={tiling_config}, footprint={footprint} B, capacity={capacity:g} B"
        )


def fit_default_fa_tiling(
    tb_m: int,
    tb_n: int,
    tb_k: int,
    *,
    head_dim: int,
    input_bytes: int,
    single_chip: Arch,
    qk_rope_head_dim: int = 0,
    target_stages: int = 2,
) -> tuple:
    """Shrink/default-stage a hand-written FA tile until it is legal."""
    while True:
        wp_m = math.ceil(tb_m / 2)
        wp_n = math.ceil(tb_n / 2)
        wp_k = tb_k
        for stages in range(target_stages, 0, -1):
            config = (tb_m, tb_n, tb_k, wp_m, wp_n, wp_k, stages)
            try:
                validate_fa_tiling(
                    config,
                    max_tb_m=tb_m,
                    max_tb_n=tb_n,
                    max_tb_k=tb_k,
                    head_dim=head_dim,
                    input_bytes=input_bytes,
                    single_chip=single_chip,
                    qk_rope_head_dim=qk_rope_head_dim,
                )
            except ValueError:
                continue
            return config
        if tb_n > 1:
            tb_n //= 2
        elif tb_m > 1:
            tb_m //= 2
        else:
            raise ValueError(
                "No legal FlashAttention tile fits available SMEM capacity"
            )
