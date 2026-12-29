"""Ulysses: Q/K/V sequence-to-head exchanges, causal attention, then head-to-sequence."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

from tilesight.arch.b200 import B200
from tilesight.arch.h200_sxm import H200_SXM
from tilesight.power import DVFSPrediction, PowerModel, predict, run_times
from tilesight.tilesight_new_api.program import Context, Options, examples
from tilesight.tilesight_new_api.program.latency_model import B200_LATENCY, H200_SXM_LATENCY

from .nvlink import NVLinkProfile, Transfer


@dataclass(frozen=True)
class Ulysses:
    """Global BF16 MHA shape. Each rank holds the full sequence for heads / ranks heads."""

    batch: int
    seq_len: int
    heads: int
    ranks: int = 8
    head_dim: int = 128

    def __post_init__(self):
        dims = self.batch, self.seq_len, self.heads, self.ranks, self.head_dim
        if any(type(v) is not int or v < 1 for v in dims):
            raise ValueError("expected positive integer dimensions")
        if self.ranks not in (2, 4, 8) or self.seq_len % self.ranks:
            raise ValueError("an equal sequence shard on 2, 4 or 8 GPUs is required")
        if self.head_dim != 128 or self.heads % (16 * self.ranks):
            raise ValueError("BF16 exchange requires D=128 and whole 16-head tiles per rank")

    @property
    def local_heads(self):
        return self.heads // self.ranks

    @property
    def rank_bytes(self):
        return self.batch * self.seq_len * self.local_heads * self.head_dim * 2

    def attention_program(self, gpu: str):
        """Construct the compute stage only. The four transfers are charged separately."""
        args = dict(batch=self.batch, seq_len=self.seq_len, head_dim=self.head_dim,
                    heads=self.local_heads, kv_heads=self.local_heads, dtype="bf16")
        if gpu == "h200":
            return examples.fa3_program(**args, causal=True, block_m=128, block_n=128,
                                        stages=2, tensor_wait_depth=1, pv_via_smem=False)
        if gpu == "b200":
            # SingleTileLPTScheduler groups a power of two KV heads in 50 MiB.
            capacity = max(1, (50 << 20) // (self.seq_len * self.head_dim * 2 * 2))
            section = 1 << (capacity.bit_length() - 1)
            emu = examples.fa4_ex2_emu_config(self.head_dim, causal=True)
            return examples.fa4_sm100_program(
                **args, kv_stages=3, pack_gqa=False,
                ex2_emu_fraction=examples.fa4_ex2_emu_fraction(128, *emu),
                mapper=lambda extents: examples.sectioned_lpt_order(extents, section),
            )
        raise ValueError("expected 'h200' or 'b200'")

    def predict_attention(self, gpu: str, *, options: Optional[Options] = None, temp_c=None, model: Optional[PowerModel] = None):
        program = self.attention_program(gpu)
        arch, latency = (H200_SXM(), H200_SXM_LATENCY) if gpu == "h200" else (B200(), B200_LATENCY)
        return predict(program, arch.set_to_microbench(), model=model, temp_c=temp_c, data="gaussian",
                       context=Context(latency_model=latency),
                       options=options or Options(cache="fast", ii_mode="periodic_best"))

    def predict(self, profile: NVLinkProfile, *, options: Optional[Options] = None,
                launch_s: float = 10e-6, hop_s: float = 2.5e-6, temp_c=None) -> UlyssesPrediction:
        """Use the attention DVFS solution once, then add the four serial A2A costs."""
        attention = self.predict_attention(profile.gpu, options=options, temp_c=temp_c)
        return self.compose(attention, profile, launch_s=launch_s, hop_s=hop_s)

    def predict_run(self, profile: NVLinkProfile, calls: int, warmup: int = 0, **options) -> float:
        """Mean seconds of ``calls`` calls after ``warmup`` others, starting from idle GPUs (tilesight/power/window.py).
        The exchanges count as idle time for the power limit. ``options`` go to predict."""
        model = PowerModel.load(profile.power_calibration)
        long = self.predict(profile, **options)
        short = self.predict_attention(profile.gpu, options=options.get("options"), temp_c=options.get("temp_c"), model=model.short_window())
        rest = long.total_s - long.attention.kernel_body_s
        times = run_times(model, short.kernel_body_s, short.power_w, long.attention.kernel_body_s, long.attention.power_w, warmup + calls, rest)
        return sum(times[warmup:]) / calls + rest

    def compose(self, attention: DVFSPrediction, profile: NVLinkProfile, *,
                launch_s: float = 10e-6, hop_s: float = 2.5e-6) -> UlyssesPrediction:
        """Reuse a New API prediction for this shape and GPU. A2A assumes balanced destinations."""
        if not math.isfinite(launch_s) or launch_s < 0:
            raise ValueError("invalid per-launch cost")
        if attention.activity.active_sms > profile.sms:
            raise ValueError("attention program exceeds the GPU SM budget")
        if attention.activity.count("store_byte") != self.rank_bytes:
            raise ValueError("attention output size does not match this rank's BF16 shard")
        transfer = Transfer(profile, "store", self.rank_bytes, self.ranks, hop_s)
        return UlyssesPrediction(attention, transfer, launch_s)


@dataclass(frozen=True)
class UlyssesPrediction:
    """Single estimate. The reported clock belongs to attention, not the entire sequence."""

    attention: DVFSPrediction
    exchange: Transfer
    launch_s: float

    @property
    def exchange_s(self) -> float:
        # Leading barrier, data movement, trailing barrier.
        return self.exchange.link_s + self.exchange.hop_s + 3 * self.launch_s

    @property
    def total_s(self) -> float:
        return self.attention.kernel_body_s + self.launch_s + 4 * self.exchange_s
