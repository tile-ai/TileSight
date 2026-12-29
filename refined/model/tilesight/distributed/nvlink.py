"""Per-rank NVSwitch payload and memory demand, independent of a kernel name.

All sizes are bytes, durations seconds. Decimal GB/s and pJ/B in the profiles
are from link and paired local/remote microbenchmarks, see docs/features.md.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional, Tuple


@dataclass(frozen=True)
class NVLinkProfile:
    """Independent limits for a GPU and its fabric port. Energy is board-side only."""

    gpu: str
    sms: int
    link_gbs: float
    hbm_gbs: float
    l2_gbs: float
    add_gbs: float
    store_pj: float
    add_pj: float
    multicast_pj: float
    # (communication SMs, receive GB/s) at two ranks. Empty means no SM injection limit.
    multicast_curve: Tuple[Tuple[int, float], ...] = ()

    def __post_init__(self):
        if self.gpu not in ("h200", "b200") or type(self.sms) is not int or self.sms <= 0:
            raise ValueError("expected an H200 or B200 profile with positive SM count")
        for rate in (self.link_gbs, self.hbm_gbs, self.l2_gbs, self.add_gbs):
            if not math.isfinite(rate) or rate <= 0:
                raise ValueError("bandwidth must be positive and finite")
        for energy in (self.store_pj, self.add_pj, self.multicast_pj):
            if not math.isfinite(energy) or energy < 0:
                raise ValueError("invalid endpoint energy")
        curve = tuple(tuple(point) for point in self.multicast_curve)
        if any(len(p) != 2 or type(p[0]) is not int or not 0 < p[0] <= self.sms
               or not math.isfinite(p[1]) or p[1] <= 0 for p in curve):
            raise ValueError("expected (SMs, positive GB/s) points within the SM budget")
        if any(a[0] >= b[0] for a, b in zip(curve, curve[1:])):
            raise ValueError("multicast curve needs increasing SM counts")
        object.__setattr__(self, "multicast_curve", curve)

    def multicast_gbs(self, sms: int, ranks: int) -> float:
        """Receive rate when each rank reserves sms SMs to multicast its own shard.

        A rank sends S/p and receives S, so the injection limit scales with
        sms * ranks. The curve is measured at two ranks and indexed by that load.
        Linear between points, through the origin below, flat above the last.
        """
        if type(sms) is not int or not 0 < sms <= self.sms or type(ranks) is not int or ranks < 2:
            raise ValueError("expected communication SMs within the GPU and at least two ranks")
        if not self.multicast_curve:
            return self.link_gbs
        load = sms * ranks / 2
        lo, rate = 0, 0.
        for hi, top in self.multicast_curve:
            if load <= hi:
                rate += (top - rate) * (load - lo) / (hi - lo)
                break
            lo, rate = hi, top
        return min(rate, self.link_gbs)

    @property
    def power_calibration(self):
        return "h200_sxm" if self.gpu == "h200" else "b200_feed"


# Per-direction link bandwidth and the two-rank microbenchmarks in
# the measurement archive No collective GT.
H200_NVLINK = NVLinkProfile(
    gpu="h200", sms=132, link_gbs=370., hbm_gbs=4200., l2_gbs=9164.15931,
    add_gbs=326.31590916218374, store_pj=231.08719915900883,
    add_pj=255.18477264396103, multicast_pj=187.6910804717131,
    multicast_curve=((4, 303.4788298318904), (8, 357.3929008824455), (16, 362.3246244343269),
                     (32, 364.1692762564286), (64, 364.67404984850464)),
)
B200_NVLINK = NVLinkProfile(
    gpu="b200", sms=148, link_gbs=757.02, hbm_gbs=6954.75, l2_gbs=20160.86,
    add_gbs=574.7096455551425, store_pj=191.1551089753193,
    add_pj=239.65289966328058, multicast_pj=207.93824651842274,
    multicast_curve=((4, 340.1800876823228), (8, 435.6862989622249), (16, 455.13603171181677),
                     (32, 541.9073565608529), (64, 597.3046715693633)),
)


@dataclass(frozen=True)
class Payload:
    """Per-rank TX and RX at the fabric boundary, excluding barrier traffic."""

    tx: int
    rx: int


def nvlink_payload(primitive: str, size: int, ranks: int) -> Payload:
    """Traffic for symmetric equal shards, including the local shard in size.

    Multicast takes the full destination size. Reduce-load takes the full source
    size. For a uniform store or add, size is the rank's total produced data.
    An NVLS all-reduce composes one reduce-load and one multicast.
    """
    if type(ranks) is not int or ranks < 2 or type(size) is not int or size <= 0 or size % ranks:
        raise ValueError("need an equal, nonempty whole-byte shard on at least two GPUs")
    shard = size // ranks
    if primitive == "multicast":
        return Payload(shard, size)
    if primitive == "reduce_load":
        return Payload(size, shard)
    if primitive == "reduce_broadcast":
        return Payload(size + shard, size + shard)
    if primitive in ("store", "add"):
        return Payload(size - shard, size - shard)
    raise ValueError("unsupported NVLink primitive: " + primitive)


@dataclass(frozen=True)
class Transfer:
    """One symmetric exchange, excluding any compute work and launch overhead.

    sms is the number of SMs reserved for a multicast. None uses the full link rate.
    """

    profile: NVLinkProfile
    primitive: str
    size: int
    ranks: int
    hop_s: float = 0.
    sms: Optional[int] = None

    def __post_init__(self):
        if self.primitive not in ("multicast", "store", "add"):
            raise ValueError("energy is calibrated only for multicast, store and add")
        nvlink_payload(self.primitive, self.size, self.ranks)
        if not math.isfinite(self.hop_s) or self.hop_s < 0:
            raise ValueError("invalid hop delay")
        if self.sms is not None:
            if self.primitive != "multicast":
                raise ValueError("the SM bandwidth curve is measured for multicast only")
            self.profile.multicast_gbs(self.sms, self.ranks)

    @property
    def payload(self) -> Payload:
        return nvlink_payload(self.primitive, self.size, self.ranks)

    @property
    def link_s(self) -> float:
        rate = self.profile.link_gbs
        if self.primitive == "add":
            rate = min(rate, self.profile.add_gbs)
        elif self.sms is not None:
            rate = self.profile.multicast_gbs(self.sms, self.ranks)
        return max(self.payload.tx, self.payload.rx) / (rate * 1e9)

    @property
    def endpoint_j(self) -> float:
        # A paired symmetric store/add slope includes both endpoints. Charge once.
        pj = {"multicast": self.profile.multicast_pj, "store": self.profile.store_pj,
              "add": self.profile.add_pj}[self.primitive]
        return self.payload.rx * pj * 1e-12

    @property
    def source_bytes(self) -> int:
        # Remote add consumes the GEMM accumulator, with no separate source load.
        if self.primitive == "add":
            return 0
        return self.size // self.ranks if self.primitive == "multicast" else self.size

    @property
    def l2_bytes(self) -> int:
        # One reduction request per contribution. Its HBM traffic can differ.
        return self.source_bytes + self.size

    def memory_events(self, hbm_fraction: float = 1.) -> dict:
        """Streaming bound or explicit HBM fraction. The rest of the loads hit L2."""
        if not 0 <= hbm_fraction <= 1:
            raise ValueError("HBM fraction must be in [0, 1]")
        read = self.source_bytes
        events = dict(store_byte=read if self.primitive == "multicast" else self.size,
                      mem_write_byte=self.size * hbm_fraction)
        if self.primitive == "add":
            events["mem_read_byte"] = self.size * hbm_fraction
        else:
            events.update(mem_read_byte=read * hbm_fraction, tma_dram_byte=read * hbm_fraction,
                          tma_l2_byte=read * (1 - hbm_fraction))
        return events
