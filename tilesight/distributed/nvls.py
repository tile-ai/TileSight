"""Timing of symmetric BF16x2 NVLS primitives."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional

from .nvlink import B200_NVLINK, H200_NVLINK, NVLinkProfile, nvlink_payload


@dataclass(frozen=True)
class NVLSService:
    """Two resource constraints for one GPU type, rank count and access width.

    The time of R reduced and W broadcast bytes is the larger row of [[a, c], [d, b]] (R, W). a and b are the
    demands of a pure reduction and a pure broadcast. c and d are the contention terms, solved from two mixed runs.

    Entries are seconds per logical byte. Each row includes both port directions
    of the corresponding primitive. No payload correction is needed afterward.
    """

    gpu: str
    ranks: int
    a: float
    b: float
    c: float
    d: float

    def __post_init__(self):
        if self.gpu not in ("h200", "b200") or type(self.ranks) is not int or self.ranks < 2:
            raise ValueError("invalid NVLS configuration")
        a, b, c, d = self.a, self.b, self.c, self.d
        if not all(math.isfinite(x) for x in (a, b, c, d)) or min(a, b) <= 0:
            raise ValueError("expected positive finite primary demands and finite cross terms")
        if not (0 <= c <= b and 0 <= d <= a and 3*a+c >= 3*d+b and 3*b+d >= 3*c+a):
            raise ValueError("measurements contradict the assumed dominant resources")

    @classmethod
    def from_timings(cls, gpu: str, ranks: int, total_bytes: int, *,
                     reduce_s: float, broadcast_s: float, r3_w1_s: float,
                     r1_w3_s: float, overhead_s: float) -> NVLSService:
        """Four times in seconds at the same R+W, including fixed overhead."""
        if type(ranks) is not int or ranks < 2 or type(total_bytes) is not int or (
                total_bytes <= 0 or total_bytes % (16 * ranks)):
            raise ValueError("each quarter needs equal BF16x2 shards on all ranks")
        if not math.isfinite(overhead_s) or overhead_s < 0:
            raise ValueError("invalid calibration overhead")
        a, b, t31, t13 = ((t - overhead_s) / total_bytes
                          for t in (reduce_s, broadcast_s, r3_w1_s, r1_w3_s))
        return cls(gpu, ranks, a, b, 4*t31 - 3*a, 4*t13 - 3*b)

    def at_bandwidth(self, ratio: float) -> NVLSService:
        """The same contention ratios c/a and d/b on links with ratio times the bandwidth."""
        if not math.isfinite(ratio) or ratio <= 0:
            raise ValueError("expected a positive bandwidth ratio")
        return NVLSService(self.gpu, self.ranks, self.a / ratio, self.b / ratio, self.c / ratio, self.d / ratio)

    def time_s(self, reduce_bytes: int, broadcast_bytes: int) -> float:
        """Steady-state seconds, excluding launches. R and W may differ."""
        r, w = reduce_bytes, broadcast_bytes
        if any(type(x) is not int or x < 0 or x % (4 * self.ranks) for x in (r, w)):
            raise ValueError("expected nonnegative BF16x2-aligned per-rank shards")
        return max(self.a*r + self.c*w, self.d*r + self.b*w)


# Four microbenchmark points, as for the B200.
H200_NVLS_8 = NVLSService.from_timings(
    "h200", 8, 8 << 30, reduce_s=23515.839385986328e-6, broadcast_s=22933.927536010742e-6,
    r3_w1_s=19057.6904296875e-6, r1_w3_s=19195.432662963867e-6, overhead_s=30e-6,
)

# Four microbenchmark points. No equal mix and no all-reduce is used.
B200_NVLS_8 = NVLSService.from_timings(
    "b200", 8, 8 << 30, reduce_s=11773.888397216797e-6, broadcast_s=11968.874549865723e-6,
    r3_w1_s=9688.946723937988e-6, r1_w3_s=10487.464427947998e-6, overhead_s=30e-6,
)

_SERVICES = {(s.gpu, s.ranks): s for s in (H200_NVLS_8, B200_NVLS_8)}

# NVIDIA/nccl v2.30.7-1 src/graph/tuning.cc:138-145. Only a reference
# calculation with TileSight port rates, not a reproduction of the NCCL tuner.
_NCCL_NVLS_EFFICIENCY = {"h200": 0.85, "b200": 0.74}


def all_reduce_nvls(profile: NVLinkProfile, size: int, ranks: int, *,
                    method: str = "resource", service: Optional[NVLSService] = None,
                    overhead_s: float = 30e-6) -> float:
    """Seconds for single-node BF16x2 reduce-load + multicast, S bytes per rank.

    The default overhead covers all three launches of the comparison protocol.
    Pass zero for the body alone. This path has no endpoint energy estimate.
    """
    payload = nvlink_payload("reduce_broadcast", size, ranks)
    if size % (4 * ranks) or not math.isfinite(overhead_s) or overhead_s < 0:
        raise ValueError("expected BF16x2-aligned shards and nonnegative overhead")
    if method == "nccl_reference":
        if service is not None or ranks != 8:
            raise ValueError("NCCL reference uses eight ranks and no service calibration")
        rate = profile.link_gbs * 1e9 * _NCCL_NVLS_EFFICIENCY[profile.gpu]
        return overhead_s + max(payload.tx, payload.rx) / rate
    if method != "resource":
        raise ValueError("expected resource or nccl_reference")
    if service is None:
        service = _SERVICES.get((profile.gpu, ranks))
        measured = H200_NVLINK if profile.gpu == "h200" else B200_NVLINK
        if service is not None and profile.link_gbs != measured.link_gbs:
            service = service.at_bandwidth(profile.link_gbs / measured.link_gbs)
    if service is None or (service.gpu, service.ranks) != (profile.gpu, ranks):
        raise ValueError(f"need matching four-point NVLS calibration for {ranks}x{profile.gpu}")
    return overhead_s + service.time_s(size, size)
