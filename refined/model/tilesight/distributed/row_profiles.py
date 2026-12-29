"""Rank- and producer-specific multicast calibration from communication-only trials."""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Mapping, Tuple


@dataclass(frozen=True)
class MulticastService:
    """One streaming slope and incremental cost per sender signal.

    Use one profile per GPU, group size, transfer block and number of
    outstanding blocks per producer SM. The differential includes injection
    and ordering stalls, so it does not price general atomic instructions.
    """

    gpu: str
    ranks: int
    block_bytes: int
    chunks: int
    stream_gbs: float
    signal_ns: Tuple[Tuple[int, float], ...]

    def __post_init__(self):
        dims = self.ranks, self.block_bytes, self.chunks
        if (not self.gpu or any(type(x) is not int or x <= 0 for x in dims)
                or self.ranks < 2 or not math.isfinite(self.stream_gbs) or self.stream_gbs <= 0):
            raise ValueError("invalid multicast calibration")
        points = tuple(tuple(p) for p in self.signal_ns)
        if not points or any(len(p) != 2 or type(p[0]) is not int or p[0] <= 0
                             or not math.isfinite(p[1]) or p[1] < 0 for p in points):
            raise ValueError("expected (communication SMs, non-negative ns) samples")
        if any(a[0] >= b[0] for a, b in zip(points, points[1:])):
            raise ValueError("expected increasing communication SM counts")
        object.__setattr__(self, "signal_ns", points)

    @classmethod
    def from_timings(cls, gpu: str, ranks: int, *, block_bytes: int, chunks: int,
                     stream_samples: Tuple[Tuple[int, float], Tuple[int, float]],
                     rows_per_rank: int, blocks_per_row: int,
                     signal_samples: Mapping[int, float]) -> MulticastService:
        """Fit independent producer measurements, with all times in seconds.

        stream_samples gives two (total receive bytes per rank, duration)
        points with identical row width at the largest sender allocation.
        signal_samples maps SM counts to times at one fixed geometry. Its
        largest SM count is the saturated reference. Neither experiment
        includes consumer computation.
        """
        dims = ranks, block_bytes, chunks, rows_per_rank, blocks_per_row
        if any(type(x) is not int or x < 1 for x in dims) or ranks < 2:
            raise ValueError("positive producer dimensions and at least two ranks required")
        if len(stream_samples) != 2 or len(signal_samples) < 2:
            raise ValueError("need two stream samples and at least two producer allocations")
        if any(type(n) is not int or n <= 0 or n % (ranks * block_bytes)
               or not math.isfinite(t) or t <= 0 for n, t in stream_samples):
            raise ValueError("invalid streaming measurement")
        (n0, t0), (n1, t1) = stream_samples
        if n1 <= n0 or t1 <= t0:
            raise ValueError("stream bytes and times must be increasing")
        if any(type(c) is not int or c <= 0 or not math.isfinite(t) or t <= 0
               for c, t in signal_samples.items()):
            raise ValueError("invalid signal measurement")
        reference_s = signal_samples[max(signal_samples)]
        costs = tuple((c, max(0., t - reference_s) * 1e9 /
                       (rows_per_rank * min(chunks * c, blocks_per_row)))
                      for c, t in sorted(signal_samples.items()))
        return cls(gpu, ranks, block_bytes, chunks, (n1 - n0) / (t1 - t0) * 1e-9, costs)

    def transfer_s(self, size: int, rows: int, blocks_per_row: int, sms: int, link_gbs: float = math.inf) -> float:
        """Time in which every rank receives size bytes. rows and blocks_per_row describe the shard of one rank."""
        signals = rows * min(self.chunks * sms, blocks_per_row)
        return size / (min(self.stream_gbs, link_gbs) * 1e9) + signals * self.overhead_s(sms)

    def overhead_s(self, sms: int) -> float:
        if type(sms) is not int or not self.signal_ns[0][0] <= sms <= self.signal_ns[-1][0]:
            raise ValueError("communication SM count outside calibrated range")
        lo, cost = self.signal_ns[0]
        for hi, upper in self.signal_ns[1:]:
            if sms <= hi:
                cost += (upper - cost) * (sms - lo) / (hi - lo)
                break
            lo, cost = hi, upper
        return cost * 1e-9


# BF16 256 x 128 blocks. The slope uses M=8192 and 16384 with K=4096.
# The exposed cost uses M=32768 and K=2048. See docs/features.md
# for sources, input hashes, units and restrictions.
# Native CUDA, eight H200s, full grid, one CTA per SM, release ordering.
H200_ROW_MULTICAST_8 = MulticastService.from_timings(
    "h200", 8, block_bytes=65536, chunks=3, rows_per_rank=16, blocks_per_row=16,
    stream_samples=((64 << 20, 0.00019194059968125), (128 << 20, 0.00037354000210624997)),
    signal_samples={2: 0.00039974859654875, 4: 0.00038148699700874997, 6: 0.00038557400107374994,
                    8: 0.0003750299990175, 16: 0.00037452619671875, 64: 0.00037348999679125},
)

# Native CUDA, eight B200s, full grid, two CTAs per cluster, release ordering.
B200_ROW_MULTICAST_8 = MulticastService.from_timings(
    "b200", 8, block_bytes=65536, chunks=3, rows_per_rank=16, blocks_per_row=16,
    stream_samples=((64 << 20, 0.0001135516002775), (128 << 20, 0.0002094661980875)),
    signal_samples={2: 0.00023829619586499998, 4: 0.00023144759833875, 6: 0.00029348700344625,
                    8: 0.00025778799950999993, 16: 0.0002160066008575, 64: 0.00020942499935749998},
)

# Project the same coefficients to four ranks. The caller supplies the actual
# four-rank transfer and schedule, including the number of rows per shard.
H200_ROW_MULTICAST_4_FROM_8 = replace(H200_ROW_MULTICAST_8, ranks=4)
B200_ROW_MULTICAST_4_FROM_8 = replace(B200_ROW_MULTICAST_8, ranks=4)

_SERVICES = {(s.gpu, s.ranks): s for s in (H200_ROW_MULTICAST_8, H200_ROW_MULTICAST_4_FROM_8,
                                          B200_ROW_MULTICAST_8, B200_ROW_MULTICAST_4_FROM_8)}


def row_multicast_service(gpu: str, ranks: int, block_bytes: int, chunks: int) -> MulticastService:
    """The shipped calibration of this producer, or a ValueError that names the mismatch."""
    srv = _SERVICES.get((gpu, ranks))
    if srv is None or (srv.block_bytes, srv.chunks) != (block_bytes, chunks):
        raise ValueError("no multicast calibration for %d x %s with %d-byte blocks and %d blocks in flight per SM; measure one with "
                         "microbenchmark on multicast or use calibration='two_gpu'" % (ranks, gpu, block_bytes, chunks))
    return srv
