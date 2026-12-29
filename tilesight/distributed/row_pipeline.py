"""Row-gated persistent pipelines with a symmetric multicast producer.

The caller supplies code geometry. There are no workload identities or fused
latencies in this module. Time units are seconds unless the name says otherwise.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

from .nvlink import Transfer
from .row_profiles import MulticastService


def _ceil(a, b):
    return (a + b - 1) // b


@dataclass(frozen=True)
class RowPipeline:
    """Longest remaining per-slot compute chain for each producer frontier."""
    link_s: float
    end_s: float
    waves: int
    paths: Tuple[Tuple[float, int], ...]

    def duration(self, compute_s: float) -> float:
        if not math.isfinite(compute_s) or compute_s < 0:
            raise ValueError("invalid compute time")
        period = compute_s / self.waves
        return max(compute_s, self.end_s, max(t + n * period for t, n in self.paths))


@dataclass(frozen=True)
class RowSchedule:
    """Local shard first, then peers in order of increasing row within shard.

    Each communication row releases an equal number of computation tasks
    per peer (including all column tiles). Successive tasks are assigned
    cyclically to persistent slots. A slot can be a multi-CTA cluster.
    """
    rows_per_rank: int
    blocks_per_row: int
    tasks_per_row: int
    slots: int
    chunks: int
    service: Optional[MulticastService] = None
    sm_per_slot: Optional[int] = None
    block_bytes: Optional[int] = None

    def __post_init__(self):
        if any(type(x) is not int or x <= 0 for x in (self.rows_per_rank,
               self.blocks_per_row, self.tasks_per_row, self.slots, self.chunks)):
            raise ValueError("row schedule requires positive integer geometry")
        for field in (self.sm_per_slot, self.block_bytes):
            if field is not None and (type(field) is not int or field < 1):
                raise ValueError("SMs per slot and bytes per block must be positive integers")
        if self.service is not None and self.block_bytes is not None and self.block_bytes != self.service.block_bytes:
            raise ValueError("transfer tile size differs from the calibrated block size")

    @classmethod
    def from_tiles(cls, *, shard_rows: int, reduction: int, columns: int,
                   comm_m: int, comm_k: int, compute_m: int, compute_n: int,
                   slots: int, chunks: int, service: Optional[MulticastService] = None,
                   sm_per_slot: Optional[int] = None, element_bytes: Optional[int] = None) -> RowSchedule:
        """Whole communication tiles only. columns is the rank-local output width."""
        dims = (shard_rows, reduction, columns, comm_m, comm_k, compute_m, compute_n)
        if any(type(x) is not int or x < 1 for x in dims):
            raise ValueError("expected positive integer tile dimensions")
        if shard_rows % comm_m or reduction % comm_k or comm_m % compute_m or columns % compute_n:
            raise ValueError("row model needs full, aligned communication and compute tiles")
        if element_bytes is not None and (type(element_bytes) is not int or element_bytes < 1):
            raise ValueError("element_bytes must be a positive integer")
        block_bytes = None if element_bytes is None else comm_m * comm_k * element_bytes
        return cls(shard_rows // comm_m, reduction // comm_k,
                   (comm_m // compute_m) * (columns // compute_n), slots, chunks, service, sm_per_slot, block_bytes)

    def communication_s(self, transfer: Transfer) -> float:
        if transfer.primitive != "multicast" or not transfer.sms:
            raise ValueError("row producers require dedicated multicast SMs")
        count = self.rows_per_rank * self.blocks_per_row * transfer.ranks
        if transfer.size % count:
            raise ValueError("expected equal whole-byte communication blocks")
        if self.block_bytes is not None and transfer.size != count * self.block_bytes:
            raise ValueError("multicast bytes disagree with the row geometry")
        srv = self.service
        if srv is None:
            return transfer.link_s
        if (srv.gpu, srv.ranks, srv.block_bytes, srv.chunks) != (
                transfer.profile.gpu, transfer.ranks, transfer.size // count, self.chunks):
            raise ValueError("multicast calibration does not match this producer")
        return srv.transfer_s(transfer.size, self.rows_per_rank, self.blocks_per_row, transfer.sms, transfer.profile.link_gbs)

    def compile(self, transfer: Transfer, waves: int) -> RowPipeline:
        if self.slots * (self.sm_per_slot or 1) > transfer.profile.sms - (transfer.sms or 0):
            raise ValueError("persistent slots exceed available compute SMs")
        link = self.communication_s(transfer)
        rows, width = self.rows_per_rank, self.blocks_per_row
        if type(waves) is not int or waves != _ceil(rows * self.tasks_per_row * transfer.ranks, self.slots):
            raise ValueError("wave count disagrees with the persistent schedule")
        workers = transfer.sms * self.chunks
        blocks = rows * width
        # When the last block of a row enters a full sliding window, at
        # most W-1 other blocks can be in flight. Approximate its release
        # by draining one such window, capped at the actual shard size.
        # This is a conservative scheduling assumption, not a hardware
        # bound on message reordering. Independent rows share that drain.
        paths = []
        for j in range(rows):
            prefix = min(blocks, (j + 1) * width + workers - 1)
            ready = transfer.hop_s + link * (prefix / blocks)
            remaining = (rows - j) * self.tasks_per_row * (transfer.ranks - 1)
            tail = _ceil(remaining, self.slots)
            if paths and paths[-1][0] == ready:
                continue
            if paths and paths[-1][1] == tail:
                paths.pop()
            paths.append((ready, tail))
        return RowPipeline(link, transfer.hop_s + link, waves, tuple(paths))
