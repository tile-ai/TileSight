"""Shared-resource accounting for one kernel with concurrent compute and communication."""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Callable, Optional, Sequence

from tilesight.power import ClockSolution, DVFSPrediction, PowerModel

from .nvlink import Transfer
from .row_pipeline import RowSchedule


@dataclass(frozen=True)
class ResourceDemand:
    """Per rank, per invocation. Times are bandwidth lower bounds in seconds."""

    hbm_read_bytes: float
    hbm_write_bytes: float
    l2_bytes: float
    hbm_s: float
    l2_s: float


def _demand(events, l2, profile):
    rd, wr = events.get("mem_read_byte", 0.), events.get("mem_write_byte", 0.)
    return ResourceDemand(rd, wr, l2, (rd + wr) / (profile.hbm_gbs * 1e9),
                          l2 / (profile.l2_gbs * 1e9))


def wave_pipeline(compute_s: float, link_s: float, hop_s: float, waves: int) -> float:
    """Equal work per wave. First and last wave bound the overlapped middle."""
    if type(waves) is not int or waves < 1:
        raise ValueError("expected a positive number of waves")
    if waves == 1:
        return compute_s + link_s + hop_s
    middle = (waves - 1) / waves
    return (compute_s / waves + max(compute_s * middle, hop_s + link_s * middle)
            + hop_s + link_s / waves)


@dataclass(frozen=True)
class FusedPrediction:
    solution: ClockSolution
    resources: ResourceDemand
    compute_s: float
    pipeline_s: float
    bottleneck: str

    @property
    def total_s(self) -> float:
        return self.solution.activity.duration_s + self.solution.activity.gap_s


def solve_fused(compute: DVFSPrediction, transfers: Sequence[Transfer], pipeline: Callable[[float], float], *,
                comm_sms: int, comm_end_s: float, hbm_fraction: float = 1., temp_c=None, gap_s=None,
                model: Optional[PowerModel] = None, clock: str = "dvfs", link_s: Optional[float] = None) -> FusedPrediction:
    """Clock and time of one kernel whose tiles overlap with transfers.

    pipeline(compute_s) is the critical path of tiles and communication. The kernel takes the longest of it,
    the shared HBM traffic, the shared L2 traffic and, with several transfers, the shared link. comm_sms SMs
    only communicate and are active until comm_end_s. link_s is the total link time when it is calibrated
    apart from the transfers. clock="max" ignores the power limits, clock="short" keeps only the short-window one
    (the first launches after idle, tilesight/power/window.py).
    """
    transfers = tuple(transfers)
    if not transfers:
        raise ValueError("expected at least one transfer")
    profile = transfers[0].profile
    if any(t.profile != profile for t in transfers):
        raise ValueError("all transfers of a kernel must use one GPU profile")
    model = model or PowerModel.load(profile.power_calibration)
    if model.event_set != profile.gpu:
        raise ValueError("incompatible compute and communication power profiles")
    if clock not in ("dvfs", "short", "max"):
        raise ValueError("clock must be dvfs, short or max")
    if clock != "dvfs":
        model = model.uncapped() if clock == "max" else model.short_window()
    a = compute.activity
    if (type(comm_sms) is not int or comm_sms < 0 or a.active_sms <= 0
            or a.active_sms + comm_sms > profile.sms):
        raise ValueError("compute and communication exceed the physical SM budget")
    if a.endpoint_j:
        raise ValueError("compute already includes endpoint energy")
    events = a.counts
    # Only L1.5 misses cross L2. Count each output request once.
    l2 = events.get("store_byte", 0.) + sum(
        events.get(path + level + "_byte", 0.)
        for path in ("tma_", "lsu_") for level in ("dram", "l2"))
    if sum(t.primitive == "add" for t in transfers) > 1:
        raise ValueError("a kernel has one output store for a remote add to replace")
    for transfer in transfers:
        if transfer.primitive == "add":
            for key in ("store_byte", "mem_write_byte"):
                if events.get(key) != transfer.size:
                    raise ValueError("remote add expects one full, unpadded output")
                events[key] = 0.
            l2 -= transfer.size
    for transfer in transfers:
        for key, count in transfer.memory_events(hbm_fraction).items():
            events[key] = events.get(key, 0.) + count
        l2 += transfer.l2_bytes
    mem = _demand(events, l2, profile)
    event_counts = tuple(sorted(events.items()))
    endpoint_j = sum(t.endpoint_j for t in transfers)
    gap = a.gap_s if gap_s is None else gap_s
    if not math.isfinite(gap) or gap < 0:
        raise ValueError("invalid launch gap")

    def times(f):
        comp = compute.duration_at(f)
        path = pipeline(comp)
        bounds = dict(pipeline=path, hbm=mem.hbm_s, l2=mem.l2_s)
        if len(transfers) > 1:
            bounds["link"] = sum(t.link_s for t in transfers) if link_s is None else link_s
        limit = max(bounds, key=bounds.get)
        return comp, path, limit, bounds[limit]

    def joint(f):
        _, _, _, duration = times(f)
        # Dedicated communication CTAs may retire early. Consumer stores use
        # the compute CTAs and need no extra SMs.
        fraction = min(1., comm_end_s / duration)
        return replace(a, duration_s=duration, gap_s=gap, sm_clock_hz=f, endpoint_j=endpoint_j,
                       active_sms=a.active_sms + comm_sms * fraction, events=event_counts)

    solution = model.solve(joint, temp_c)
    comp, path, limit, _ = times(solution.f_eff_hz)
    return FusedPrediction(solution, mem, comp, path, limit)


def predict_fused(compute: DVFSPrediction, transfer: Transfer, *, waves: int, comm_sms: int,
                  replaces_output: bool, hbm_fraction: float = 1., temp_c=None,
                  gap_s=None, model: Optional[PowerModel] = None,
                  row_schedule: Optional[RowSchedule] = None, clock: str = "dvfs") -> FusedPrediction:
    """Solve one fused kernel from a New API compute prediction.

    The compute program must already reserve comm_sms. Use replaces_output
    for an in-place substitution of an ordinary output store by remote add.
    For an independent multicast or copy, compute and transfer requests add.
    A multicast issued by comm_sms reserved SMs takes the measured SM bandwidth curve.
    A row_schedule models persistent consumers of row-ready signals. Its optional
    communication-only calibration supersedes the two-rank curve for this call.
    The kernel gap defaults to the original launch gap, counted exactly once.
    clock="max" ignores the power limits. Node.predict derives these arguments from the tile program.
    """
    profile = transfer.profile
    a = compute.activity
    if replaces_output != (transfer.primitive == "add"):
        raise ValueError("remote add must replace the compute output store")
    if transfer.primitive == "multicast":
        if transfer.sms is None and comm_sms:
            transfer = replace(transfer, sms=comm_sms)
        elif transfer.sms is not None and transfer.sms != comm_sms:
            raise ValueError("transfer and kernel disagree on communication SMs")
    if isinstance(row_schedule, RowSchedule) and row_schedule.sm_per_slot is not None:
        if row_schedule.slots * row_schedule.sm_per_slot != a.active_sms:
            raise ValueError("compute activity disagrees with the physical SM count of the row schedule")
    row_plan = row_schedule.compile(transfer, waves) if row_schedule is not None else None
    link_s = row_plan.link_s if row_plan else transfer.link_s
    pipeline = row_plan.duration if row_plan else lambda c: wave_pipeline(c, link_s, transfer.hop_s, waves)
    return solve_fused(compute, (transfer,), pipeline, comm_sms=comm_sms, comm_end_s=transfer.hop_s + link_s,
                       hbm_fraction=hbm_fraction, temp_c=temp_c, gap_s=gap_s, model=model, clock=clock)
