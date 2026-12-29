"""Clock of a run of launches: board power limits on two time scales.

  short window   board power <= p_fast_w, from the first launch on (about 1.25 x the rated power)
  long window    board power averaged over the last window_s <= p_set_w (the rated power)

A launch runs at the short-window clock until the average over the long window reaches the rated power, and at the
sustained clock after that. Idle time lowers the average, so the clock can rise again after a gap. A run much
longer than the window ends at the sustained clock of ``dvfs.predict``. Measured with step loads and bursts on
B200, H200 and B6000: docs/features.md.
"""
from collections import deque
from dataclasses import dataclass
from typing import Any, Optional, Tuple

from .dvfs import DVFSPrediction, arch_calibration, predict
from .model import PowerModel


class _Average:
    """Board energy over the last ``window`` seconds, idle before the run"""

    def __init__(self, window: float, idle_w: float):
        self.window, self.parts = window, deque([[window, idle_w]])
        self.energy = window * idle_w

    def add(self, seconds: float, watts: float) -> None:
        if seconds <= 0:
            return
        if self.parts[-1][1] == watts:
            self.parts[-1][0] += seconds
        else:
            self.parts.append([seconds, watts])
        self.energy += seconds * watts
        while seconds > 0:
            first = self.parts[0]
            out = min(seconds, first[0])
            self.energy -= out * first[1]
            first[0] -= out
            seconds -= out
            if first[0] <= 0 and len(self.parts) > 1:
                self.parts.popleft()

    def time_to(self, limit_w: float, watts: float, longest: float) -> float:
        """Seconds at ``watts`` until the average reaches limit_w; ``longest`` if it does not get there before"""
        need, t = limit_w * self.window - self.energy, 0.0
        if need <= 0:
            return 0.0
        for seconds, old in self.parts:
            gain = watts - old
            if gain > 0 and gain * seconds >= need:
                return min(longest, t + need / gain)
            need -= gain * seconds
            t += seconds
            if t >= longest:
                break
        return longest


def launch_times(fast_s: float, fast_w: float, sustained_s: float, sustained_w: float, *, limit_w: float, idle_w: float,
                 window_s: float, launches: int, gap_s: float = 0.0) -> Tuple[float, ...]:
    """Duration of each launch of a run that starts from idle. ``fast`` and ``sustained`` are the time and board
    power of one launch at the two clocks."""
    if launches < 1 or min(fast_s, sustained_s, window_s) <= 0 or gap_s < 0:
        raise ValueError("invalid run")
    if fast_w <= limit_w or sustained_s <= fast_s:         # the rated power does not limit this kernel
        return (fast_s,) * launches
    avg, out = _Average(window_s, idle_w), []
    for i in range(launches):
        if i and gap_s:
            avg.add(gap_s, idle_w)
        t = 0.0
        if avg.energy < limit_w * window_s * (1 - 1e-9):
            t = avg.time_to(limit_w, fast_w, fast_s)
            avg.add(t, fast_w)
        rest = (1 - t / fast_s) * sustained_s if t < fast_s else 0.0
        avg.add(rest, sustained_w)
        out.append(t + rest)
    return tuple(out)


@dataclass(frozen=True)
class RunPrediction:
    durations_s: Tuple[float, ...]     # every launch, warm-up included
    warmup: int
    fast: DVFSPrediction               # one launch under the short-window limit
    sustained: DVFSPrediction          # one launch of a long run

    @property
    def mean_s(self) -> float:
        """Mean duration of the launches after the warm-up"""
        timed = self.durations_s[self.warmup:]
        return sum(timed) / len(timed)


def predict_run(program: Any, arch: Any, launches: int, warmup: int = 0, gap_s: float = 0.0,
                model: Optional[PowerModel] = None, **options: Any) -> RunPrediction:
    """``launches`` launches of a kernel after ``warmup`` others, starting from an idle GPU. ``options`` go to
    ``dvfs.predict``. Without a short-window calibration every launch runs at the sustained clock."""
    if launches < 1 or warmup < 0:
        raise ValueError("invalid run")
    model = model or PowerModel.load(arch_calibration(arch))
    sustained = predict(program, arch, model=model, **options)
    n = launches + warmup
    if model.p_fast_w is None:
        return RunPrediction((sustained.kernel_body_s,) * n, warmup, sustained, sustained)
    fast = predict(program, arch, model=model.short_window(), **options)
    return RunPrediction(run_times(model, fast.kernel_body_s, fast.power_w, sustained.kernel_body_s, sustained.power_w, n, gap_s),
                         warmup, fast, sustained)


def run_times(model: PowerModel, fast_s: float, fast_w: float, sustained_s: float, sustained_w: float, launches: int,
              gap_s: float = 0.0) -> Tuple[float, ...]:
    """``launch_times`` with the limits of ``model``; for kernels predicted elsewhere, e.g. distributed ones"""
    return launch_times(fast_s, fast_w, sustained_s, sustained_w, limit_w=model.p_set_w, idle_w=model.p_idle_w,
                        window_s=model.window_s, launches=launches, gap_s=gap_s)
