"""Budgeted screening of persistent multicast schedules for one problem."""
from dataclasses import dataclass
import math
from typing import Iterable, Tuple


@dataclass(frozen=True)
class ScheduleCandidate:
    """Predicted times at the same solved clock, excluding launch overhead."""
    index: int
    tile: Tuple[int, int, int]
    stages: int
    comm_sms: int
    fused_s: float
    compute_s: float

    def __post_init__(self):
        if (type(self.index) is not int or not isinstance(self.tile, tuple) or len(self.tile) != 3
                or any(type(x) is not int or x <= 0 for x in (*self.tile, self.stages, self.comm_sms))
                or not 0 < self.compute_s <= self.fused_s or not math.isfinite(self.fused_s)):
            raise ValueError("invalid multicast candidate")


def shortlist(candidates: Iterable[ScheduleCandidate], budget: int) -> Tuple[int, ...]:
    """Return candidate indices without accessing any measured runtime.

    All candidates must implement the same work and producer on the same device.
    Retain the fastest predicted fusion and hedge row timing uncertainty with
    the fastest compute path at that producer allocation. Give each distinct
    tile/stage/SM allocation a turn before taking more swizzles. For exactly
    equal predictions prefer greater buffering in an already resident launch.
    """
    rows = list(candidates)
    if type(budget) is not int or not 1 <= budget <= len(rows):
        raise ValueError("budget must be between 1 and the number of candidates")
    if len({r.index for r in rows}) != len(rows):
        raise ValueError("indices must be unique within a search space")
    rows.sort(key=lambda r: (r.fused_s, -r.stages, r.index))
    first = rows[0]
    alternate = min((r for r in rows if r.comm_sms == first.comm_sms),
                    key=lambda r: (r.compute_s, r.fused_s, -r.stages, r.index))
    reps = {}
    for r in rows:
        reps.setdefault((r.tile, r.stages, r.comm_sms), r)
    order = dict.fromkeys(r.index for r in (first, alternate, *reps.values(), *rows))
    return tuple(order)[:budget]
