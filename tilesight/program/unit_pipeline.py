"""Consecutive work units on one SM: segments, overlap rules and shared resources.

A unit's own schedule (length ``U``) is cut into four consecutive segments:

* ``lead``   ``[0, h)``: the producer's leading loads before the first other op (the analysis ``fill``);
* ``main_a`` ``[h, p)`` and ``main_b`` ``[p, U - t)``, split at the producer-free point ``p``: the end of the unit's
  last global load on its engine, after which its producer can load the next unit;
* ``tail``   ``[U - t, U)``: the drain of the last iterations and the epilogue (the analysis ``tail``).

Each segment carries its demand rate on every resource of the SM: the service of the unit's resource trace inside
the segment divided by its length.  Trace entries without a known start (a loop body without a periodic witness)
are spread evenly over ``[h, U - t)``; when a global load is one of them, its end is unknown and ``p = U - t``.  A
unit alone never asks more than 1 of a resource, since its own schedule already respects the capacities.

``SlotPipeline`` runs the units of one SM in order under a ``UnitPipeline`` (``record=True`` keeps the
speed of every active segment over time in ``history``, for ``unit_swimlane``):

* unit ``k``'s lead starts once unit ``k-1`` has passed its producer-free point (``producer_prefetch``), else once
  every earlier unit has finished;
* its main part starts after its lead, after unit ``k-1``'s main part (one main stream per SM) and after the tail of
  unit ``k - accumulators``;
* its tail starts after its main part and after unit ``k-1``'s tail (one epilogue stream per SM).

Segments of different units that run at the same time share every resource (capacity 1, the SM's share), by one of
two policies (``Options.unit_sharing``):

* ``"older_first"`` (default): segments in unit order, the earliest first; each takes min(demand, what is left) of
  every resource it uses, progresses at the smallest taken / demanded ratio, and its actual use (demand x speed) is
  subtracted before the next one.  The earliest segment always runs at full speed; a later one may wait (speed 0).
  Requests issued earlier are served first.
* ``"fair"``: max-min fair shares of every resource (demands below the fair share are served in full, the rest
  split what is left); a segment progresses at the smallest allocated / demanded ratio.

Either way no resource is used beyond its capacity.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .contract import UnitPipeline

SEGMENTS = ("lead", "main_a", "main_b", "tail")
SHARING = ("older_first", "fair")
LEAD, MAIN_A, MAIN_B, TAIL = range(len(SEGMENTS))
_EPS = 1.0e-15

Rates = Tuple[Tuple[str, float], ...]


@dataclass(frozen=True)
class UnitProfile:
    """One unit's four segments: ``bounds_s`` = (0, h, p, U - t, U), ``rates`` = per segment ((resource, rate), ...)."""

    bounds_s: Tuple[float, float, float, float, float]
    rates: Tuple[Rates, Rates, Rates, Rates]

    @property
    def total_s(self) -> float:
        return self.bounds_s[-1]

    @property
    def lengths_s(self) -> Tuple[float, ...]:
        b = self.bounds_s
        return tuple(b[i + 1] - b[i] for i in range(len(SEGMENTS)))

    @classmethod
    def build(cls, total_s: float, lead_s: float = 0.0, tail_s: float = 0.0,
              producer_free_s: Optional[float] = None,
              rates: Optional[Mapping[str, Mapping[str, float]]] = None) -> "UnitProfile":
        """A profile from its segment bounds (``producer_free_s`` defaults to ``U - t``) and per-segment rates."""

        h = min(max(lead_s, 0.0), total_s)
        m_end = max(h, total_s - max(tail_s, 0.0))
        p = m_end if producer_free_s is None else min(max(producer_free_s, h), m_end)
        rates = rates or {}
        unknown = set(rates) - set(SEGMENTS)
        if unknown:
            raise ValueError("unknown unit segments %s (expected %s)" % (sorted(unknown), ", ".join(SEGMENTS)))
        return cls((0.0, h, p, m_end, total_s), tuple(
            tuple(sorted((r, min(1.0, float(v))) for r, v in rates.get(name, {}).items() if v > 0.0))
            for name in SEGMENTS))

    @classmethod
    def single(cls, total_s: float) -> "UnitProfile":
        """A unit without segment information: one main part, so nothing overlaps it."""

        return cls.build(total_s)

    def to_dict(self) -> Dict[str, Any]:
        return {"bounds_s": list(self.bounds_s),
                "rates": {name: dict(rates) for name, rates in zip(SEGMENTS, self.rates)}}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "UnitProfile":
        bounds = tuple(float(value) for value in data["bounds_s"])
        rates = data.get("rates", {})
        return cls(bounds, tuple(tuple(sorted((r, float(v)) for r, v in rates.get(name, {}).items()))
                                 for name in SEGMENTS))


def _occurrences(trace: Iterable[Any]) -> Tuple[List[Tuple[str, str, float, float]], Dict[Tuple[str, str], float]]:
    """Positioned service intervals (phase, resource, start, service), and the total service of the entries without a
    start by (phase, resource)."""

    positioned = []  # type: List[Tuple[str, str, float, float]]
    unplaced = defaultdict(float)  # type: Dict[Tuple[str, str], float]
    for item in trace:
        if item.offset_s is None:
            unplaced[(item.phase, item.resource)] += item.total_service_s
            continue
        starts = [item.offset_s]
        for repeat in item.repeats:
            starts = [s + i * repeat.stride_s for s in starts for i in range(repeat.count)]
        positioned.extend((item.phase, item.resource, s, item.service_time_s) for s in starts)
    return positioned, dict(unplaced)


def unit_profile(evaluation: Any, fill_s: float, tail_s: float, load_engines: Mapping[str, str]) -> UnitProfile:
    """The four segments of one unit from its evaluation (``load_engines``: global-load phase -> its engine)."""

    total = evaluation.total_s
    h = min(max(fill_s, 0.0), total)
    m_end = max(h, total - max(tail_s, 0.0))
    positioned, unplaced = _occurrences(evaluation.resource_trace)
    ends = [start + service for phase, resource, start, service in positioned if load_engines.get(phase) == resource]
    if not ends or any(load_engines.get(phase) == resource for phase, resource in unplaced):
        p = m_end                   # a global load without a known start (resource_ii loop body) may end at U - t
    else:
        p = min(max(max(ends), h), m_end)
    bounds = (0.0, h, p, m_end, total)
    services = [defaultdict(float) for _ in SEGMENTS]  # type: List[Dict[str, float]]
    for _phase, resource, start, service in positioned:
        for i in range(len(SEGMENTS)):
            overlap = min(start + service, bounds[i + 1]) - max(start, bounds[i])
            if overlap > 0.0:
                services[i][resource] += overlap
    lo, hi = (h, m_end) if m_end > h else (0.0, total)
    for (_phase, resource), amount in unplaced.items():
        for i in range(len(SEGMENTS)):
            overlap = min(bounds[i + 1], hi) - max(bounds[i], lo)
            if overlap > 0.0:
                services[i][resource] += amount * overlap / (hi - lo)
    rates = []
    for i in range(len(SEGMENTS)):
        length = bounds[i + 1] - bounds[i]
        rates.append(tuple(sorted((r, min(1.0, s / length)) for r, s in services[i].items() if s > 0.0))
                     if length > 0.0 else ())
    return UnitProfile(bounds, tuple(rates))


def _water_fill(demands: Mapping[Any, float], capacity: float = 1.0) -> Dict[Any, float]:
    """Max-min fair shares of ``capacity``: demands below the fair share get them in full, the rest split the remainder."""

    alloc = {}
    left, order = capacity, sorted(demands.items(), key=lambda item: item[1])
    for index, (key, demand) in enumerate(order):
        alloc[key] = min(demand, left / (len(order) - index))
        left -= alloc[key]
    return alloc


def segment_limits(active: Mapping[Any, Rates], sharing: str = "older_first") -> Dict[Any, Tuple[float, Optional[str]]]:
    """(speed, limiting resource or None) of each active segment (``active``: key -> ((resource, rate), ...)).

    ``sharing="older_first"``: keys in sorted order (a unit pipeline's keys are (unit, segment), so the earlier unit
    first) each take min(demand, what is left) of every resource and use demand x speed of it.
    ``sharing="fair"``: every resource is shared max-min fairly among the segments that use it.
    A segment progresses at the smallest taken / demanded ratio over its resources.
    """

    if sharing == "older_first":
        left = defaultdict(lambda: 1.0)  # type: Dict[str, float]
        out = {}  # type: Dict[Any, Tuple[float, Optional[str]]]
        for key in sorted(active):
            speed, limit = 1.0, None
            for resource, rate in active[key]:
                if rate > 0.0 and max(left[resource], 0.0) / rate < speed:
                    speed, limit = max(left[resource], 0.0) / rate, resource
            for resource, rate in active[key]:
                left[resource] -= rate * speed
            out[key] = (speed, limit)
        return out
    if sharing != "fair":
        raise ValueError("unit sharing %r: one of %s" % (sharing, ", ".join(SHARING)))
    limits = {key: (1.0, None) for key in active}  # type: Dict[Any, Tuple[float, Optional[str]]]
    by_resource = defaultdict(dict)  # type: Dict[str, Dict[Any, float]]
    for key, rates in active.items():
        for resource, rate in rates:
            if rate > 0.0:
                by_resource[resource][key] = rate
    for resource in sorted(by_resource):
        demands = by_resource[resource]
        if len(demands) < 2 or sum(demands.values()) <= 1.0 + 1.0e-12:
            continue
        for key, share in _water_fill(demands).items():
            ratio = share / demands[key]
            if ratio < limits[key][0]:
                limits[key] = (ratio, resource)
    return limits


def segment_speeds(active: Mapping[Any, Rates], sharing: str = "older_first") -> Dict[Any, float]:
    """Progress speed of each active segment (``segment_limits`` without the resource)."""

    return {key: speed for key, (speed, _resource) in segment_limits(active, sharing).items()}


class SlotPipeline:
    """The units of one SM in order (see the module docstring)."""

    def __init__(self, pipeline: UnitPipeline, start_s: float = 0.0, record: bool = False,
                 sharing: str = "older_first") -> None:
        if sharing not in SHARING:
            raise ValueError("unit sharing %r: one of %s" % (sharing, ", ".join(SHARING)))
        self.pipeline = pipeline
        self.sharing = sharing
        self.record = record
        self.history = []                       # type: List[Tuple[float, float, Tuple[Tuple[int, int, float], ...]]]
        self.now = start_s
        self.ready_s = start_s                  # earliest start of the next unit's lead
        self.profiles = []                      # type: List[UnitProfile]
        self.release_s = []                     # type: List[float]
        self.starts = []                        # type: List[List[Optional[float]]]
        self.ends = []                          # type: List[List[Optional[float]]]
        self._open = 0                          # every unit before this one has finished
        self._remaining = {}                    # type: Dict[Tuple[int, int], float]

    @property
    def unit_count(self) -> int:
        return len(self.profiles)

    def append(self, profile: UnitProfile, earliest_s: float = 0.0) -> float:
        """Add the next unit (its lead starts no earlier than ``earliest_s``); returns the new ``ready_s``.

        ``ready_s`` is when the slot can take another unit: the new unit's producer-free point with
        ``producer_prefetch``, else the end of every unit so far.
        """

        k = len(self.profiles)
        self.profiles.append(profile)
        self.release_s.append(max(earliest_s, self.ready_s))
        self.starts.append([None] * len(SEGMENTS))
        self.ends.append([None] * len(SEGMENTS))
        if self.pipeline.producer_prefetch:
            self._run(lambda: self.ends[k][MAIN_A] is not None)
        else:
            self._run(self._all_done)
        self.ready_s = self.now
        return self.ready_s

    def finish(self) -> float:
        """Run every remaining segment; returns the time the last one ends."""

        self._run(self._all_done)
        return max((ends[TAIL] for ends in self.ends), default=self.now)

    def unit_span(self, k: int) -> Tuple[float, float]:
        """(start of the lead, end of the tail) of unit ``k`` (after ``finish``)."""

        return self.starts[k][LEAD], self.ends[k][TAIL]

    def segment_spans(self, k: int) -> Tuple[Tuple[str, float, float], ...]:
        """(segment, start, end) of unit ``k``'s non-empty segments (after ``finish``)."""

        return tuple((SEGMENTS[i], self.starts[k][i], self.ends[k][i]) for i in range(len(SEGMENTS))
                     if self.ends[k][i] > self.starts[k][i])

    # -- simulation --------------------------------------------------------------------------------------

    def _all_done(self) -> bool:
        while self._open < len(self.ends) and self.ends[self._open][TAIL] is not None:
            self._open += 1
        return self._open == len(self.ends)

    def _can_start(self, k: int, segment: int) -> bool:
        ends = self.ends
        if segment == LEAD:
            return self.now >= self.release_s[k] - _EPS
        if ends[k][segment - 1] is None:
            return False
        if segment == MAIN_A:
            back = k - self.pipeline.accumulators
            return (k == 0 or ends[k - 1][MAIN_B] is not None) and (back < 0 or ends[back][TAIL] is not None)
        if segment == TAIL:
            return k == 0 or ends[k - 1][TAIL] is not None
        return True

    def _start_ready(self) -> None:
        self._all_done()                        # advances the first open unit
        changed = True
        while changed:
            changed = False
            for k in range(self._open, len(self.ends)):
                for segment in range(len(SEGMENTS)):
                    if self.ends[k][segment] is not None:
                        continue
                    if (k, segment) in self._remaining or not self._can_start(k, segment):
                        break
                    self.starts[k][segment] = self.now
                    length = self.profiles[k].lengths_s[segment]
                    if length > _EPS:
                        self._remaining[(k, segment)] = length
                        break
                    self.ends[k][segment] = self.now
                    changed = True

    def _run(self, done: Callable[[], bool]) -> None:
        while True:
            self._start_ready()
            if done():
                return
            future = [self.release_s[k] for k in range(self._open, len(self.ends))
                      if self.starts[k][LEAD] is None and self.release_s[k] > self.now]
            if not self._remaining:
                if not future:
                    raise RuntimeError("unit pipeline stalled")       # pragma: no cover - the rules always progress
                self.now = min(future)
                continue
            speeds = segment_speeds({key: self.profiles[key[0]].rates[key[1]] for key in self._remaining},
                                    self.sharing)
            # the earliest segment always progresses (older_first) or every one does (fair)
            step = min(self._remaining[key] / speeds[key] for key in self._remaining if speeds[key] > 0.0)
            if future:
                step = min(step, min(future) - self.now)
            if self.record:     # (from, to, ((unit, segment, speed), ...)) of every interval with active segments
                self.history.append((self.now, self.now + step,
                                     tuple(sorted((k, seg, speeds[(k, seg)]) for k, seg in self._remaining))))
            self.now += step
            for key in list(self._remaining):
                self._remaining[key] -= speeds[key] * step
                if self._remaining[key] <= 1.0e-12 * max(1.0e-6, self.now):
                    del self._remaining[key]
                    self.ends[key[0]][key[1]] = self.now


def describe(pipeline: UnitPipeline, sharing: Optional[str] = None) -> str:
    return "unit_pipeline(%s, accumulators=%d%s)" % (
        "producer_prefetch" if pipeline.producer_prefetch else "no_prefetch", pipeline.accumulators,
        "" if sharing is None else ", %s" % sharing)


__all__ = ["SEGMENTS", "SHARING", "SlotPipeline", "UnitProfile", "describe", "segment_limits", "segment_speeds", "unit_profile"]
