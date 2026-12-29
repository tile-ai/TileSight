"""Spatial dispatch of work units onto SM slots (list scheduling, persistent partitions, unit pipelines)."""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from ..core.errors import ModelingError
from .contract import Persistent, UnitPipeline
from .unit_pipeline import SlotPipeline, UnitProfile, describe

MAX_RECORDED_UNITS = 4096


class SpatialError(ModelingError):
    pass


@dataclass(frozen=True)
class SpatialResult:
    kernel_body_s: float
    slot_completion_s: Tuple[float, ...]
    critical_unit: Optional[int]
    critical_group: Optional[str]
    waves: int
    tail_work_units: int
    scope: str
    scheduler: str
    unit_timeline: Tuple[Tuple[int, int, str, float, float], ...] = field(default_factory=tuple)
    timeline_complete: bool = True
    # with a unit pipeline: the (segment, start, end) of each unit of unit_timeline, in the same order
    unit_segments: Tuple[Tuple[Tuple[str, float, float], ...], ...] = field(default_factory=tuple)


def _profiles(cost_by_group: Mapping[str, float],
              profiles: Optional[Mapping[str, UnitProfile]]) -> Dict[str, UnitProfile]:
    out = {group_id: UnitProfile.single(cost) for group_id, cost in cost_by_group.items()}
    out.update(profiles or {})
    return out


def list_schedule(
    group_ids: Sequence[str],
    cost_by_group: Mapping[str, float],
    slots: int,
    tail_units: int = 0,
    tail_cost_by_group: Optional[Mapping[str, float]] = None,
    pipeline: Optional[UnitPipeline] = None,
    profiles: Optional[Mapping[str, UnitProfile]] = None,
    sharing: str = "older_first",
) -> SpatialResult:
    """Assign each work unit (in dispatch order) to the earliest available slot.

    With ``tail_units`` the last ``tail_units`` work units form the partial final
    wave: they start only after every earlier unit has finished (static dispatch
    launches wave by wave), take their cost from ``tail_cost_by_group`` and do not
    overlap each other.  With a ``pipeline`` (``unit_pipeline.py``) the units of a
    slot overlap by segments (``profiles``, default: one main part per unit) and a
    slot is available at its last unit's producer-free point (``producer_prefetch``)
    or once all its units have finished; ``sharing`` is how overlapping segments share a resource
    (``Options.unit_sharing``).
    """

    if slots <= 0:
        raise SpatialError("list scheduling needs at least one slot")
    total = len(group_ids)
    if total == 0:
        raise SpatialError("launch has no work units")
    if tail_units and tail_cost_by_group is None:
        raise SpatialError("tail_units needs tail_cost_by_group")
    tail_begin = total - tail_units if tail_units else total
    lanes = min(slots, total)
    heap = [(0.0, slot) for slot in range(lanes)]
    heapq.heapify(heap)
    completion = [0.0] * lanes
    spans = []  # type: List[Tuple[int, int, str, float, float]]
    segments = []  # type: List[Tuple[Tuple[str, float, float], ...]]
    if pipeline is None:
        for index in range(tail_begin):
            group_id = group_ids[index]
            start, slot = heapq.heappop(heap)
            end = start + cost_by_group[group_id]
            completion[slot] = end
            heapq.heappush(heap, (end, slot))
            spans.append((index, slot, group_id, start, end))
    else:
        by_group = _profiles(cost_by_group, profiles)
        pipes = [SlotPipeline(pipeline, sharing=sharing) for _ in range(lanes)]
        placed = []  # type: List[Tuple[int, int, str, int]]
        for index in range(tail_begin):
            group_id = group_ids[index]
            _ready, slot = heapq.heappop(heap)
            placed.append((index, slot, group_id, pipes[slot].unit_count))
            heapq.heappush(heap, (pipes[slot].append(by_group[group_id]), slot))
        completion = [pipe.finish() for pipe in pipes]
        spans = [(index, slot, group_id) + pipes[slot].unit_span(k) for index, slot, group_id, k in placed]
        segments = [pipes[slot].segment_spans(k) for _index, slot, _group_id, k in placed]
    if tail_units:
        barrier = max(completion)
        heap = [(barrier, slot) for slot in range(lanes)]
        heapq.heapify(heap)
        for index in range(tail_begin, total):
            group_id = group_ids[index]
            start, slot = heapq.heappop(heap)
            end = start + tail_cost_by_group[group_id]
            completion[slot] = end
            heapq.heappush(heap, (end, slot))
            spans.append((index, slot, group_id, start, end))
            if pipeline is not None:   # the partial last wave runs alone after the barrier
                segments.append((("tail_wave", start, end),))
    critical, timeline, record = _critical_and_timeline(spans, total)
    waves = (total + slots - 1) // slots
    scope = "list_schedule_tail_active_sms" if tail_units else "list_schedule_full_wave_costs"
    if pipeline is not None:
        scope += "+" + describe(pipeline, sharing)
    return SpatialResult(
        kernel_body_s=max(completion),
        slot_completion_s=tuple(completion),
        critical_unit=critical[1],
        critical_group=critical[2],
        waves=waves,
        tail_work_units=total % slots,
        scope=scope,
        scheduler="static_dispatch",
        unit_timeline=timeline,
        timeline_complete=record,
        unit_segments=tuple(segments) if record else tuple(),
    )


def _critical_and_timeline(spans: Sequence[Tuple[int, int, str, float, float]], total: int) -> Tuple[
        Tuple[float, Optional[int], Optional[str]], Tuple[Tuple[int, int, str, float, float], ...], bool]:
    critical = (0.0, None, None)  # type: Tuple[float, Optional[int], Optional[str]]
    for index, _slot, group_id, _start, end in spans:
        if end > critical[0]:
            critical = (end, index, group_id)
    record = total <= MAX_RECORDED_UNITS
    return critical, (tuple(spans) if record else tuple()), record


def persistent_schedule(
    group_ids: Sequence[str],
    cost_by_group: Mapping[str, float],
    persistent: Persistent,
    slots: int,
    pipeline: Optional[UnitPipeline] = None,
    profiles: Optional[Mapping[str, UnitProfile]] = None,
    sharing: str = "older_first",
) -> SpatialResult:
    """Each persistent CTA executes its explicit partition in order (optionally as a unit pipeline)."""

    total = len(group_ids)
    persistent.validate_coverage(total)
    if persistent.cta_count > slots:
        raise SpatialError(
            "persistent scheduler declares %d CTAs but only %d slots are resident"
            % (persistent.cta_count, slots)
        )
    by_group = _profiles(cost_by_group, profiles) if pipeline is not None else {}
    completion = []
    spans = []  # type: List[Tuple[int, int, str, float, float]]
    segments = []  # type: List[Tuple[Tuple[str, float, float], ...]]
    for cta, part in enumerate(persistent.partitions):
        indices = [index for begin, end in part for index in range(begin, end)]
        if pipeline is None:
            clock = 0.0
            for index in indices:
                start, clock = clock, clock + cost_by_group[group_ids[index]]
                spans.append((index, cta, group_ids[index], start, clock))
            completion.append(clock)
            continue
        pipe = SlotPipeline(pipeline, sharing=sharing)
        for index in indices:
            pipe.append(by_group[group_ids[index]])
        completion.append(pipe.finish())
        spans.extend((index, cta, group_ids[index]) + pipe.unit_span(k) for k, index in enumerate(indices))
        segments.extend(pipe.segment_spans(k) for k in range(len(indices)))
    critical, timeline, record = _critical_and_timeline(spans, total)
    return SpatialResult(
        kernel_body_s=max(completion),
        slot_completion_s=tuple(completion),
        critical_unit=critical[1],
        critical_group=critical[2],
        waves=1,
        tail_work_units=0,
        scope="persistent_partition_full_wave_costs" + ("+" + describe(pipeline, sharing) if pipeline is not None else ""),
        scheduler="persistent",
        unit_timeline=timeline,
        timeline_complete=record,
        unit_segments=tuple(segments) if record else tuple(),
    )


__all__ = ["MAX_RECORDED_UNITS", "SpatialError", "SpatialResult", "list_schedule", "persistent_schedule"]
