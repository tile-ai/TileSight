"""Export an ``AnalysisResult`` as Perfetto-loadable Chrome Trace JSON.

Model times are seconds; the trace uses microseconds, with every start and end rounded to a
whole nanosecond (Perfetto's own resolution) so that intervals that touch or nest in the model
still touch or nest in the trace.  Tracks:

* process ``<launch> spatial`` – one thread per SM slot with work units
  (only when the launch recorded a complete unit timeline).  With a unit
  pipeline (``unit_pipeline.py``) consecutive units of a slot overlap: a unit
  that starts before the previous one on its thread ends goes to an extra
  thread ``slot <s> · lane <j>``, and each unit carries its segments (lead /
  main_a / main_b / tail) as nested slices;
* process ``<launch> work unit [<group>]`` – one representative work unit:
  resource service intervals on ``res:<resource>`` threads and op
  completion intervals on ``actor:<actor>`` threads.  Intervals of one thread
  that overlap (the shared ports ``issue`` / ``lsu`` / ``lsu_global`` take no
  exclusive reservation; ops of one actor overlap in a pipeline) go to extra
  threads ``<thread> · lane <j>``: a Chrome-trace thread holds nested slices
  only.  Repeated periods are
  drawn up to ``max_periods`` times and then summarised by a marker carrying
  ``count``/``stride_s``/``omitted`` so no fake full timeline is produced.
* entries without a known start (no schedule witness) are emitted only as
  summary instants with cumulative service, never as timed bars.

Every service and completion slice carries the launch totals of its op in ``args``
(``op_report.py``: executions, the op's cumulative service on that resource and its part of
the launch's utilization of it, or its in-flight share), so selecting a slice in Perfetto
shows what the op costs over the whole kernel.  ``highlight`` (an ``op_metrics`` selector:
path, op id, family or pattern) adds, per work unit, one thread ``★ <op>`` sorted first with
the completion intervals of each named op, and a ``highlight`` instant on the launch thread
with their summed totals.  Slices are named after their op, so Perfetto's search (``/``)
also marks every slice of an op.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Tuple

from .op_report import op_metrics, op_table, select_ops
from .results import AnalysisResult, RegionGroupResult

def _ns(seconds: float) -> int:
    return int(round(seconds * 1.0e9))


def _instant(name: str, pid: int, tid: int, ts: float, args: Dict[str, Any]) -> Dict[str, Any]:
    return {"name": name, "ph": "i", "s": "t", "pid": pid, "tid": tid, "ts": _ns(ts) / 1.0e3, "args": args}


def _complete(name: str, pid: int, tid: int, start: float, end: float, args: Dict[str, Any], cat: str) -> Dict[str, Any]:
    begin = _ns(start)
    return {"name": name, "ph": "X", "cat": cat, "pid": pid, "tid": tid, "ts": begin / 1.0e3,
            "dur": (_ns(end) - begin) / 1.0e3, "args": args}


def _meta(pid: int, tid: Optional[int], name: str) -> Dict[str, Any]:
    if tid is None:
        return {"name": "process_name", "ph": "M", "pid": pid, "args": {"name": name}}
    return {"name": "thread_name", "ph": "M", "pid": pid, "tid": tid, "args": {"name": name}}


class _Tids:
    def __init__(self) -> None:
        self.map = {}  # type: Dict[str, int]
        self.ends = {}  # type: Dict[str, List[int]]

    def get(self, label: str) -> int:
        if label not in self.map:
            self.map[label] = len(self.map) + 1
        return self.map[label]

    def lane(self, label: str, start: float, end: float) -> int:
        """Thread of ``label`` for [start, end): the first of its lanes that is free at ``start``."""

        ends = self.ends.setdefault(label, [])
        begin = _ns(start)
        lane = next((j for j, last in enumerate(ends) if last <= begin), len(ends))
        if lane == len(ends):
            ends.append(_ns(end))
        else:
            ends[lane] = _ns(end)
        return self.get(label if lane == 0 else "%s \u00b7 lane %d" % (label, lane))


def _expand_repeats(base_ts: float, repeats, max_periods: int):
    """Yield (ts, omitted_after) for the explicit periods of nested repeats."""

    positions = [base_ts]
    omitted = 0
    for label, count, stride in reversed(repeats):
        drawn = min(count, max_periods)
        omitted += max(count - drawn, 0)
        positions = [p + i * stride for p in positions for i in range(drawn)]
    return positions, omitted


def _sort_first(pid: int, tid: int) -> Dict[str, Any]:
    return {"name": "thread_sort_index", "ph": "M", "pid": pid, "tid": tid, "args": {"sort_index": -1}}


def _group_events(
    group: RegionGroupResult, pid: int, tids: _Tids, events: List[Dict[str, Any]], max_periods: int,
    ops: Dict[str, Dict[str, Any]], pinned: Any,
) -> None:
    for op_id in pinned:                      # the highlight threads take the first thread ids
        if any(item.op_id == op_id and item.start_s is not None for item in group.completion_trace):
            events.append(_sort_first(pid, tids.get("\u2605 %s" % op_id)))
    totals = {}  # type: Dict[str, float]
    timed = []  # type: List[Tuple[str, float, float, str, Dict[str, Any], str]]
    for item in group.service_trace:
        repetitions = 1
        for _label, count, _stride in item.repeats:
            repetitions *= count
        totals[item.resource] = totals.get(item.resource, 0.0) + item.service_time_s * repetitions
        if item.offset_s is None:
            continue
        label = "res:%s" % item.resource
        tids.get(label)                       # threads keep the order of the trace; lanes are packed below
        positions, omitted = _expand_repeats(item.offset_s, item.repeats, max_periods)
        row = ops.get(item.op_id)
        args = {"path": item.path, "kind": "resource_service"}
        if row is not None and item.resource in row["service_s"]:
            args.update(op=row["ops"][0], op_executions=row["count"], op_service_s=row["service_s"][item.resource],
                        op_utilization=row["utilization"][item.resource],
                        op_service_share=row["service_share"][item.resource])
        timed.extend((label, ts, ts + item.service_time_s, item.op_id, args, "service") for ts in positions)
        if item.repeats:
            events.append(_instant(
                "%s periods" % item.op_id, pid, tids.get(label), item.offset_s,
                {
                    "repeats": [{"loop": l, "count": c, "stride_s": s} for l, c, s in item.repeats],
                    "drawn_periods": len(positions), "omitted_periods": omitted,
                    "note": "periods beyond drawn_periods are summarised, not drawn",
                },
            ))
    for item in group.completion_trace:
        if item.start_s is None:
            continue
        label = "actor:%s" % item.actor
        tids.get(label)
        positions, omitted = _expand_repeats(item.start_s, item.repeats, max_periods)
        row = ops.get(item.op_id)
        args = {"path": item.path, "kind": "completion"}
        if row is not None:
            args.update(op=row["ops"][0], op_executions=row["count"], op_in_flight_s=row["in_flight_s"],
                        op_in_flight_share=row["in_flight_share"])
        timed.extend((label, ts, ts + item.completion_latency_s, item.op_id, args, "completion") for ts in positions)
        if row is not None and item.op_id in pinned:
            focus = dict(args, kind="highlight", op_utilization=row["utilization"],
                         op_service_share=row["service_share"], op_traffic=row["traffic"])
            timed.extend(("\u2605 %s" % item.op_id, ts, ts + item.completion_latency_s, item.op_id, focus, "highlight")
                         for ts in positions)
    # in time order, so a thread takes a second lane only where its intervals really overlap
    for label, start, end, name, args, cat in sorted(timed, key=lambda entry: (_ns(entry[1]), _ns(entry[2]))):
        events.append(_complete(name, pid, tids.lane(label, start, end), start, end, args, cat))
    events.append(_instant(
        "summary", pid, tids.get("summary"), 0.0,
        {
            "total_s": group.total_s, "first_s": group.first_s, "steady_s": group.steady_s,
            "drain_s": group.drain_s, "strategy": group.strategy,
            "estimate_scope": group.estimate_scope,
            "cumulative_service_s": totals,
            "ii": None if group.ii is None else group.ii.to_dict(),
            "timed_bars": "only intervals with a known start are drawn",
        },
    ))


def perfetto_trace(result: AnalysisResult, *, max_periods: int = 8, highlight: Any = None) -> Dict[str, Any]:
    """Return the Chrome Trace JSON object for ``result`` (``highlight``: see the module docstring)."""

    events = []  # type: List[Dict[str, Any]]
    chosen = set(select_ops(result, highlight)) if highlight else set()
    provenance = dict(result.diagnostics.provenance)
    context = provenance.get("context", {}) if isinstance(provenance.get("context"), dict) else {}
    label = "calibrated_model" if context.get("label", "default") != "default" else "theoretical_model"
    pid = 0
    launch_start = 0.0
    for name, launch in result.launches.items():
        pid += 1
        launch_start += result.program.gap_before(name)
        events.append(_meta(pid, None, "%s spatial" % name))
        provenance_map = dict(launch.provenance)
        timeline = provenance_map.get("unit_timeline", ())
        complete = bool(provenance_map.get("unit_timeline_complete", False))
        segments = provenance_map.get("unit_segments", ())
        if len(segments) != len(timeline):
            segments = ()
        if complete and timeline:
            slots = len(launch.slot_completion_s)
            lane_ends = {}  # type: Dict[int, List[int]]
            extra = {}  # type: Dict[tuple, int]
            for position, (index, slot, group_id, start, end) in enumerate(timeline):
                ends = lane_ends.setdefault(slot, [])
                begin, finish = _ns(launch_start + start), _ns(launch_start + end)
                lane = next((j for j, last in enumerate(ends) if last <= begin), len(ends))
                if lane == len(ends):
                    ends.append(finish)
                else:
                    ends[lane] = finish
                if lane == 0:
                    tid = slot + 1
                else:
                    tid = extra.setdefault((slot, lane), slots + 1 + len(extra))
                events.append(_complete(
                    "%s#%d" % (group_id, index), pid, tid, launch_start + start, launch_start + end,
                    {"work_unit": index, "group": group_id}, "spatial",
                ))
                for segment, seg_start, seg_end in (segments[position] if segments else ()):
                    events.append(_complete(
                        segment, pid, tid, launch_start + seg_start, launch_start + seg_end,
                        {"work_unit": index, "segment": segment}, "unit_segment",
                    ))
            for slot in range(slots):
                events.append(_meta(pid, slot + 1, "slot %d" % slot))
            for (slot, lane), tid in extra.items():
                events.append(_meta(pid, tid, "slot %d · lane %d" % (slot, lane)))
        events.append(_instant(
            "launch summary", pid, 0, launch_start,
            {
                "kernel_body_s": launch.kernel_body_s, "total_s": launch.total_s,
                "waves": launch.waves, "slots": launch.slots, "work_units": launch.work_units,
                "spatial_scope": launch.spatial_scope,
                "unit_timeline_drawn": complete,
            },
        ))
        events.append(_meta(pid, 0, "launch"))
        rows = op_table(result, launch=name)
        ids = [row["ops"][0].rsplit("/", 1)[-1] for row in rows]
        ops = {op_id: row for op_id, row in zip(ids, rows) if ids.count(op_id) == 1}   # an id two loops share: no totals
        pinned = [op_id for op_id, row in ops.items() if row["ops"][0] in chosen]
        if pinned:
            events.append(_instant("highlight %s" % " + ".join(pinned), pid, 0, launch_start,
                                   op_metrics(result, [ops[op_id]["ops"][0] for op_id in pinned])))
        region = result.regions.get(name)
        if region is not None:
            for group in region.groups:
                pid += 1
                events.append(_meta(pid, None, "%s work unit [%s]" % (name, group.work_group_id)))
                tids = _Tids()
                _group_events(group, pid, tids, events, max_periods, ops, pinned)
                for label_name, tid in tids.map.items():
                    events.append(_meta(pid, tid, label_name))
        launch_start += launch.total_s
    return {
        "displayTimeUnit": "ns",
        "traceEvents": events,
        "metadata": {
            "tilesight_model": label,
            "model_version": result.model_version,
            "scenario": result.selected_scenario,
            "input_digest": result.input_digest,
            "units": "ts/dur in microseconds; args in seconds",
            "program_total_s": result.program.total_s,
            "work_unit_timelines": "relative to the work unit's own start (ts=0)",
        },
    }


def export_perfetto(result: AnalysisResult, path: str, *, max_periods: int = 8, highlight: Any = None) -> str:
    with open(path, "w") as handle:
        json.dump(perfetto_trace(result, max_periods=max_periods, highlight=highlight), handle)
    return path


__all__ = ["export_perfetto", "perfetto_trace"]
