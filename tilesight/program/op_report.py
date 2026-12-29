"""Totals of one op, or of a set of ops, over its launch: time, resource use and traffic.

``op_metrics(result, "load_K")`` answers "how much of this kernel is ``load_K``" from an
``AnalysisResult`` alone (no second analysis); ``op_table`` gives one such row per op and
``format_op_table`` prints the rows.  Ops overlap in a pipelined kernel, so there is no single
"share of the time"; the dict keeps three views apart:

* ``in_flight_s`` – executions x completion latency (start to completion), and
  ``in_flight_share`` = that over ``unit_time_s`` (sum over work units of the unit's own
  time): the part of a work unit's time during which the op is in flight.  The shares of
  overlapping ops add up to more than 1.
* ``service_s[r]`` – executions x the service the op takes from resource ``r`` at the share
  one work-unit slot has of it.  ``utilization[r]`` = that over ``slot_time_s`` (kernel body x
  concurrent slots): the op's part of the launch's utilization of ``r``; summed over the ops
  it is ``launch_utilization[r]``.  ``service_share[r]`` is the op's part of all service on
  ``r``.  The device-wide levels (``ddr``, ``l2``) give a slot of a partial tail wave a larger
  share, so their utilization is slightly low for a launch with a partial last wave.
* ``traffic`` – bytes per storage level and direction with the share within the launch
  (``OpResult.breakdown``), next to useful / executed FLOPs and bytes.

A selector names ops by path (``main/kv/load_K``), op id (``load_K``), op family (``gemm_QK``
for ``gemm_QK0`` and ``gemm_QK1``: the id without a trailing index or stage) or ``fnmatch``
pattern (``load_*``); several selectors, or one that matches several ops, give the sum.
"""

from __future__ import annotations

import fnmatch
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

from .results import AnalysisResult, OpResult

Selector = Union[str, Sequence[str]]


def op_family(name: str) -> str:
    """An op id without a trailing index or stage (``gemm_QK2``, ``tmem_ld_S_s1``): one colour, one selector."""

    return re.sub(r"(?:_?(?:s|wg|stage)?\d+)+$", "", name) or name


def select_ops(result: AnalysisResult, selector: Selector, *, launch: Optional[str] = None) -> Tuple[str, ...]:
    """Paths of the ops ``selector`` names, in program order (see the module docstring)."""

    wanted = [selector] if isinstance(selector, str) else list(selector)
    if not wanted:
        raise ValueError("select_ops: empty selector")
    candidates = [(path, op) for path, op in result.ops.items() if launch is None or op.launch == launch]
    chosen = set()
    for text in wanted:
        matches = []  # type: List[str]
        for rule in (lambda path, op: path == text,
                     lambda path, op: op.op_id == text,
                     lambda path, op: op_family(op.op_id) == text,
                     lambda path, op: fnmatch.fnmatchcase(path, text) or fnmatch.fnmatchcase(op.op_id, text)):
            matches = [path for path, op in candidates if rule(path, op)]
            if matches:
                break
        if not matches:
            raise KeyError("no op matches %r%s; ops: %s" % (
                text, "" if launch is None else " in launch %r" % launch, ", ".join(path for path, _op in candidates)))
        chosen.update(matches)
    return tuple(path for path, _op in candidates if path in chosen)


def launch_scope(result: AnalysisResult, name: str) -> Dict[str, Any]:
    """The denominators of one launch: slot time, work-unit time, service per resource and executed FLOPs."""

    launch = result.launches[name]
    service = {}  # type: Dict[str, float]
    for op in result.ops.values():
        if op.launch != name:
            continue
        for group in op.cost_groups:
            for resource, seconds in group.service_s:
                service[resource] = service.get(resource, 0.0) + seconds * group.count
    return {
        "launch": launch,
        "slot_time_s": launch.kernel_body_s * launch.slots,
        "unit_time_s": sum(group.count * group.per_unit_s for group in launch.groups),
        "service_s": service,
        "executed_flops": sum(op.executed_flops for op in result.ops.values() if op.launch == name),
    }


def _ratio(value: float, total: float) -> Optional[float]:
    return value / total if total > 0.0 else None


def summarise(ops: Sequence[OpResult], scope: Dict[str, Any]) -> Dict[str, Any]:
    """The ``op_metrics`` dict of ``ops`` (of one launch) against that launch's ``launch_scope``."""

    launch = scope["launch"]
    in_flight = 0.0
    service = {}  # type: Dict[str, float]
    for op in ops:
        for group in op.cost_groups:
            in_flight += group.completion_latency_s * group.count
            for resource, seconds in group.service_s:
                service[resource] = service.get(resource, 0.0) + seconds * group.count
    service = dict(sorted(service.items(), key=lambda item: (-item[1], item[0])))
    traffic = {}  # type: Dict[Tuple[str, str], List[Optional[float]]]
    for op in ops:
        for level, direction, amount, share in op.breakdown(scope="launch"):
            entry = traffic.setdefault((level, direction), [0.0, 0.0])
            entry[0] = None if entry[0] is None or amount is None else entry[0] + amount
            entry[1] = None if entry[1] is None or share is None else entry[1] + share
    executed_flops = sum(op.executed_flops for op in ops)
    return {
        "ops": [op.path for op in ops], "kinds": sorted({op.kind for op in ops}), "launch": launch.name,
        "count": sum(op.count for op in ops),
        "kernel_body_s": launch.kernel_body_s, "slots": launch.slots,
        "slot_time_s": scope["slot_time_s"], "unit_time_s": scope["unit_time_s"],
        "in_flight_s": in_flight, "in_flight_share": _ratio(in_flight, scope["unit_time_s"]),
        "service_s": service,
        "service_share": {name: _ratio(value, scope["service_s"].get(name, 0.0)) for name, value in service.items()},
        "utilization": {name: _ratio(value, scope["slot_time_s"]) for name, value in service.items()},
        "launch_utilization": {name: _ratio(scope["service_s"].get(name, 0.0), scope["slot_time_s"]) for name in service},
        "traffic": [{"level": level, "direction": direction, "bytes": amount, "share": share}
                    for (level, direction), (amount, share) in traffic.items() if amount is None or amount > 0.0],
        "useful_flops": sum(op.useful_flops for op in ops), "executed_flops": executed_flops,
        "flops_share": _ratio(executed_flops, scope["executed_flops"]),
        "useful_bytes": sum(op.useful_bytes for op in ops), "executed_bytes": sum(op.executed_bytes for op in ops),
    }


def op_metrics(result: AnalysisResult, selector: Selector, *, launch: Optional[str] = None) -> Dict[str, Any]:
    """Totals of the ops ``selector`` names over their launch (JSON-serializable; times in seconds).

    The ops must belong to one launch (``launch`` narrows an op id that several launches use).
    """

    paths = select_ops(result, selector, launch=launch)
    ops = [result.ops[path] for path in paths]
    launches = sorted({op.launch for op in ops})
    if len(launches) != 1:
        raise ValueError("op_metrics: %r spans the launches %s; pass launch=" % (selector, ", ".join(launches)))
    return summarise(ops, launch_scope(result, launches[0]))


def op_table(result: AnalysisResult, *, launch: Optional[str] = None) -> List[Dict[str, Any]]:
    """``op_metrics`` of every op (of ``launch``, or of the whole program), in program order."""

    scopes = {}  # type: Dict[str, Dict[str, Any]]
    rows = []
    for path, op in result.ops.items():
        if launch is not None and op.launch != launch:
            continue
        if op.launch not in scopes:
            scopes[op.launch] = launch_scope(result, op.launch)
        rows.append(summarise([op], scopes[op.launch]))
    return rows


def percent(value: Optional[float]) -> str:
    """``12.3%`` (``-`` for an unknown share)."""

    return "-" if value is None else "%.1f%%" % (100.0 * value)


def _size(amount: Optional[float]) -> str:
    if amount is None:
        return "?"
    for unit, scale in (("GB", 1e9), ("MB", 1e6), ("kB", 1e3)):
        if amount >= scale:
            return "%.3g %s" % (amount / scale, unit)
    return "%.0f B" % amount


def top_shares(shares: Dict[str, Optional[float]], limit: int = 4) -> str:
    """``tensor 28.5% · lsu 19.4%``: the largest ``limit`` shares of a resource -> ratio dict."""

    ranked = sorted(((value, name) for name, value in shares.items() if value), reverse=True)
    return " · ".join("%s %s" % (name, percent(value)) for value, name in ranked[:limit]) or "-"


def traffic_text(rows: Iterable[Dict[str, Any]], limit: int = 4) -> str:
    """``ddr read 17.7 MB (34.6%) · l2 read ...``: the first ``limit`` traffic rows of an ``op_metrics`` dict,
    in the order of the memory hierarchy (DRAM first)."""

    return " · ".join("%s %s %s (%s)" % (row["level"], row["direction"], _size(row["bytes"]), percent(row["share"]))
                      for row in list(rows)[:limit]) or "-"


def format_op_table(rows: Sequence[Dict[str, Any]]) -> str:
    """A plain-text table of ``op_table`` / ``op_metrics`` rows."""

    header = ("op", "count", "in flight", "utilization (of the launch's slot time)", "traffic (share of the launch)")
    body = [("+".join(path.rsplit("/", 1)[-1] for path in row["ops"]), str(row["count"]),
             percent(row["in_flight_share"]), top_shares(row["utilization"]), traffic_text(row["traffic"], 3))
            for row in rows]
    widths = [max(len(line[i]) for line in [header] + body) for i in range(len(header))]
    lines = ["  ".join(cell.ljust(width) for cell, width in zip(line, widths)).rstrip() for line in [header] + body]
    return "\n".join([lines[0], "  ".join("-" * width for width in widths)] + lines[1:])


__all__ = ["format_op_table", "op_family", "op_metrics", "op_table", "select_ops", "top_shares", "traffic_text"]
