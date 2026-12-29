"""Swimlane (timing-diagram) view of one periodic loop schedule as a self-contained HTML page.

``swimlane_data`` analyzes a program and returns, for one (loop, work group) – by default
the one with the largest selected II, as ``periodic_diagnostics.explain_loop`` picks it –
the steady-state schedule of the II endpoint the analysis selected, or of both endpoints:
II, best/worst, the resource / recurrence / credit lower bounds, the per-iteration totals
of the shared ports, trip count, kernel and program totals, every phase with its actor,
start, completion latency, window label and exclusive reservations, and the critical
cycle.  The dict is JSON-serializable; times are seconds.

``render_html`` draws one or several schedules (best vs worst, two programs, ...) on one
page with a selector: a lane per actor (each op from start to completion; ops of one actor
that overlap take sub-rows), then a lane per exclusive resource (its reservations), over
``periods`` steady-state periods with the II boundaries and window labels.  The shared
ports (``issue``, ``lsu``, ``lsu_global``) take no reservation and are not drawn; their
totals enter the resource bound.  CSS, JavaScript and SVG are inline (no network access).
``perfetto.export_perfetto`` is the view of a whole work unit.

Every schedule also carries ``op_metrics``: per op of the launch, what one iteration takes
(in flight and service on each resource, as a share of the II; traffic) and its totals over
the launch (``op_report.py``: executions, in-flight share of the work-unit time, utilization
per resource, traffic shares), drawn as a table under the chart.  ``highlight`` names ops
(``op_report.select_ops``: path, op id, family or pattern) to pin: their bars stay lit, the
other bars are dimmed, and a panel gives their summed totals; on the page a click on a bar
or a table row pins or unpins an op.

Windows: witness starts are per logical iteration (phase ``p`` of iteration ``i`` starts
at ``phase_starts[p] + i * ii``).  A window is one pass through the loop body in source
order and holds phase ``p`` of iteration ``window + iteration_offset[p]``; ``start_s`` is
the start in window 0, ``phase_starts[p] + iteration_offset[p] * ii``, less the earliest
of them.  Critical-cycle iteration distances stay per logical iteration, as reported.

    python -m tilesight.program.swimlane --example fa3_ws_program \\
        --arch h200 --kw head_dim=64 --both-endpoints --highlight gemm_QK -o fa3_ws_d64.html
"""

from __future__ import annotations

import argparse
import ast
import html
import math
from dataclasses import replace
from importlib import import_module
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from ..core import native_executor
from .op_report import (format_op_table, launch_scope, op_family, percent, select_ops, summarise, top_shares,
                        traffic_text)
from .options import Context, Options
from .traffic import LEVEL_FIELDS
from .periodic_diagnostics import capture_periodic_dags, explain_loop, witness_report

FORMAT = "tilesight.swimlane/1"
_MODES = {"best": "periodic_best", "worst": "periodic_worst"}
# resource lanes: compute, registers and on-chip memory, engines, then the memory hierarchy
_RESOURCE_ORDER = ("tensor", "cuda", "fma", "alu", "sfu", "register", "smem", "tmem", "ldst", "tma",
                   "l1_5", "l2", "ddr")
_UNRESOLVED = "(no op)"


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def _explain(program: Any, arch: Any, options: Any, context: Any, loop: Optional[str],
             group: Optional[str]) -> Tuple[Any, Dict[str, Any], Any, Any]:
    """``explain_loop`` plus the PeriodicDAG and envelope its witness was solved with."""

    with capture_periodic_dags() as captured:
        explained = explain_loop(program, arch, options=options, context=context, loop=loop, group=group)
    report = explained["witness"]
    if report is None:
        raise ValueError("swimlane: %s" % explained["note"])
    for dag, envelope in captured:
        if native_executor.periodic_dag_digest(dag) == report["periodic_dag_digest"]:
            return explained["result"], report, dag, envelope
    raise RuntimeError("the PeriodicDAG of %s / %s was not captured" % (report["loop"], report["work_group"]))


def _loop_ops(program: Any, launch: str, loop_id: str) -> Tuple[Dict[str, Any], List[str]]:
    """The ops of one loop body by op id (a phase is named after its op) and the body's actors in order."""

    owner = program.launch(launch)
    ops = {site.op.op_id: site.op for site in owner.op_sites()
           if site.chain and site.chain[-1] == (loop_id, "body")}
    return ops, [actor.name for actor in getattr(owner.loop(loop_id).body, "actors", ())]


def _resource_key(name: str) -> Tuple[int, str]:
    return (_RESOURCE_ORDER.index(name), "") if name in _RESOURCE_ORDER else (len(_RESOURCE_ORDER), name)


def _op_rows(result: Any, dag: Any, path: str, launch: str, group_id: str, ii: float,
             totals: bool) -> List[Dict[str, Any]]:
    """One row per op of ``launch``: one iteration of the drawn schedule of loop ``path`` (``None`` for an op
    outside its body), and the launch totals (``op_metrics``)."""

    phases = {phase.name: phase for phase in dag.phases}
    scope = launch_scope(result, launch) if totals else None
    rows = []
    for op_path, op in result.ops.items():
        if op.launch != launch:
            continue
        phase = phases.get(op.op_id) if op_path.rsplit("/", 1)[0] == path else None
        once = None
        if phase is not None:
            costs = [group for group in op.cost_groups if group.key.work_group_id == group_id and group.count]
            cost = next((group for group in costs if group.key.wave_kind == "full"), costs[0] if costs else None)
            service = dict(cost.service_s) if cost is not None else {
                use.resource: use.service_time for use in phase.resources}
            traffic = cost.traffic_per_execution if cost is not None else None
            once = {
                "in_flight_s": phase.latency, "in_flight_share": phase.latency / ii,
                "service_s": service, "service_share": {name: value / ii for name, value in service.items()},
                "traffic": [] if traffic is None else [
                    {"level": level, "direction": direction, "bytes": traffic.value(field)}
                    for level, read, write in LEVEL_FIELDS for direction, field in (("read", read), ("write", write))
                    if traffic.value(field)],
            }
        rows.append({"name": op.op_id, "path": op_path, "kind": op.kind, "per_iteration": once,
                     "launch": None if scope is None else summarise([op], scope)})
    return rows


def _schedule(program: Any, result: Any, report: Mapping[str, Any], dag: Any, *, path: str, group_id: str,
              label: str, arch_name: str, ii_mode: Optional[str], totals: bool, notes: List[str],
              highlight: Any = None) -> Dict[str, Any]:
    region = result.regions[path]
    ops, actor_order = _loop_ops(program, region.launch, path.rsplit("/", 1)[-1])
    ii = report["ii_s"]
    starts = {phase.name: report["phase_starts_s"][phase.name] + phase.iteration_offset * ii for phase in dag.phases}
    origin = min(starts.values())
    phases = []
    for phase in dag.phases:
        op = ops.get(phase.name)
        phases.append({
            "name": phase.name, "actor": None if op is None else op.actor,
            "derived": op is not None and "derived" in dict(op.metadata),
            "start_s": starts[phase.name] - origin, "latency_s": phase.latency,
            "iteration_offset": phase.iteration_offset,
            "uses": [{"resource": use.resource, "offset_s": use.offset, "service_s": use.service_time}
                     for use in phase.resources],
        })
    unresolved = [item["name"] for item in phases if item["actor"] is None]
    if unresolved:
        notes = notes + ["no op of %s for phases %s: drawn on the lane %s" % (path, ", ".join(unresolved), _UNRESOLVED)]
    present = {item["actor"] for item in phases if item["actor"] is not None}
    cycle = report["critical_cycle"]
    rows = _op_rows(result, dag, path, region.launch, group_id, ii, totals)
    pinned = set(select_ops(result, highlight, launch=region.launch)) if highlight else set()
    chosen = [row for row in rows if row["path"] in pinned]
    outside = [row["name"] for row in chosen if row["per_iteration"] is None]
    if outside:
        notes = notes + ["highlighted, not in the steady state of %s (prologue, epilogue or another loop): %s"
                         % (path, ", ".join(outside))]
    return {
        "label": label, "program": program.name, "arch": arch_name, "loop": path, "work_group": group_id,
        "endpoint": report["endpoint"], "ii_mode": ii_mode,
        "ii_s": ii, "best_ii_s": report["best_ii_s"], "worst_ii_s": report["worst_ii_s"],
        "search_complete": report["search_complete"],
        "bounds_s": dict(report["bounds_s"]),
        "shared_service_s": dict(dag.shared_service),
        "resource_demand_s": dict(report["resource_demand_s"]),
        "trip_count": region.group(group_id).trip_count,
        "launch": region.launch, "launch_count": len(result.launches),
        "launch_total_s": result.launches[region.launch].total_s if totals else None,
        "program_total_s": result.program.total_s if totals else None,
        "periodic_dag_digest": native_executor.periodic_dag_digest(dag),
        "actors": [name for name in actor_order if name in present] + sorted(present - set(actor_order)),
        "resources": sorted({use.resource for phase in dag.phases for use in phase.resources}, key=_resource_key),
        "phases": phases,
        "op_metrics": rows,
        "highlight": [row["name"] for row in chosen],
        "highlight_total": summarise([result.ops[row["path"]] for row in chosen],
                                      launch_scope(result, region.launch)) if chosen and totals else None,
        "resource_orders": {resource: list(order) for resource, order in report["resource_orders"].items()},
        "critical_cycle": {
            "found": cycle["found"], "note": cycle.get("note"), "cycle_ii_s": cycle.get("cycle_ii_s"),
            "sum_weight_s": cycle.get("sum_weight_s"), "sum_iteration_distance": cycle.get("sum_iteration_distance"),
            "edges": [{"from": edge["from"], "to": edge["to"], "weight_s": edge["weight_s"],
                       "iteration_distance": edge["iteration_distance"], "kind": edge["kind"],
                       "resource": edge["label"].split(":")[1] if edge["kind"] == "resource_order" else None,
                       "label": edge["label"]}
                      for edge in cycle.get("edges", [])],
        },
        "notes": notes,
    }


def swimlane_data(program: Any, arch: Any, *, options: Any = None, context: Any = None, loop: Optional[str] = None,
                  group: Optional[str] = None, both_endpoints: bool = False,
                  label: Optional[str] = None, highlight: Any = None) -> Dict[str, Any]:
    """Steady-state schedule(s) of one (loop, work group) of ``program`` on ``arch``.

    The (loop, group) and the endpoint are those ``explain_loop`` explains: the largest
    selected II unless ``loop`` / ``group`` pick another, under ``options.ii_mode``
    (``periodic_best`` by default; ``resource_ii`` has no witness and is rejected).
    ``both_endpoints`` adds the other endpoint from a second analysis with the opposite
    ``ii_mode`` on the same (loop, group), so each schedule carries the totals of the
    analysis that selects it.  Returns ``{"format", "schedules"}``, best first; every
    schedule is self-contained (``start_s``: see the module docstring; ``derived`` marks a
    phase whose op the builder added, such as a buffer-lifetime barrier).  ``highlight`` is
    an ``op_metrics`` selector (or a list of them) of the ops to pin; ``op_metrics`` /
    ``highlight`` / ``highlight_total`` of a schedule are described in the module docstring.
    """

    options = Options(cache="fast", ii_mode="periodic_best") if options is None else options
    result, report, dag, envelope = _explain(program, arch, options, context, loop, group)
    path, group_id = report["loop"], report["work_group"]
    base = label or "%s %s [%s]" % (program.name, path, group_id)
    common = dict(path=path, group_id=group_id, arch_name=type(arch).__name__, highlight=highlight)
    first = report["endpoint"]
    schedules = {first: _schedule(program, result, report, dag, label="%s · %s" % (base, first),
                                  ii_mode=report["ii_mode"], totals=True, notes=[], **common)}
    if both_endpoints:
        other = "worst" if first == "best" else "best"
        result_2, report_2, dag_2, _envelope = _explain(
            program, arch, replace(options, ii_mode=_MODES[other]), context, path, group_id)
        if report_2["endpoint"] == other:
            notes = [] if dag_2 == dag else ["solved with another PeriodicDAG than the %s endpoint" % first]
            schedules[other] = _schedule(program, result_2, report_2, dag_2, label="%s · %s" % (base, other),
                                         ii_mode=report_2["ii_mode"], totals=True, notes=notes, **common)
        else:   # a loop-local ii_mode overrides Options.ii_mode: no analysis selects the other endpoint
            schedules[other] = _schedule(
                program, result, witness_report(dag, envelope, other), dag, label="%s · %s" % (base, other),
                ii_mode=None, totals=False,
                notes=["Loop.ii_mode=%s selects the %s endpoint in every analysis; the totals of the %s endpoint "
                       "are not computed" % (report["ii_mode"], first, other)], **common)
    return {"format": FORMAT, "schedules": [schedules[key] for key in ("best", "worst") if key in schedules]}


# ---------------------------------------------------------------------------
# Render
# ---------------------------------------------------------------------------

# Categorical slots (light, dark), validated for adjacent-pair colour-vision-deficiency and
# normal-vision separation in both modes.  Families past the eighth reuse a hue with a hatch.
_PALETTE = (("#2a78d6", "#3987e5"), ("#eb6834", "#d95926"), ("#1baf7a", "#199e70"), ("#eda100", "#c98500"),
            ("#e87ba4", "#d55181"), ("#008300", "#008300"), ("#4a3aa7", "#9085e9"), ("#e34948", "#e66767"))
_LIGHT = (("page", "#f9f9f7"), ("surface", "#fcfcfb"), ("ink", "#0b0b0b"), ("ink-2", "#52514e"), ("muted", "#898781"),
          ("grid", "#e1e0d9"), ("axis", "#c3c2b7"), ("ring", "rgba(11,11,11,0.10)"), ("hatch", "rgba(252,252,251,0.6)"))
_DARK = (("page", "#0d0d0d"), ("surface", "#1a1a19"), ("ink", "#ffffff"), ("ink-2", "#c3c2b7"), ("muted", "#898781"),
         ("grid", "#2c2c2a"), ("axis", "#383835"), ("ring", "rgba(255,255,255,0.10)"), ("hatch", "rgba(26,26,25,0.6)"))
_MONO = 'ui-monospace, SFMono-Regular, Menlo, Consolas, "Liberation Mono", monospace'

_W = 1120.0      # SVG user units
_TOP = 30.0      # window-label row
_ROW = 20.0      # actor sub-row
_BAR = 14.0
_RROW = 18.0     # resource lane
_RBAR = 10.0
_SEP = 24.0      # header row of the resource lanes
_AXIS = 26.0
_RIGHT = 14.0
_ADVANCE = 0.6   # monospace advance per unit of font size
_KINDS = {"dependency": "dependency", "buffer_credit": "buffer credit", "resource_order": "resource order"}


def _esc(text: Any) -> str:
    return html.escape(str(text), quote=True)


def _num(seconds: float) -> str:
    value = seconds * 1e9
    if abs(value) < 0.005:
        return "0"
    return "%.0f" % value if abs(value) >= 100 else "%.1f" % value if abs(value) >= 10 else "%.2f" % value


def _ns(seconds: Optional[float]) -> str:
    return "–" if seconds is None else "%s ns" % _num(seconds)


def _us(seconds: Optional[float]) -> str:
    if seconds is None:
        return "–"
    value = seconds * 1e6
    return "%.1f µs" % value if abs(value) >= 10 else "%.2f µs" % value


def _window(offset: int) -> str:
    return "k" if offset == 0 else "k%+d" % offset


_family = op_family   # colour family of an op: its name without a trailing index or stage


def _extent(phase: Mapping[str, Any]) -> float:
    return max([phase["latency_s"]] + [use["offset_s"] + use["service_s"] for use in phase["uses"]])


def _draws_bar(phase: Mapping[str, Any]) -> bool:
    return phase["latency_s"] > 0.0 or bool(phase["uses"])


def _schedules(data: Any) -> List[Mapping[str, Any]]:
    items = [data] if isinstance(data, Mapping) else list(data)
    found = []  # type: List[Mapping[str, Any]]
    for item in items:
        if "schedules" in item:
            found.extend(item["schedules"])
        elif "phases" in item:
            found.append(item)
        else:
            raise TypeError("render_html takes swimlane_data() results or their schedules")
    if not found:
        raise ValueError("render_html: no schedule to draw")
    return found


def _slots(schedules: Sequence[Mapping[str, Any]]) -> Dict[str, int]:
    """Colour slot per op family, one for the whole page (the selector never repaints): in
    alphabetical order, each family takes the lowest slot no family drawn beside it holds."""

    groups = [{_family(phase["name"]) for phase in item["phases"] if _draws_bar(phase)} for item in schedules]
    slots = {}  # type: Dict[str, int]
    for family in sorted(set().union(*groups)):
        taken = {slots[other] for group in groups if family in group for other in group if other in slots}
        slots[family] = next(slot for slot in range(len(taken) + 1) if slot not in taken)
    return slots


def _luminance(colour: str) -> float:
    channels = [int(colour[i:i + 2], 16) / 255.0 for i in (1, 3, 5)]
    linear = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def _label_ink(fill: str) -> str:
    """White or near-black text on a bar, whichever contrasts more with its fill."""

    lum = _luminance(fill)
    return "#ffffff" if 1.05 / (lum + 0.05) >= (lum + 0.05) / (_luminance("#0b0b0b") + 0.05) else "#0b0b0b"


def _windows(start: float, extent: float, ii: float, span: float) -> List[int]:
    """Windows whose instance of a phase (``start + w * ii`` for ``extent``) shows in [0, span)."""

    tol = 1e-9 * span
    windows = []
    for w in range(math.floor((-extent - start) / ii) - 1, math.ceil((span - start) / ii) + 1):
        t = start + w * ii
        if (t + extent > tol and t < span - tol) if extent > 0.0 else (-tol <= t < span - tol):
            windows.append(w)
    return windows


def _actor_rows(phases: Sequence[Mapping[str, Any]], ii: float) -> Tuple[Dict[str, Tuple[int, int]], int]:
    """Sub-rows of one actor lane, the same in every period: phase -> (first row, rows).

    A phase that outlasts the II overlaps its own next instances and takes
    ``ceil(latency / ii)`` rows (window ``w`` on row ``first + w mod rows``); the others
    share rows first-fit while their instances never overlap modulo the II.
    """

    tol = 1e-6 * ii
    shared = []  # type: List[List[Tuple[float, float]]]
    rows = {}  # type: Dict[str, Tuple[int, int]]
    count = 0
    for phase in phases:
        start, latency = phase["start_s"] % ii, phase["latency_s"]
        if latency <= 0.0:
            continue
        own = math.ceil(latency / ii - 1e-6)
        if own > 1:
            rows[phase["name"]] = (count, own)
            count += own
            continue
        for row, members in enumerate(shared):
            if all(not ((start - other) % ii < other_latency - tol or (other - start) % ii < latency - tol)
                   for other, other_latency in members):
                members.append((start, latency))
                rows[phase["name"]] = (row, 1)
                break
        else:
            shared.append([(start, latency)])
            rows[phase["name"]] = (len(shared) - 1, 1)
    # shared rows first, then the rows of the phases that outlast the II
    rows = {name: (first if size == 1 else len(shared) + first, size) for name, (first, size) in rows.items()}
    return rows, max(len(shared) + count, 1)


def _cycle_steps(schedule: Mapping[str, Any], periods: int) -> Dict[Tuple[str, int], Tuple[int, frozenset]]:
    """(phase, window) -> (step, resources) of one traversal of the critical cycle, placed where most of it shows.

    ``resources`` are those of the resource-order edges into and out of the step: only
    those reservations of the instance are outlined, its completion bar always is.
    """

    cycle = schedule["critical_cycle"]
    edges = cycle.get("edges") or []
    if not cycle.get("found") or not edges:
        return {}
    by_name = {phase["name"]: phase for phase in schedule["phases"]}
    ii = schedule["ii_s"]
    span = periods * ii
    offsets = [0]
    for edge in edges[:-1]:      # window distance = iteration distance - offset(to) + offset(from)
        offsets.append(offsets[-1] + edge["iteration_distance"] - by_name[edge["to"]]["iteration_offset"]
                       + by_name[edge["from"]]["iteration_offset"])
    chain = [(edge["from"], offset) for edge, offset in zip(edges, offsets)]
    tol = 1e-9 * span
    chosen = None
    for base in range(-max(offsets) - 3, periods + 3 - min(offsets)):
        starts = [by_name[name]["start_s"] + (base + offset) * ii for name, offset in chain]
        shown = sum(1 for (name, _offset), t in zip(chain, starts)
                    if t >= -tol and t + _extent(by_name[name]) <= span + tol)
        key = (-shown, abs(sum(starts) / len(starts) - span / 2.0), base)
        if chosen is None or key < chosen[0]:
            chosen = (key, base)
    return {(name, chosen[1] + offset): (step, frozenset(edge["resource"] for edge in (edges[step - 1], edges[step])
                                                        if edge["kind"] == "resource_order"))
            for step, (name, offset) in enumerate(chain)}


def _fit(text: str, room: float, size: float) -> str:
    """The label of a bar ``room`` wide at font ``size``: the name, else the part after its first
    underscore (``gemm_QK0`` -> ``QK0``), else that part cut with an ellipsis; nothing below four characters."""

    chars = int(room // (size * _ADVANCE))
    tail = text.split("_", 1)[-1]
    for candidate in (text, tail):
        if chars >= len(candidate):
            return candidate
    return tail[:chars - 1] + "…" if chars >= 4 else ""


def _fill(slot: int, index: int) -> Tuple[str, str]:
    """(class, fill attribute) of a bar in colour slot ``slot`` on chart ``index``."""

    if slot < len(_PALETTE):
        return "f%d" % slot, ""
    return "hatched", ' fill="url(#c%d-p%d)"' % (index, slot)


def _pattern(slot: int, index: int) -> str:
    angle = 45 if (slot // len(_PALETTE)) % 2 else -45
    return ('<pattern id="c%d-p%d" patternUnits="userSpaceOnUse" width="6" height="6" patternTransform="rotate(%d)">'
            '<rect width="6" height="6" class="f%d"/><rect width="2" height="6" class="hatch"/></pattern>'
            % (index, slot, angle, slot % len(_PALETTE)))


def _rect(x0: float, x1: float, y: float, height: float, cls: str, fill: str, phase: str, tip: str) -> str:
    """A bar inset by one unit at each end, so touching reservations keep a gap in the surface colour."""

    width = x1 - x0
    if width > 4.0:
        x0, width = x0 + 1.0, width - 2.0
    return ('<rect class="%s"%s data-ph="%s" x="%.2f" y="%.2f" width="%.2f" height="%.2f" rx="2">'
            '<title>%s</title></rect>' % (cls, fill, _esc(phase), x0, y, max(width, 1.5), height, _esc(tip)))


def _svg(index: int, schedule: Mapping[str, Any], periods: int, slots: Mapping[str, int]) -> str:
    ii = float(schedule["ii_s"])
    span = periods * ii
    phases = schedule["phases"]
    actors = list(schedule["actors"]) + ([_UNRESOLVED] if any(p["actor"] is None for p in phases) else [])
    resources = list(schedule["resources"])
    shown = {phase["name"]: _windows(phase["start_s"], _extent(phase), ii, span) for phase in phases}
    steps = _cycle_steps(schedule, periods)
    hops = len(schedule["critical_cycle"].get("edges") or [])
    pinned = set(schedule.get("highlight") or ())

    rows, depth = {}, {}  # type: Dict[str, Tuple[int, int]], Dict[str, int]
    for actor in actors:
        packed, depth[actor] = _actor_rows([p for p in phases if (p["actor"] or _UNRESOLVED) == actor], ii)
        rows.update(packed)

    longest = max([len(name) for name in actors] + [len(name) + 6 for name in resources] + [12])
    left = min(max(24.0 + 11 * _ADVANCE * longest, 112.0), 300.0)
    right = _W - _RIGHT
    scale = (right - left) / span

    def x(t: float) -> float:
        return left + t * scale

    lanes = []  # type: List[Tuple[str, str, float, float]]
    y = _TOP
    for actor in actors:
        lanes.append(("actor", actor, y, depth[actor] * _ROW))
        y += depth[actor] * _ROW
    header = y
    y += _SEP
    for resource in resources:
        lanes.append(("resource", resource, y, _RROW))
        y += _RROW
    bottom = y
    height = bottom + _AXIS
    top_of = {(kind, name): top for kind, name, top, _height in lanes}

    out = ['<svg class="lanes%s" viewBox="0 0 %.0f %.0f" role="img" aria-label="%s">' % (
        " focus" if pinned else "", _W, height, _esc(
        "Swimlane of %s: %d periods of II %s, %d actor and %d resource lanes"
        % (schedule["label"], periods, _ns(ii), len(actors), len(resources))))]
    hatched = sorted({slots[_family(p["name"])] for p in phases if _draws_bar(p)} - set(range(len(_PALETTE))))
    out.append('<defs><clipPath id="clip%d"><rect x="%.2f" y="0" width="%.2f" height="%.2f"/></clipPath>%s</defs>'
               % (index, left, right - left, height, "".join(_pattern(slot, index) for slot in hatched)))
    out.append('<rect class="bg" width="%.0f" height="%.0f"/>' % (_W, height))

    span_ns = span * 1e9
    raw = span_ns / 8.0
    magnitude = 10.0 ** math.floor(math.log10(raw))
    step = next(m * magnitude for m in (1.0, 2.0, 2.5, 5.0, 10.0) if raw <= m * magnitude)
    unit, divisor = ("µs", 1e3) if span_ns >= 20000 else ("ns", 1.0)
    decimals = next(d for d in range(5) if d == 4 or abs(round(step / divisor, d) - step / divisor) < 1e-9 * step)
    count = int(math.floor(span_ns / step * (1 + 1e-9)))
    for i in range(count + 1):
        tick = i * step
        tx = x(tick * 1e-9)
        out.append('<line class="grid" x1="%.2f" x2="%.2f" y1="%.2f" y2="%.2f"/>' % (tx, tx, _TOP, bottom))
        out.append('<text class="ax" x="%.2f" y="%.2f" text-anchor="middle">%s</text>'
                   % (tx, bottom + 16, "%.*f%s" % (decimals, tick / divisor, " " + unit if i == 0 else "")))

    for kind, name, top, lane_height in lanes:
        edge = top + lane_height
        out.append('<line class="lane" x1="0" x2="%.0f" y1="%.2f" y2="%.2f"/>' % (_W, edge, edge))
        derived = kind == "actor" and all(p["derived"] for p in phases if (p["actor"] or _UNRESOLVED) == name)
        out.append('<text class="ln%s" x="12" y="%.2f">%s</text>'
                   % (" derived" if derived else "", top + lane_height / 2 + 4, _esc(name)))
        demand = schedule.get("resource_demand_s", {}).get(name)
        if kind == "resource" and demand is not None:
            out.append('<text class="lp" x="%.2f" y="%.2f" text-anchor="end"><title>%s</title>%.0f%%</text>' % (
                left - 10, top + lane_height / 2 + 4,
                _esc("%s reserved %s per II of %s" % (name, _ns(demand), _ns(ii))), 100.0 * demand / ii))
    out.append('<text class="sep" x="12" y="%.2f">actors</text>' % (_TOP - 10))
    out.append('<line class="pl" x1="0" x2="%.0f" y1="%.2f" y2="%.2f"/>' % (_W, header + _SEP, header + _SEP))
    out.append('<text class="sep" x="12" y="%.2f">exclusive resources</text>' % (header + _SEP - 7))
    shared = schedule.get("shared_service_s") or {}
    if shared:
        out.append('<text class="sep" x="%.2f" y="%.2f" text-anchor="end">shared ports, not drawn: %s</text>' % (
            right, header + _SEP - 7,
            _esc(" · ".join("%s %.0f%%" % (name, 100.0 * value / ii) for name, value in sorted(shared.items())))))

    for p in range(periods + 1):
        px = x(p * ii)
        out.append('<line class="pl" x1="%.2f" x2="%.2f" y1="%.2f" y2="%.2f"/>' % (px, px, _TOP - 6, bottom))
        if p < periods and scale * ii >= 72:
            out.append('<text class="wl" x="%.2f" y="%.2f">window %s</text>' % (px + 4, _TOP - 10, _window(p)))
    if scale * ii >= 170:
        out.append('<text class="wl" x="%.2f" y="%.2f" text-anchor="end">II %s</text>' % (right, _TOP - 10, _ns(ii)))

    bars, marks = [], []  # type: List[str], List[str]
    for phase in phases:
        name, actor = phase["name"], phase["actor"] or _UNRESOLVED
        slot = slots.get(_family(name), 0)
        fill_class, fill = _fill(slot, index)
        lit = " hl" if name in pinned else ""
        for w in shown[name]:
            t0 = phase["start_s"] + w * ii
            step_index, cycle_resources = steps.get((name, w), (None, frozenset()))
            crit = "" if step_index is None else " crit"
            where = "window %s, iteration %s" % (_window(w), _window(w + phase["iteration_offset"]))
            on_cycle = "" if step_index is None else "\ncritical cycle step %d of %d" % (step_index + 1, hops)
            top = top_of[("actor", actor)]
            if phase["latency_s"] > 0.0:
                t1 = t0 + phase["latency_s"]
                first, size = rows[name]
                by = top + (first + w % size) * _ROW + (_ROW - _BAR) / 2
                bars.append(_rect(x(t0), x(t1), by, _BAR, "bar %s%s%s" % (fill_class, crit, lit), fill, name,
                                  "%s · actor %s\n%s\nstart %s → completion %s (latency %s, %s of the II)%s" % (
                                      name, actor, where, _ns(t0), _ns(t1), _ns(phase["latency_s"]),
                                      percent(phase["latency_s"] / ii), on_cycle)))
                shown_left = max(x(t0), left)
                label = _fit(name, min(x(t1), right) - shown_left - 8, 10)
                if label:
                    bars.append('<text class="bl t%d%s" data-ph="%s" x="%.2f" y="%.2f">%s</text>' % (
                        slot % len(_PALETTE), lit, _esc(name), shown_left + 4, by + _BAR - 3.5, _esc(label)))
            else:
                tip = "%s · actor %s\n%s\nat %s (zero latency)%s" % (name, actor, where, _ns(t0), on_cycle)
                marks.append('<path class="mk%s%s" data-ph="%s" d="M%.2f %.2fl5 5l-5 5l-5 -5z"><title>%s</title></path>'
                             % (crit, lit, _esc(name), x(t0), top + _ROW / 2 - 5, _esc(tip)))
            for use in phase["uses"]:
                begin = t0 + use["offset_s"]
                by = top_of[("resource", use["resource"])] + (_RROW - _RBAR) / 2
                outlined = use["resource"] in cycle_resources
                bars.append(_rect(x(begin), x(begin + use["service_s"]), by, _RBAR,
                                  "bar %s%s%s" % (fill_class, " crit" if outlined else "", lit), fill, name,
                                  "%s on %s\n%s\nreserved %s – %s (service %s = %s of the II, offset %s)%s" % (
                                      name, use["resource"], where, _ns(begin), _ns(begin + use["service_s"]),
                                      _ns(use["service_s"]), percent(use["service_s"] / ii), _ns(use["offset_s"]),
                                      on_cycle if outlined else "")))
    out.append('<g clip-path="url(#clip%d)">%s</g><g>%s</g></svg>' % (index, "".join(bars), "".join(marks)))
    return "".join(out)


def _stats(schedule: Mapping[str, Any]) -> str:
    bounds = schedule["bounds_s"]
    shared = schedule.get("shared_service_s") or {}
    searched = "" if schedule["search_complete"] else ' <span class="muted">(among the searched orders)</span>'
    items = [
        ("II", '%s <span class="tag">%s</span>' % (_ns(schedule["ii_s"]), _esc(schedule["endpoint"]))),
        ("best / worst", "%s / %s%s" % (_num(schedule["best_ii_s"]), _ns(schedule["worst_ii_s"]), searched)),
        ("lower bounds", "resource %s · recurrence %s · credit %s ns" % (
            _num(bounds["resource"]), _num(bounds["recurrence"]), _num(bounds["credit"]))),
        ("shared ports / iteration",
         " · ".join("%s %s" % (_esc(name), _ns(value)) for name, value in sorted(shared.items())) or "none"),
        ("trips", "–" if schedule["trip_count"] is None else str(schedule["trip_count"])),
        ("kernel total" if schedule.get("launch_count", 1) == 1 else "launch %s total" % schedule["launch"],
         _us(schedule["launch_total_s"])),
    ]
    if schedule.get("launch_count", 1) > 1:
        items.append(("program total", _us(schedule["program_total_s"])))
    return '<dl class="stats">%s</dl>' % "".join(
        "<div><dt>%s</dt><dd>%s</dd></div>" % (_esc(term), value) for term, value in items)


def _cycle_list(schedule: Mapping[str, Any]) -> str:
    cycle = schedule["critical_cycle"]
    if not cycle.get("found"):
        return '<div class="cycle"><h3>Critical cycle</h3><p class="muted">%s</p></div>' % _esc(
            cycle.get("note") or "no critical cycle")
    rows = []
    for edge in cycle["edges"]:
        kind = _KINDS.get(edge["kind"], edge["kind"])
        if edge.get("resource"):
            kind += " on %s" % edge["resource"]
        rows.append('<li><code>%s → %s</code> <span class="num">%s</span> · distance %s · %s '
                    '<code class="muted">%s</code></li>' % (_esc(edge["from"]), _esc(edge["to"]), _ns(edge["weight_s"]),
                       str(edge["iteration_distance"]).replace("-", "\u2212"), _esc(kind), _esc(edge["label"])))
    return ('<div class="cycle"><h3>Critical cycle</h3><p>Σ weight %s over Σ iteration distance %d = %s per iteration; '
            'the outlined bars are one traversal of it.</p><ol>%s</ol></div>' % (
                _ns(cycle["sum_weight_s"]), cycle["sum_iteration_distance"], _ns(cycle["cycle_ii_s"]), "".join(rows)))


def _legend(schedule: Mapping[str, Any], slots: Mapping[str, int]) -> str:
    families = sorted({_family(p["name"]) for p in schedule["phases"] if _draws_bar(p)}, key=lambda name: slots[name])
    items = ['<span><i class="sw s%d%s"></i>%s</span>' % (
        slots[name] % len(_PALETTE),
        "" if slots[name] < len(_PALETTE) else " h%d" % ((slots[name] // len(_PALETTE)) % 2), _esc(name))
        for name in families]
    if any(not _draws_bar(p) for p in schedule["phases"]):
        items.append('<span><i class="sw mark"></i>zero-latency op (e.g. buffer release)</span>')
    if schedule["critical_cycle"].get("found"):
        items.append('<span><i class="sw crit"></i>critical-cycle instance</span>')
    return '<div class="legend">%s</div>' % "".join(items)


def _phase_table(schedule: Mapping[str, Any]) -> str:
    rows = []
    for phase in sorted(schedule["phases"], key=lambda item: (item["start_s"], item["name"])):
        uses = ", ".join("%s %s%s" % (use["resource"], _num(use["service_s"]),
                                      "" if use["offset_s"] == 0 else " @+%s" % _num(use["offset_s"]))
                         for use in phase["uses"])
        rows.append("<tr><td><code>%s</code></td><td>%s</td><td>%d</td><td>%s</td><td>%s</td><td>%s</td></tr>" % (
            _esc(phase["name"]), _esc(phase["actor"] or _UNRESOLVED), phase["iteration_offset"], _num(phase["start_s"]),
            _num(phase["latency_s"]), _esc(uses) or "–"))
    return ('<details><summary>Phases (%d)</summary><div class="tbl"><table><thead><tr><th>phase</th><th>actor</th>'
            '<th>window offset</th><th>start (ns)</th><th>latency (ns)</th><th>exclusive reservations (ns)</th></tr>'
            '</thead><tbody>%s</tbody></table></div></details>' % (len(rows), "".join(rows)))


def _totals(total: Mapping[str, Any]) -> List[Tuple[str, str]]:
    """(term, value) pairs of the launch totals of an ``op_metrics`` dict."""

    several = " (sum over the %d ops, which overlap)" % len(total["ops"]) if len(total["ops"]) > 1 else ""
    return [
        ("executions", "{:,}".format(total["count"])),
        ("in flight", "%s of the work-unit time%s" % (percent(total["in_flight_share"]), several)),
        ("utilization", top_shares(total["utilization"], 6)),
        ("share of each resource's service", top_shares(total["service_share"], 6)),
        ("traffic (share of the launch)", traffic_text(total["traffic"], 6)),
    ] + ([("FLOPs", "%.3g executed (%s of the launch)" % (total["executed_flops"], percent(total["flops_share"])))]
         if total["executed_flops"] else [])


def _focus_panel(schedule: Mapping[str, Any]) -> str:
    names = schedule.get("highlight") or []
    if not names:
        return ""
    rows = [row for row in schedule["op_metrics"] if row["name"] in names]
    once = [row["per_iteration"] for row in rows if row["per_iteration"] is not None]
    items = []  # type: List[Tuple[str, str]]
    if once:
        service = {}  # type: Dict[str, float]
        for item in once:
            for name, value in item["service_share"].items():
                service[name] = service.get(name, 0.0) + value
        items.append(("per iteration", "in flight %s of the II%s · service %s" % (
            percent(sum(item["in_flight_share"] for item in once)),
            " (sum over the %d ops)" % len(once) if len(once) > 1 else "", top_shares(service, 6))))
    total = schedule.get("highlight_total")
    if total is not None:
        items += _totals(total)
    return ('<div class="focusbox"><h3>Highlighted: %s</h3><dl>%s</dl></div>' % (
        " + ".join("<code>%s</code>" % _esc(name) for name in names),
        "".join("<div><dt>%s</dt><dd>%s</dd></div>" % (_esc(term), _esc(value)) for term, value in items)))


def _op_table(schedule: Mapping[str, Any], slots: Mapping[str, int]) -> str:
    pinned = set(schedule.get("highlight") or ())
    rows = []
    for row in schedule.get("op_metrics") or []:
        once, total = row["per_iteration"], row["launch"]
        slot = slots.get(_family(row["name"]))
        swatch = "" if once is None or slot is None else '<i class="sw s%d%s"></i>' % (
            slot % len(_PALETTE), "" if slot < len(_PALETTE) else " h%d" % ((slot // len(_PALETTE)) % 2))
        cells = [
            '%s<button type="button" class="op">%s</button>' % (swatch, _esc(row["name"]))
            if once is not None else "<code>%s</code>" % _esc(row["name"]),
            _esc(row["kind"]),
            '<span class="muted">outside the loop</span>' if once is None else "%s · %s" % (
                _ns(once["in_flight_s"]), percent(once["in_flight_share"])),
            "–" if once is None else _esc(top_shares(once["service_share"])),
        ]
        if total is None:
            cells += ["–"] * 4
        else:
            cells += ["{:,}".format(total["count"]), percent(total["in_flight_share"]),
                      _esc(top_shares(total["utilization"])), _esc(traffic_text(total["traffic"], 3))]
        attrs = "" if once is None else ' data-ph="%s"%s' % (_esc(row["name"]), ' class="pin"' if row["name"] in pinned else "")
        rows.append("<tr%s>%s</tr>" % (attrs, "".join("<td>%s</td>" % cell for cell in cells)))
    if not rows:
        return ""
    return ('<div class="ops"><h3>Ops of launch <code>%s</code></h3><div class="tbl"><table><thead>'
            '<tr><th rowspan="2">op</th><th rowspan="2">kind</th><th colspan="2">one iteration (share of the II)</th>'
            '<th colspan="4">whole launch</th></tr><tr><th>in flight</th><th>service</th><th>executions</th>'
            '<th>in flight</th><th>utilization</th><th>traffic (share of the launch)</th></tr></thead>'
            '<tbody>%s</tbody></table></div></div>' % (_esc(schedule["launch"]), "".join(rows)))


def _css() -> str:
    def tokens(theme: Sequence[Tuple[str, str]], mode: int) -> str:
        values = ["--%s: %s;" % item for item in theme]
        for slot, pair in enumerate(_PALETTE):
            values.append("--s%d: %s; --l%d: %s;" % (slot, pair[mode], slot, _label_ink(pair[mode])))
        return " ".join(values)

    slots = "".join(".f%d { fill: var(--s%d); } .t%d { fill: var(--l%d); } .sw.s%d { background-color: var(--s%d); }"
                    % ((slot,) * 6) for slot in range(len(_PALETTE)))
    return """
:root { color-scheme: light; %(light)s }
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) { color-scheme: dark; %(dark)s } }
:root[data-theme="dark"] { color-scheme: dark; %(dark)s }
* { box-sizing: border-box; }
body { margin: 0; background: var(--page); color: var(--ink);
  font: 14px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; }
main { max-width: 1240px; margin: 0 auto; padding: 24px 16px 48px; display: grid; gap: 20px; }
h1 { font-size: 22px; line-height: 1.25; margin: 0; }
h2 { font-size: 17px; line-height: 1.3; margin: 0; }
h3 { font-size: 14px; margin: 0 0 4px; }
code { font-family: %(mono)s; font-size: 12.5px; }
.lede, .meta, .muted { color: var(--ink-2); }
.lede { margin: 6px 0 0; max-width: 90ch; }
.meta { margin: 2px 0 0; font-size: 13px; }
.picker { display: none; flex-wrap: wrap; gap: 6px; }
.js .picker { display: flex; }
.picker button { font: inherit; font-size: 13px; padding: 5px 12px; border-radius: 6px; border: 1px solid var(--axis);
  background: var(--surface); color: var(--ink); cursor: pointer; }
.picker button[aria-pressed="true"] { background: var(--ink); border-color: var(--ink); color: var(--page); }
.picker button:focus-visible { outline: 2px solid var(--s0); outline-offset: 2px; }
.case { display: grid; gap: 12px; min-width: 0; }
.case[hidden] { display: none; }
.stats { display: flex; flex-wrap: wrap; gap: 4px 22px; margin: 0; font-size: 13px; }
.stats div { display: flex; gap: 6px; align-items: baseline; }
.stats dt { color: var(--ink-2); }
.stats dd { margin: 0; font-variant-numeric: tabular-nums; }
.tag { font-size: 11px; padding: 0 6px; border-radius: 4px; border: 1px solid var(--axis); color: var(--ink-2); }
.chart { overflow-x: auto; background: var(--surface); border: 1px solid var(--ring); border-radius: 8px; }
.chart svg { display: block; width: 100%%; min-width: 820px; height: auto; }
svg text { font-family: %(mono)s; }
.bg { fill: var(--surface); }
.grid { stroke: var(--grid); stroke-width: 1; }
.lane { stroke: var(--grid); stroke-width: 1; }
.pl { stroke: var(--axis); stroke-width: 1; }
.ln { fill: var(--ink); font-size: 11px; }
.ln.derived { fill: var(--muted); }
.lp, .wl, .ax, .sep { fill: var(--muted); font-size: 10px; }
.bl { font-size: 10px; pointer-events: none; }
.hatch { fill: var(--hatch); }
.mk { fill: var(--ink-2); }
.crit { stroke: var(--ink); stroke-width: 2px; }
.bar, .mk { transition: opacity .12s; }
svg.focus [data-ph]:not(.hl) { opacity: .25; }
svg [data-ph], .ops tr[data-ph] { cursor: pointer; }
.focusbox { font-size: 13px; padding: 10px 14px; border: 1px solid var(--ring); border-left: 3px solid var(--ink);
  border-radius: 6px; background: var(--surface); }
.focusbox dl { margin: 0; display: grid; gap: 2px; }
.focusbox dl div { display: flex; flex-wrap: wrap; gap: 2px 10px; }
.focusbox dt { color: var(--ink-2); min-width: 15ch; }
.focusbox dd { margin: 0; font-variant-numeric: tabular-nums; }
.ops { font-size: 13px; }
.ops td:first-child { white-space: nowrap; }
.ops .sw { margin-right: 6px; }
.ops button.op { font: 12.5px %(mono)s; padding: 0; border: 0; background: none; color: inherit; cursor: pointer; }
.ops button.op:focus-visible { outline: 2px solid var(--s0); outline-offset: 2px; }
.ops tr.hl td { background: var(--grid); }
.ops tr.pin td:first-child { box-shadow: inset 3px 0 0 var(--ink); padding-left: 8px; font-weight: 600; }
%(slots)s
.legend { display: flex; flex-wrap: wrap; gap: 4px 16px; font-size: 12px; color: var(--ink-2); }
.legend span { display: inline-flex; align-items: center; gap: 6px; }
.sw { width: 14px; height: 10px; border-radius: 2px; display: inline-block; }
.sw.h0 { background-image: repeating-linear-gradient(45deg, var(--hatch) 0 2px, transparent 2px 6px); }
.sw.h1 { background-image: repeating-linear-gradient(135deg, var(--hatch) 0 2px, transparent 2px 6px); }
.sw.mark { width: 9px; height: 9px; border-radius: 0; transform: rotate(45deg); background: var(--ink-2); }
.sw.crit { background: transparent; border: 2px solid var(--ink); }
.cycle { font-size: 13px; }
.cycle p { margin: 0 0 4px; }
.cycle ol { margin: 0; padding-left: 22px; display: grid; gap: 2px; }
.num { font-variant-numeric: tabular-nums; }
.notes { margin: 0; padding-left: 18px; font-size: 13px; color: var(--ink-2); }
details { font-size: 13px; }
summary { cursor: pointer; color: var(--ink-2); }
.tbl { overflow-x: auto; margin-top: 6px; }
table { border-collapse: collapse; min-width: 640px; }
th, td { padding: 3px 12px 3px 0; text-align: left; border-bottom: 1px solid var(--grid);
  font-variant-numeric: tabular-nums; }
th { color: var(--ink-2); font-weight: 600; }
.howto { font-size: 13px; color: var(--ink-2); border-top: 1px solid var(--grid); padding-top: 12px; }
.howto ul { margin: 4px 0 0; padding-left: 18px; display: grid; gap: 2px; }
.tip { position: fixed; z-index: 10; pointer-events: none; max-width: min(460px, calc(100vw - 24px)); padding: 6px 9px;
  border-radius: 6px; border: 1px solid var(--axis); background: var(--surface); color: var(--ink);
  font: 12px/1.45 %(mono)s; white-space: pre-line; box-shadow: 0 2px 10px rgba(0, 0, 0, .18); }
@media (max-width: 560px) { h1 { font-size: 19px; } }
""" % dict(light=tokens(_LIGHT, 0), dark=tokens(_DARK, 1), mono=_MONO, slots=slots)


_SCRIPT = """
(function () {
  document.documentElement.classList.add("js");
  var buttons = Array.prototype.slice.call(document.querySelectorAll(".picker button"));
  var cases = Array.prototype.slice.call(document.querySelectorAll(".case"));
  function show(index) {
    cases.forEach(function (item, i) { item.hidden = i !== index; });
    buttons.forEach(function (item, i) { item.setAttribute("aria-pressed", i === index ? "true" : "false"); });
  }
  buttons.forEach(function (item, i) { item.addEventListener("click", function () { show(i); }); });
  if (buttons.length) { show(0); }
  var tip = document.getElementById("tip");
  document.querySelectorAll("svg [data-ph] > title").forEach(function (title) {
    title.parentNode.setAttribute("data-tip", title.textContent);
    title.parentNode.removeChild(title);
  });
  var SEP = "\u001f", active = null;
  function pins(section) {
    var raw = section.getAttribute("data-pins");
    return raw ? raw.split(SEP) : [];
  }
  function paint(section, hover) {   // pinned ops stay lit; a hovered op joins them while the pointer is on it
    var pinned = pins(section), lit = hover && pinned.indexOf(hover) < 0 ? pinned.concat([hover]) : pinned;
    section.querySelector("svg.lanes").classList.toggle("focus", lit.length > 0);
    section.querySelectorAll("[data-ph]").forEach(function (item) {
      var name = item.getAttribute("data-ph");
      item.classList.toggle("hl", lit.indexOf(name) >= 0);
      if (item.tagName.toLowerCase() === "tr") { item.classList.toggle("pin", pinned.indexOf(name) >= 0); }
    });
  }
  function clear() {
    if (!active) { return; }
    paint(active.closest(".case"), null);
    active = null;
    tip.hidden = true;
  }
  cases.forEach(function (section) { paint(section, null); });
  function place(event) {
    var box = tip.getBoundingClientRect(), x = event.clientX + 14, y = event.clientY + 14;
    if (x + box.width > window.innerWidth - 8) { x = event.clientX - box.width - 14; }
    if (y + box.height > window.innerHeight - 8) { y = event.clientY - box.height - 14; }
    tip.style.left = Math.max(8, x) + "px";
    tip.style.top = Math.max(8, y) + "px";
  }
  document.addEventListener("pointerover", function (event) {
    var target = event.target.closest ? event.target.closest("[data-tip]") : null;
    if (target === active) { return; }
    clear();
    if (!target) { return; }
    active = target;
    paint(target.closest(".case"), target.getAttribute("data-ph"));
    tip.textContent = target.getAttribute("data-tip");
    tip.hidden = false;
    place(event);
  });
  document.addEventListener("pointermove", function (event) { if (active) { place(event); } });
  document.addEventListener("click", function (event) {   // a bar or a table row pins / unpins its op
    var target = event.target.closest ? event.target.closest("[data-ph]") : null;
    if (!target) { return; }
    var section = target.closest(".case"), name = target.getAttribute("data-ph"), pinned = pins(section);
    var at = pinned.indexOf(name);
    if (at < 0) { pinned.push(name); } else { pinned.splice(at, 1); }
    section.setAttribute("data-pins", pinned.join(SEP));
    paint(section, active ? active.getAttribute("data-ph") : null);
  });
  document.addEventListener("pointerout", function (event) { if (!event.relatedTarget) { clear(); } });
  window.addEventListener("scroll", clear, { passive: true });
})();
"""


def render_html(data: Any, *, title: Optional[str] = None, periods: int = 3) -> str:
    """One self-contained HTML page for ``data``: a ``swimlane_data`` result, a schedule, or a list of them.

    Several schedules share the page with a selector (best vs worst, two programs, ...);
    op-family colours are assigned over all of them.  ``periods`` steady-state periods are
    drawn; the output depends only on the arguments.
    """

    if isinstance(periods, bool) or not isinstance(periods, int) or periods < 1:
        raise ValueError("periods must be a positive integer")
    schedules = _schedules(data)
    for schedule in schedules:
        if not schedule["ii_s"] or schedule["ii_s"] <= 0.0:
            raise ValueError("schedule %r has no positive II to draw" % schedule.get("label"))
    slots = _slots(schedules)
    programs = sorted({schedule["program"] for schedule in schedules})
    if title is None:
        title = "%s swimlane" % programs[0] if len(programs) == 1 else "TileSight swimlanes"
    parts = ['<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
             '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
             '<meta name="generator" content="%s">\n<title>%s</title>\n<style>%s</style>\n</head>\n<body>\n<main>\n'
             % (FORMAT, _esc(title), _css()),
             '<header><h1>%s</h1><p class="lede">Steady state of a periodic loop schedule: %d periods of the '
             'initiation interval (II). Upper lanes: one per actor, each op from start to completion. Lower lanes: '
             'one per exclusive resource, its reservations. Hover a bar for its times; click a bar or a row of the '
             'op table to keep that op highlighted. The bars of the critical cycle are outlined.</p></header>\n'
             % (_esc(title), periods)]
    if len(schedules) > 1:
        parts.append('<div class="picker" role="group" aria-label="Schedule">%s</div>\n' % "".join(
            '<button type="button" aria-pressed="%s" aria-controls="case-%d">%s</button>'
            % ("true" if index == 0 else "false", index, _esc(schedule["label"]))
            for index, schedule in enumerate(schedules)))
    for index, schedule in enumerate(schedules):
        meta = "loop %s · work group %s · %s · %s · %d phases" % (
            schedule["loop"], schedule["work_group"], schedule["arch"],
            "ii_mode %s" % schedule["ii_mode"] if schedule.get("ii_mode") else "not selected by any ii_mode",
            len(schedule["phases"]))
        notes = schedule.get("notes") or []
        parts.append(
            '<section class="case" id="case-%d" aria-labelledby="case-%d-title" data-pins="%s"><div>'
            '<h2 id="case-%d-title">%s</h2><p class="meta">%s</p></div>%s%s<div class="chart">%s</div>%s%s%s%s%s'
            '</section>\n' % (
                index, index, _esc("\x1f".join(schedule.get("highlight") or [])), index, _esc(schedule["label"]),
                _esc(meta), _stats(schedule), _focus_panel(schedule),
                _svg(index, schedule, periods, slots), _legend(schedule, slots),
                '<ul class="notes">%s</ul>' % "".join("<li>%s</li>" % _esc(note) for note in notes) if notes else "",
                _op_table(schedule, slots), _cycle_list(schedule), _phase_table(schedule)))
    parts.append(
        '<footer class="howto"><b>Reading the page</b><ul>'
        '<li>Each II boundary starts the next window: one pass through the loop body in source order. A window holds '
        'each op for iteration window + its window offset; the tooltip names both.</li>'
        '<li>Ops of one actor that overlap in time take sub-rows of its lane. A diamond is an op with zero '
        'latency.</li>'
        '<li>A resource lane shows exclusive reservations (service time from start + offset); the percentage is the '
        'reserved share of the II. The shared ports (issue, lsu, lsu_global) take no reservation and only enter the '
        'resource bound.</li>'
        '<li>Op table: <i>one iteration</i> is the op in the drawn schedule, as a share of the II (in flight = start '
        'to completion; service = time on each resource, shared ports included). <i>Whole launch</i> sums every '
        'execution: in flight as a share of the work-unit time (overlapping ops add up to more than 100%%), '
        'utilization = service over kernel body × concurrent work-unit slots (the op\'s part of the '
        'utilization of that resource), traffic per storage level with its share of the launch.</li>'
        '<li>The critical cycle is a constraint cycle whose Σ weight / Σ iteration distance equals the II; its edges '
        'are data dependencies, buffer credits and resource-order separations, distances in logical iterations.</li>'
        '<li>The whole work unit (prologue, every period, epilogue) is in the Perfetto trace: '
        '<code>tilesight.program.export_perfetto(result, path)</code>, opened in '
        'ui.perfetto.dev.</li>'
        '</ul></footer>\n</main>\n<div class="tip" id="tip" role="tooltip" hidden></div>\n<script>%s</script>\n'
        '</body>\n</html>\n' % _SCRIPT)
    return "".join(parts)


def export_html(path: str, program: Any, arch: Any, *, options: Any = None, context: Any = None,
                loop: Optional[str] = None, group: Optional[str] = None, both_endpoints: bool = False,
                label: Optional[str] = None, title: Optional[str] = None, periods: int = 3,
                highlight: Any = None) -> str:
    """Analyze ``program`` (``swimlane_data``), render it (``render_html``) and write the page to ``path``."""

    data = swimlane_data(program, arch, options=options, context=context, loop=loop, group=group,
                         both_endpoints=both_endpoints, label=label, highlight=highlight)
    page = render_html(data, title=title, periods=periods)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(page)
    return path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

_ARCHS = {"h200": ("tilesight.arch.h200_sxm", "H200_SXM"), "b200": ("tilesight.arch.b200", "B200")}


def _keyword(text: str) -> Tuple[str, Any]:
    key, sep, value = text.partition("=")
    if not sep or not key:
        raise argparse.ArgumentTypeError("expected KEY=VALUE, got %r" % text)
    try:
        return key, ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return key, value


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m tilesight.program.swimlane",
        description="Write the steady-state swimlane of an example program as one self-contained HTML file.")
    parser.add_argument("--example", required=True, help="builder of program.examples, e.g. fa3_ws_program")
    parser.add_argument("--arch", default="h200", help="h200, b200 or module:Class (set_to_microbench() applied)")
    parser.add_argument("--kw", action="append", default=[], type=_keyword, metavar="KEY=VALUE",
                        help="builder keyword argument, a Python literal (repeatable)")
    parser.add_argument("--both-endpoints", action="store_true", help="draw the best and the worst witness")
    parser.add_argument("--loop", help="loop path, e.g. main/kv (default: the largest selected II)")
    parser.add_argument("--group", help="work group id")
    parser.add_argument("--periods", type=int, default=3)
    parser.add_argument("--highlight", action="append", default=[], metavar="OP",
                        help="op to pin and total: path, op id, family (gemm_QK) or pattern (load_*); repeatable")
    parser.add_argument("--no-latency-model", action="store_true",
                        help="analyze without the arch's measured latency profile (Context(latency_model='arch'))")
    parser.add_argument("-o", "--output", required=True)
    args = parser.parse_args(argv)

    from .. import examples

    if ":" in args.arch:
        module, _sep, cls = args.arch.partition(":")
    elif args.arch.lower() in _ARCHS:
        module, cls = _ARCHS[args.arch.lower()]
    else:
        parser.error("unknown --arch %r: %s or module:Class" % (args.arch, ", ".join(sorted(_ARCHS))))
    builders = sorted(name for name in examples.__all__ if name.endswith("_program"))
    if args.example not in builders:
        parser.error("unknown --example %r: one of %s" % (args.example, ", ".join(builders)))
    arch = getattr(import_module(module), cls)().set_to_microbench()
    program = getattr(examples, args.example)(**dict(args.kw))
    context = None if args.no_latency_model else Context(latency_model="arch")
    title = "%s(%s) on %s" % (args.example, ", ".join("%s=%r" % item for item in args.kw), type(arch).__name__)
    try:
        data = swimlane_data(program, arch, context=context, loop=args.loop, group=args.group,
                             both_endpoints=args.both_endpoints, highlight=args.highlight or None)
    except (ValueError, KeyError) as error:      # no periodic witness to draw, or --highlight names no op
        parser.error(str(error.args[0]))
    with open(args.output, "w", encoding="utf-8") as handle:
        handle.write(render_html(data, title=title, periods=args.periods))
    print(args.output)
    for schedule in data["schedules"] if args.highlight else ():
        rows = [row["launch"] for row in schedule["op_metrics"] if row["name"] in schedule["highlight"]]
        print("\n%s\n%s" % (schedule["label"], format_op_table(rows + [schedule["highlight_total"]] * (len(rows) > 1))))
    return 0


__all__ = ["export_html", "render_html", "swimlane_data"]


if __name__ == "__main__":
    raise SystemExit(main())
