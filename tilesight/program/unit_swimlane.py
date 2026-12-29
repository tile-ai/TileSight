"""Swimlane of consecutive work units on one SM (unit pipelines) as a self-contained HTML page.

``unit_pipeline_data`` analyzes a program and takes, for one launch and work group (default: the group with the
most units), the unit profile the analysis built (``unit_pipeline.py``: lead / main_a / main_b / tail segments,
each with its demand rate on every per-SM resource).  It runs ``units`` consecutive units of that profile on one
SM under each compared rule:

* a ``UnitPipeline`` with a sharing policy (``Options.unit_sharing``): segments of different units that run at the
  same time share every resource, the earlier unit first (``"older_first"``, the default) or max-min fairly
  (``"fair"``), and a segment progresses at its smallest taken / demanded ratio, so no resource goes above the
  SM's share;
* ``"time_shift"``: the rule before TileSight 0bfa5f1, for comparison only: each unit starts min(its lead, the
  previous unit's tail) before the previous unit ends and every segment keeps its full speed, so where the two
  overlap a resource can be used above the SM's share.

``render_unit_pipeline_html`` draws, per rule, one lane per unit (its segments, hatched where sharing slows them)
and one lane per resource (the share of it each unit uses over time, stacked; the dashed line is the SM's share,
anything above it is drawn as overuse), once over the whole run and once zoomed on the first hand-over.  The
default rules are the time shift, ``UnitPipeline(True, 1)``, ``UnitPipeline(True, 2)`` and the launch's own
pipeline when it is another one, under the analysis' sharing policy; a rule can also be a ``(UnitPipeline,
sharing)`` pair.  The dict is JSON-serializable; times are seconds.

    python -m tilesight.program.unit_swimlane --example gemm_program --arch h200 \\
        --kw m=4096 --kw n=4096 --kw k=1024 --kw block_n=256 --kw stages=4 --kw dtype=bf16 \\
        --kw tensor_wait_depth=1 -o gemm_units.html
"""

from __future__ import annotations

import argparse
import math
from dataclasses import replace
from importlib import import_module
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .contract import UnitPipeline
from .options import Context, Options
from .swimlane import _ARCHS, _PALETTE, _RESOURCE_ORDER, _SCRIPT, _css, _esc, _fit, _keyword, _ns, _us
from .unit_pipeline import SEGMENTS, SHARING, SlotPipeline, UnitProfile, segment_limits

FORMAT = "tilesight.unit_swimlane/1"
TIME_SHIFT = "time_shift"
_LABEL_IN_BAR = {"lead": "lead", "main_a": "main", "main_b": "main", "tail": "tail"}
_MEANING = {"lead": "the producer's leading loads", "main_a": "main part until the producer's last global load",
            "main_b": "main part after the producer's last global load", "tail": "drain of the last iterations + epilogue"}
_SHOWN_FROM = 0.1    # resources whose use never reaches 10% of the SM's share are listed, not drawn


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


_SHARING_TEXT = {"older_first": "earlier unit first", "fair": "fair shares"}


def rule_label(rule: Any, sharing: Optional[str] = None) -> str:
    if rule == TIME_SHIFT:
        return "time shift (before 0bfa5f1)"
    return "UnitPipeline(producer_prefetch=%s, accumulators=%d)%s" % (
        rule.producer_prefetch, rule.accumulators, "" if sharing is None else " · " + _SHARING_TEXT[sharing])


def _intervals_time_shift(profile: UnitProfile, units: int) -> Tuple[List[float], List[Tuple[float, float, list]]]:
    """Unit starts and (from, to, ((unit, segment, speed, limit), ...)) of the old time-shift rule."""

    lengths = profile.lengths_s
    hidden = max(0.0, min(lengths[0], lengths[3]))
    starts = [k * (profile.total_s - hidden) for k in range(units)]
    spans = [(k, i, starts[k] + profile.bounds_s[i], starts[k] + profile.bounds_s[i + 1])
             for k in range(units) for i in range(len(SEGMENTS)) if lengths[i] > 0.0]
    cuts = sorted({t for _k, _i, a, b in spans for t in (a, b)})
    intervals = []
    for a, b in zip(cuts, cuts[1:]):
        if b - a <= 1e-15:
            continue
        active = [(k, i, 1.0, None) for k, i, s0, s1 in spans if s0 <= a + 1e-15 and s1 >= b - 1e-15]
        if active:
            intervals.append((a, b, active))
    return starts, intervals


def _intervals_pipeline(rule: UnitPipeline, sharing: str, profile: UnitProfile,
                        units: int) -> Tuple[SlotPipeline, list]:
    pipe = SlotPipeline(rule, record=True, sharing=sharing)
    for _ in range(units):
        pipe.append(profile)
    pipe.finish()
    intervals = []
    for a, b, active in pipe.history:
        limits = segment_limits({(k, seg): profile.rates[seg] for k, seg, _speed in active}, sharing)
        intervals.append((a, b, [(k, seg, speed, limits[(k, seg)][1] if speed < 1.0 - 1e-9 else None)
                                 for k, seg, speed in active]))
    return pipe, intervals


def _rule_data(rule: Any, sharing: Optional[str], profile: UnitProfile, units: int,
               resources: Sequence[str]) -> Dict[str, Any]:
    rates = [dict(item) for item in profile.rates]
    if rule == TIME_SHIFT:
        starts, intervals = _intervals_time_shift(profile, units)
        bounds = [[(starts[k] + profile.bounds_s[i], starts[k] + profile.bounds_s[i + 1]) for i in range(len(SEGMENTS))]
                  for k in range(units)]
    else:
        pipe, intervals = _intervals_pipeline(rule, sharing, profile, units)
        bounds = [[(pipe.starts[k][i], pipe.ends[k][i]) for i in range(len(SEGMENTS))] for k in range(units)]
    pieces = {}  # type: Dict[Tuple[int, int], List[List[Any]]]
    steps = []
    for a, b, active in intervals:
        for k, seg, speed, limit in active:
            run = pieces.setdefault((k, seg), [])
            if run and abs(run[-1][2] - speed) < 1e-9 and run[-1][3] == limit and abs(run[-1][1] - a) < 1e-15:
                run[-1][1] = b
            else:
                run.append([a, b, speed, limit])
        use = {}
        for resource in resources:
            per_unit = [0.0] * units
            for k, seg, speed, _limit in active:
                per_unit[k] += rates[seg].get(resource, 0.0) * speed
            if any(value > 0.0 for value in per_unit):
                use[resource] = per_unit
        steps.append({"t0": a, "t1": b, "active": [[k, SEGMENTS[seg]] for k, seg, _s, _l in active], "use": use})
    out_units = []
    for k in range(units):
        segments = []
        for i, name in enumerate(SEGMENTS):
            start, end = bounds[k][i]
            if end - start <= 1e-15:
                continue
            segments.append({"name": name, "start_s": start, "end_s": end, "standalone_s": profile.lengths_s[i],
                             "pieces": pieces.get((k, i), [[start, end, 1.0, None]])})
        out_units.append({"index": k, "start_s": segments[0]["start_s"], "end_s": segments[-1]["end_s"],
                          "segments": segments})
    ends = [unit["end_s"] for unit in out_units]
    mains = [next(seg["start_s"] for seg in unit["segments"] if seg["name"] != "lead") for unit in out_units]
    peak = {}
    for step in steps:
        for resource, per_unit in step["use"].items():
            peak[resource] = max(peak.get(resource, 0.0), sum(per_unit))
    return {"label": rule_label(rule, sharing),
            "rule": TIME_SHIFT if rule == TIME_SHIFT else dict(rule.canonical(), sharing=sharing),
            "units": out_units, "steps": steps, "end_s": max(ends),
            "unit_spacing_s": (mains[-1] - mains[0]) / (units - 1), "peak_use": peak}


def _profiles(result: Any, launch: str) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]], Optional[str]]:
    provenance = dict(result.launches[launch].provenance)
    return dict(provenance.get("unit_profiles") or ()), provenance.get("unit_pipeline"), \
        provenance.get("unit_pipeline_source")


def unit_pipeline_data(program: Any, arch: Any, *, options: Any = None, context: Any = None,
                       launch: Optional[str] = None, group: Optional[str] = None, units: int = 3,
                       rules: Optional[Sequence[Any]] = None, sharing: Optional[str] = None,
                       label: Optional[str] = None) -> Dict[str, Any]:
    """Consecutive units of one work group on one SM under each rule (see the module docstring)."""

    from .analysis import analyze

    if isinstance(units, bool) or not isinstance(units, int) or units < 2:
        raise ValueError("units must be an integer >= 2")
    options = options if options is not None else Options()
    result = analyze(program, arch, options=options, context=context)
    name = launch if launch is not None else next(iter(result.launches))
    if name not in result.launches:
        raise ValueError("launch %r not in %s" % (name, ", ".join(result.launches)))
    launch_result = result.launches[name]
    profiles, own, source = _profiles(result, name)
    if not profiles:    # the profile does not depend on the pipeline: build it with the Options default one
        probe = analyze(program, arch, options=replace(options, unit_overlap="producer_prefetch"), context=context)
        profiles = _profiles(probe, name)[0]
    counts = {item.group_id: item.count for item in launch_result.groups if item.group_id in profiles}
    group_id = group if group is not None else max(counts, key=lambda g: (counts[g], g))
    if group_id not in profiles:
        raise ValueError("work group %r has no unit profile (groups: %s)" % (group_id, ", ".join(sorted(profiles))))
    profile = UnitProfile.from_dict(profiles[group_id])
    own_rule = UnitPipeline(**own) if own else None
    analysed = options.unit_sharing
    sharing = sharing if sharing is not None else analysed
    if rules is None:
        rules = [TIME_SHIFT, UnitPipeline(True, 1), UnitPipeline(True, 2)]
        if own_rule is not None and own_rule not in rules:
            rules.append(own_rule)
    pairs = []  # type: List[Tuple[Any, Optional[str]]]
    for rule in rules:
        if rule == TIME_SHIFT:
            pairs.append((TIME_SHIFT, None))
        elif isinstance(rule, UnitPipeline):
            pairs.append((rule, sharing))
        elif (isinstance(rule, tuple) and len(rule) == 2 and isinstance(rule[0], UnitPipeline)
              and rule[1] in SHARING):
            pairs.append(rule)
        else:
            raise TypeError("a rule is %r, a UnitPipeline or (UnitPipeline, %s), got %r"
                            % (TIME_SHIFT, " | ".join(SHARING), rule))
    present = {resource for rates in profile.rates for resource, _rate in rates}
    order = [r for r in _RESOURCE_ORDER if r in present] + sorted(present - set(_RESOURCE_ORDER))
    compared = [_rule_data(rule, how, profile, units, order) for rule, how in pairs]
    for item, (rule, how) in zip(compared, pairs):
        item["this_launch"] = rule == own_rule and how == analysed
    shown = [r for r in order if max(item["peak_use"].get(r, 0.0) for item in compared) >= _SHOWN_FROM]
    return {
        "format": FORMAT, "label": label or getattr(program, "name", "program"),
        "program": getattr(program, "name", "program"), "arch": type(arch).__name__, "launch": name,
        "work_group": group_id, "group_units": counts.get(group_id), "units": units,
        "kernel_body_s": launch_result.kernel_body_s, "launch_pipeline": own, "launch_pipeline_source": source,
        "unit_sharing": analysed,
        "profile": profile.to_dict(), "unit_s": profile.total_s, "resources": shown,
        "hidden_resources": [r for r in order if r not in shown], "rules": compared,
    }


# ---------------------------------------------------------------------------
# HTML
# ---------------------------------------------------------------------------

_W = 1120.0
_LEFT = 150.0
_RIGHT = 14.0
_TOP = 22.0
_UROW = 24.0
_UBAR = 16.0
_SEP = 28.0
_RLANE = 38.0
_RPLOT = 30.0
_AXIS = 26.0
_EXTRA_CSS = """
:root { --over: #c7322f; }
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) { --over: #f07272; } }
:root[data-theme="dark"] { --over: #f07272; }
.slowline { stroke: var(--ink); stroke-opacity: .45; stroke-width: 1.2; }
.cap { stroke: var(--ink-2); stroke-width: 1; stroke-dasharray: 4 3; }
.over { fill: var(--over); fill-opacity: .35; stroke: var(--over); stroke-width: 1; }
.lpk.hot { fill: var(--over); font-weight: 600; }
.zoombox { fill: var(--ink); fill-opacity: .05; stroke: var(--axis); stroke-dasharray: 3 3; }
.segline { stroke: var(--surface); stroke-width: 1.5; }
.sw.slow { background-image: repeating-linear-gradient(135deg, var(--ink-2) 0 1.2px, transparent 1.2px 5px);
  border: 1px solid var(--axis); }
.sw.capl { height: 0; border-top: 1px dashed var(--ink-2); border-radius: 0; }
.sw.overl { background: var(--over); opacity: .5; }
.charttitle { font-size: 12.5px; color: var(--ink-2); margin: 0 0 4px; }
.case > div { min-width: 0; }
h1, h2 { overflow-wrap: anywhere; }
"""


def _ticks(t0: float, t1: float) -> Tuple[List[float], str, float, int]:
    span_ns = (t1 - t0) * 1e9
    raw = span_ns / 8.0
    magnitude = 10.0 ** math.floor(math.log10(raw))
    step = next(m * magnitude for m in (1.0, 2.0, 2.5, 5.0, 10.0) if raw <= m * magnitude)
    unit, divisor = ("µs", 1e3) if (t1 * 1e9) >= 20000 else ("ns", 1.0)
    decimals = next(d for d in range(5) if d == 4 or abs(round(step / divisor, d) - step / divisor) < 1e-9 * step)
    first = math.ceil(t0 * 1e9 / step - 1e-9)
    ticks = [i * step for i in range(first, int(math.floor(t1 * 1e9 / step + 1e-9)) + 1)]
    return ticks, unit, divisor, decimals


def _piece_tip(k: int, segment: Mapping[str, Any], piece: Sequence[Any]) -> str:
    a, b, speed, limit = piece
    text = "unit %d · %s (%s)\n%s – %s (%s); the segment alone takes %s" % (
        k + 1, segment["name"], _MEANING[segment["name"]], _ns(a), _ns(b), _ns(b - a), _ns(segment["standalone_s"]))
    if speed < 1.0 - 1e-9:
        text += "\nspeed %.2f%s" % (speed, " (limited by %s)" % limit if limit else "")
    else:
        text += "\nfull speed"
    return text


def _chart(index: str, item: Mapping[str, Any], data: Mapping[str, Any], t0: float, t1: float, ymax: float,
           zoom: Optional[Tuple[float, float]] = None) -> str:
    units = item["units"]
    resources = data["resources"]
    right = _W - _RIGHT
    scale = (right - _LEFT) / (t1 - t0)

    def x(t: float) -> float:
        return _LEFT + (t - t0) * scale

    unit_top = _TOP
    res_top = unit_top + len(units) * _UROW + _SEP
    bottom = res_top + len(resources) * _RLANE
    height = bottom + _AXIS
    out = ['<svg class="lanes" viewBox="0 0 %.0f %.0f" role="img" aria-label="%s">' % (_W, height, _esc(
        "%s: %d units on one SM, %d resource lanes" % (item["label"], len(units), len(resources))))]
    out.append('<defs><clipPath id="clip%s"><rect x="%.2f" y="0" width="%.2f" height="%.2f"/></clipPath>'
               '<pattern id="slow%s" patternUnits="userSpaceOnUse" width="5" height="5" patternTransform="rotate(45)">'
               '<line class="slowline" x1="0" y1="0" x2="0" y2="5"/></pattern></defs>'
               % (index, _LEFT, right - _LEFT, height, index))
    out.append('<rect class="bg" width="%.0f" height="%.0f"/>' % (_W, height))
    ticks, unit, divisor, decimals = _ticks(t0, t1)
    for i, tick in enumerate(ticks):
        tx = x(tick * 1e-9)
        out.append('<line class="grid" x1="%.2f" x2="%.2f" y1="%.2f" y2="%.2f"/>' % (tx, tx, unit_top - 4, bottom))
        out.append('<text class="ax" x="%.2f" y="%.2f" text-anchor="middle">%s</text>'
                   % (tx, bottom + 16, "%.*f%s" % (decimals, tick / divisor, " " + unit if i == 0 else "")))
    out.append('<text class="sep" x="12" y="%.2f">units on this SM</text>' % (unit_top - 8))
    for k in range(len(units)):
        top = unit_top + k * _UROW
        out.append('<line class="lane" x1="0" x2="%.0f" y1="%.2f" y2="%.2f"/>' % (_W, top + _UROW, top + _UROW))
        out.append('<text class="ln" x="12" y="%.2f">unit %d</text>' % (top + _UROW / 2 + 4, k + 1))
    out.append('<line class="pl" x1="0" x2="%.0f" y1="%.2f" y2="%.2f"/>' % (_W, res_top, res_top))
    out.append('<text class="sep" x="12" y="%.2f">share of each resource used (dashed: the SM\'s share)</text>'
               % (res_top - 8))
    sy = _RPLOT / ymax
    for j, resource in enumerate(resources):
        top = res_top + j * _RLANE
        base = top + _RLANE - 4
        out.append('<line class="lane" x1="0" x2="%.0f" y1="%.2f" y2="%.2f"/>' % (_W, top + _RLANE, top + _RLANE))
        out.append('<text class="ln" x="12" y="%.2f">%s</text>' % (base - 8, _esc(resource)))
        peak = item["peak_use"].get(resource, 0.0)
        out.append('<text class="lp lpk%s" x="%.2f" y="%.2f" text-anchor="end"><title>%s</title>max %.2f</text>' % (
            " hot" if peak > 1.0 + 1e-6 else "", _LEFT - 10, base - 8,
            _esc("largest use of %s by all units together, as a share of the SM's" % resource), peak))
    if zoom is not None:
        out.append('<rect class="zoombox" x="%.2f" y="%.2f" width="%.2f" height="%.2f"/>'
                   % (x(zoom[0]), unit_top - 4, max(x(zoom[1]) - x(zoom[0]), 1.0), bottom - unit_top + 4))
        out.append('<text class="wl" x="%.2f" y="%.2f">zoomed below</text>' % (x(zoom[0]) + 3, unit_top - 8))
    bars = []
    for k, unit_item in enumerate(units):
        top = unit_top + k * _UROW + (_UROW - _UBAR) / 2
        cls = "f%d" % (k % len(_PALETTE))
        for segment in unit_item["segments"]:
            for piece in segment["pieces"]:
                a, b, speed = piece[0], piece[1], piece[2]
                tip = _esc(_piece_tip(k, segment, piece))
                bars.append('<rect class="bar %s" data-ph="u%d" x="%.2f" y="%.2f" width="%.2f" height="%.2f">'
                            '<title>%s</title></rect>' % (cls, k, x(a), top, max(x(b) - x(a), 0.6), _UBAR, tip))
                if speed < 1.0 - 1e-9:
                    bars.append('<rect fill="url(#slow%s)" x="%.2f" y="%.2f" width="%.2f" height="%.2f" '
                                'pointer-events="none"/>' % (index, x(a), top, max(x(b) - x(a), 0.6), _UBAR))
            label = _fit(_LABEL_IN_BAR[segment["name"]], min(x(segment["end_s"]), right) - max(x(segment["start_s"]),
                                                                                          _LEFT) - 6, 10)
            if label:
                bars.append('<text class="bl t%d" x="%.2f" y="%.2f">%s</text>'
                            % (k % len(_PALETTE), max(x(segment["start_s"]), _LEFT) + 3, top + _UBAR - 4, label))
            bars.append('<line class="segline" x1="%.2f" x2="%.2f" y1="%.2f" y2="%.2f"/>'
                        % (x(segment["end_s"]), x(segment["end_s"]), top, top + _UBAR))
    for step in item["steps"]:
        a, b = step["t0"], step["t1"]
        if b < t0 or a > t1:
            continue
        names = "; ".join("unit %d %s" % (k + 1, seg) for k, seg in step["active"])
        for j, resource in enumerate(resources):
            per_unit = step["use"].get(resource)
            if not per_unit:
                continue
            base = res_top + j * _RLANE + _RLANE - 4
            total, cum = sum(per_unit), 0.0
            for k, value in enumerate(per_unit):
                if value <= 1e-6:
                    continue
                y0, y1 = base - (cum + min(value, ymax - cum)) * sy, base - cum * sy
                bars.append('<rect class="bar f%d" data-ph="u%d" x="%.2f" y="%.2f" width="%.2f" height="%.2f">'
                            '<title>%s</title></rect>' % (
                                k % len(_PALETTE), k, x(a), y0, max(x(b) - x(a), 0.6), max(y1 - y0, 0.0),
                                _esc("%s · unit %d uses %.2f of the SM's share\n%s – %s\nall units: %.2f (%s)" % (
                                    resource, k + 1, value, _ns(a), _ns(b), total, names))))
                cum += value
            if total > 1.0 + 1e-6:
                y_top = base - min(total, ymax) * sy
                bars.append('<rect class="over" data-ph="over" x="%.2f" y="%.2f" width="%.2f" height="%.2f">'
                            '<title>%s</title></rect>'
                            % (x(a), y_top, max(x(b) - x(a), 0.6), (min(total, ymax) - 1.0) * sy, _esc(
                                "%s used %.2f times the SM's share (%s – %s): counted more than once" % (
                                    resource, total, _ns(a), _ns(b)))))
    for j in range(len(resources)):
        cap = res_top + j * _RLANE + _RLANE - 4 - sy
        bars.append('<line class="cap" x1="%.2f" x2="%.2f" y1="%.2f" y2="%.2f"/>' % (_LEFT, right, cap, cap))
    out.append('<g clip-path="url(#clip%s)">%s</g></svg>' % (index, "".join(bars)))
    return "".join(out)


def _stats(item: Mapping[str, Any], data: Mapping[str, Any]) -> str:
    units = data["units"]
    rows = [("one unit alone", _us(data["unit_s"])),
            ("spacing of units (main part to main part)", _us(item["unit_spacing_s"])),
            ("hidden per unit", _ns(data["unit_s"] - item["unit_spacing_s"])),
            ("%d units end at" % units, _us(item["end_s"]))]
    tags = []
    if item.get("this_launch"):
        tags.append('<span class="tag">the rule this launch was analysed with (%s)</span>'
                    % _esc(data["launch_pipeline_source"]))
    if item["rule"] == TIME_SHIFT:
        tags.append('<span class="tag">removed in TileSight 0bfa5f1; shown for comparison</span>')
    return '<dl class="stats">%s</dl>%s' % ("".join(
        '<div><dt>%s</dt><dd>%s</dd></div>' % (_esc(name), _esc(value)) for name, value in rows),
        ('<div class="legend">%s</div>' % "".join(tags)) if tags else "")


def _legend(data: Mapping[str, Any]) -> str:
    units = ['<span><i class="sw s%d"></i>unit %d</span>' % (k % len(_PALETTE), k + 1) for k in range(data["units"])]
    kinds = ['<span>segments are labelled in the bars: lead · main · tail</span>',
             '<span><i class="sw slow"></i>slowed by sharing</span>',
             '<span><i class="sw capl"></i>the SM\'s share</span>',
             '<span><i class="sw overl"></i>above the SM\'s share</span>']
    return '<div class="legend">%s</div>' % "".join(units + kinds)


def _profile_table(data: Mapping[str, Any]) -> str:
    bounds = data["profile"]["bounds_s"]
    rows = []
    for i, name in enumerate(SEGMENTS):
        rates = data["profile"]["rates"].get(name, {})
        shown = sorted(rates.items(), key=lambda kv: -kv[1])
        rows.append("<tr><td>%s</td><td>%s</td><td class=\"num\">%s – %s</td><td class=\"num\">%s</td><td>%s</td></tr>"
                    % (name, _esc(_MEANING[name]), _ns(bounds[i]), _ns(bounds[i + 1]), _ns(bounds[i + 1] - bounds[i]),
                       _esc(", ".join("%s %.2f" % kv for kv in shown)) or "–"))
    return ('<details><summary>Unit profile of work group %s (demand rates, 1 = the SM\'s share)</summary>'
            '<div class="tbl"><table><thead><tr><th>segment</th><th>what</th><th>in the unit</th><th>length</th>'
            '<th>demand per resource</th></tr></thead><tbody>%s</tbody></table></div></details>'
            % (_esc(data["work_group"]), "".join(rows)))


def _zoom_window(data: Mapping[str, Any]) -> Tuple[float, float]:
    """The first hand-over: from the second unit's start to the first unit's end, over every rule."""

    starts = [item["units"][1]["start_s"] for item in data["rules"]]
    ends = [item["units"][0]["end_s"] for item in data["rules"]]
    a, b = min(starts), max(max(ends), max(starts))
    margin = 0.08 * max(b - a, 1e-9)
    return max(0.0, a - margin), b + margin


def render_unit_pipeline_html(data: Any, *, title: Optional[str] = None, standalone: bool = True) -> str:
    """One self-contained HTML page for one or several ``unit_pipeline_data`` results (a selector per rule).

    ``standalone=False`` leaves out the document wrapper (doctype, html, head and body tags) for hosts that
    supply their own.
    """

    sets = [data] if isinstance(data, Mapping) else list(data)
    if not sets:
        raise ValueError("render_unit_pipeline_html: nothing to draw")
    cases = [(d, item) for d in sets for item in d["rules"]]
    if title is None:
        title = "%s unit pipeline" % sets[0]["label"] if len(sets) == 1 else "TileSight unit pipelines"
    style = _css() + _EXTRA_CSS
    head = '<title>%s</title>\n<meta name="generator" content="%s">\n<style>%s</style>\n' % (_esc(title), FORMAT, style)
    parts = []
    if standalone:
        parts.append('<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
                     '<meta name="viewport" content="width=device-width, initial-scale=1">\n%s</head>\n<body>\n' % head)
    else:
        parts.append(head)
    parts.append('<main>\n<header><h1>%s</h1><p class="lede">Consecutive work units of one work group on one SM. '
                 'Upper lanes: one per unit, its segments (lead, main, tail) over time; hatched where sharing with '
                 'another unit slows it. Lower lanes: one per resource, the share of it each unit uses, stacked; '
                 'the dashed line is the SM\'s share. Hover a bar for times and speeds.</p></header>\n' % _esc(title))
    if len(cases) > 1:
        parts.append('<div class="picker" role="group" aria-label="Rule">%s</div>\n' % "".join(
            '<button type="button" aria-pressed="%s" aria-controls="case-%d">%s</button>'
            % ("true" if i == 0 else "false", i, _esc(("%s · " % d["label"] if len(sets) > 1 else "")
                                                     + ("time shift (old)" if item["rule"] == TIME_SHIFT else
                                                        "N = %d" % item["rule"]["accumulators"]
                                                        + ("" if item["rule"]["producer_prefetch"] else ", no prefetch")
                                                        + " · " + _SHARING_TEXT[item["rule"]["sharing"]]
                                                        + (" (this launch)" if item.get("this_launch") else ""))))
            for i, (d, item) in enumerate(cases)))
    for i, (d, item) in enumerate(cases):
        ymax = max([1.0] + [max(other["peak_use"].values() or [0.0]) for other in d["rules"]])
        ymax = math.ceil(ymax * 4.0 - 1e-9) / 4.0
        span = max(other["end_s"] for other in d["rules"])
        zoom = _zoom_window(d)
        meta = "%s%s on %s · launch %s · work group %s (%s units in the launch) · %d consecutive units on one SM" % (
            "%s · " % d["label"] if d["label"] != d["program"] else "", d["program"], d["arch"], d["launch"],
            d["work_group"], d["group_units"], d["units"])
        notes = []
        if d["hidden_resources"]:
            notes.append("Not drawn (never above 10%% of the SM's share): %s." % ", ".join(d["hidden_resources"]))
        if item["rule"] == TIME_SHIFT:
            notes.append("Each unit starts min(lead, previous tail) before the previous unit ends and every segment "
                         "keeps its full speed: where they overlap, the lanes above the dashed line show the share "
                         "used more than once.")
        elif item["rule"]["sharing"] == "older_first":
            notes.append("Segments running together take each resource in unit order: the earlier unit takes what "
                         "it needs, the later one what is left (requests issued earlier are served first). A segment "
                         "runs at its smallest taken / demanded ratio, so no lane goes above the dashed line.")
        else:
            notes.append("Segments running together share each resource max-min fairly (demands below the fair "
                         "share are served in full, the rest split what is left); a segment runs at its smallest "
                         "allocated / demanded ratio, so no lane goes above the dashed line.")
        parts.append(
            '<section class="case" id="case-%d" aria-labelledby="case-%d-title"><div><h2 id="case-%d-title">%s</h2>'
            '<p class="meta">%s</p></div>%s<div><p class="charttitle">Whole run</p><div class="chart">%s</div></div>'
            '<div><p class="charttitle">Zoomed: the first hand-over (%s – %s)</p><div class="chart">%s</div></div>'
            '%s<ul class="notes">%s</ul>%s</section>\n' % (
                i, i, i, _esc(item["label"]), _esc(meta), _stats(item, d),
                _chart("%da" % i, item, d, 0.0, span, ymax, zoom), _ns(zoom[0]), _ns(zoom[1]),
                _chart("%db" % i, item, d, zoom[0], zoom[1], ymax), _legend(d),
                "".join("<li>%s</li>" % _esc(note) for note in notes), _profile_table(d)))
    parts.append(
        '<footer class="howto"><b>Reading the page</b><ul>'
        '<li>A unit\'s schedule is cut at its own times: lead (until its first op that is not a global load), '
        'main_a (until the end of its last global load on the load engine), main_b, tail (last iterations\' drain '
        'and the epilogue). Each segment\'s demand on a resource is that resource\'s busy time inside the segment '
        'divided by the segment length, from the unit\'s own schedule.</li>'
        '<li>Rules (UnitPipeline): the next unit\'s lead starts at the previous unit\'s producer-free point '
        '(producer_prefetch); its main part waits for the previous main part and for the tail of the unit '
        'N = accumulators places earlier; tails run one at a time. Sharing: earlier unit first (the default, '
        'Options.unit_sharing="older_first") or fair shares ("fair").</li>'
        '<li>Resource lanes show use, not reservations inside a unit: demand x speed of every active segment.</li>'
        '<li>The whole launch is in the Perfetto trace '
        '(<code>export_perfetto</code>), each unit with its segments.</li>'
        '</ul></footer>\n</main>\n<div class="tip" id="tip" role="tooltip" hidden></div>\n<script>%s</script>\n'
        % _SCRIPT)
    if standalone:
        parts.append('</body>\n</html>\n')
    return "".join(parts)


def export_unit_pipeline_html(path: str, program: Any, arch: Any, *, title: Optional[str] = None,
                              standalone: bool = True, **kwargs: Any) -> str:
    """``unit_pipeline_data`` (keyword arguments passed on) rendered by ``render_unit_pipeline_html`` into ``path``."""

    page = render_unit_pipeline_html(unit_pipeline_data(program, arch, **kwargs), title=title, standalone=standalone)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(page)
    return path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _rule(text: str) -> Any:
    """``time_shift``, ``N`` (producer prefetch with N accumulators) or ``noprefetch:N``, each optionally with
    ``@older_first`` or ``@fair``."""

    if text == TIME_SHIFT:
        return TIME_SHIFT
    body, _sep, sharing = text.partition("@")
    prefetch = not body.startswith("noprefetch:")
    try:
        pipeline = UnitPipeline(producer_prefetch=prefetch, accumulators=int(body.split(":")[-1]))
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected time_shift, N or noprefetch:N[@sharing], got %r" % text) from error
    if not sharing:
        return pipeline
    if sharing not in SHARING:
        raise argparse.ArgumentTypeError("sharing %r: one of %s" % (sharing, ", ".join(SHARING)))
    return (pipeline, sharing)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m tilesight.program.unit_swimlane",
        description="Write the unit-pipeline swimlane of an example program as one self-contained HTML file.")
    parser.add_argument("--example", required=True, help="builder of program.examples, e.g. gemm_program")
    parser.add_argument("--arch", default="h200", help="h200, b200 or module:Class (set_to_microbench() applied)")
    parser.add_argument("--kw", action="append", default=[], type=_keyword, metavar="KEY=VALUE",
                        help="builder keyword argument, a Python literal (repeatable)")
    parser.add_argument("--rule", action="append", type=_rule, metavar="RULE",
                        help="time_shift, N or noprefetch:N, optionally @older_first or @fair (repeatable; "
                             "default: time_shift, 1, 2, the launch's)")
    parser.add_argument("--units", type=int, default=3)
    parser.add_argument("--launch")
    parser.add_argument("--group")
    parser.add_argument("--unit-overlap", default="producer_prefetch", choices=("none", "producer_prefetch"),
                        help="Options.unit_overlap of the analysis (the launch's own rule when it declares none)")
    parser.add_argument("--sharing", default="older_first", choices=SHARING,
                        help="Options.unit_sharing of the analysis and of the rules without @sharing")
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
    options = Options(cache="fast", ii_mode="periodic_best", unit_overlap=args.unit_overlap,
                      unit_sharing=args.sharing)
    title = "%s(%s) on %s" % (args.example, ", ".join("%s=%r" % item for item in args.kw), type(arch).__name__)
    export_unit_pipeline_html(args.output, program, arch, title=title, options=options, context=context,
                              launch=args.launch, group=args.group, units=args.units, rules=args.rule)
    print(args.output)
    return 0


__all__ = ["TIME_SHIFT", "export_unit_pipeline_html", "render_unit_pipeline_html", "rule_label", "unit_pipeline_data"]


if __name__ == "__main__":
    raise SystemExit(main())
