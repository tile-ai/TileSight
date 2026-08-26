"""Pure rendering helpers for the command-line interface."""

from __future__ import annotations

import json
import math
from typing import Any, Mapping

from .cli_contracts import canonical_json


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _time(value: Any) -> str:
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        return "unknown"
    if not math.isfinite(seconds):
        return "invalid"
    absolute = abs(seconds)
    if absolute < 1e-6:
        return f"{seconds * 1e9:.3f} ns"
    if absolute < 1e-3:
        return f"{seconds * 1e6:.3f} us"
    if absolute < 1.0:
        return f"{seconds * 1e3:.3f} ms"
    return f"{seconds:.6f} s"


def _cost_summary(report: Mapping[str, Any]) -> str:
    outcome = _mapping(report.get("outcome"))
    cost = _mapping(_mapping(outcome.get("coverage")).get("cost"))
    if cost and any(
        name in cost
        for name in (
            "exact_count",
            "mixed_evidence_count",
            "capacity_bound_count",
            "unresolved_count",
        )
    ):
        return (
            f"exact={cost.get('exact_count', 0)} "
            f"mixed={cost.get('mixed_evidence_count', 0)} "
            f"capacity={cost.get('capacity_bound_count', 0)} "
            f"unresolved={cost.get('unresolved_count', 0)}"
        )
    calibration = _mapping(report.get("calibration"))
    matches = _mapping(calibration.get("match_summary"))
    if matches:
        return (
            f"exact={matches.get('exact', 0)} mixed=0 capacity=0 "
            f"unresolved={matches.get('missing', 0)}"
        )
    return "unavailable"


def _estimate_lines(report: Mapping[str, Any]) -> list[str]:
    outcome = _mapping(report.get("outcome"))
    estimates = outcome.get("estimates")
    if not isinstance(estimates, list):
        return []
    by_scope: dict[str, dict[str, Any]] = {}
    for estimate in estimates:
        if not isinstance(estimate, Mapping):
            continue
        by_scope.setdefault(str(estimate.get("scope")), {})[
            str(estimate.get("order_policy"))
        ] = estimate.get("value_s")
    lines = []
    for scope in ("kernel_body", "kernel_total"):
        values = by_scope.get(scope)
        if not values:
            continue
        label = "body" if scope == "kernel_body" else "total"
        best = values.get("model_best", values.get("fixed", values.get("realized")))
        worst = values.get("model_worst", best)
        lines.append(f"{label}:   best {_time(best)} | worst {_time(worst)}")
    return lines


def _visible_diagnostics(report: Mapping[str, Any], *, verbose: bool) -> list[Mapping[str, Any]]:
    values: list[Mapping[str, Any]] = []
    stages = report.get("stages")
    if isinstance(stages, list):
        for stage in stages:
            if not isinstance(stage, Mapping):
                continue
            diagnostics = stage.get("diagnostics")
            if isinstance(diagnostics, list):
                values.extend(item for item in diagnostics if isinstance(item, Mapping))
    outcome = _mapping(report.get("outcome"))
    diagnostics = outcome.get("diagnostics")
    if isinstance(diagnostics, list):
        values.extend(item for item in diagnostics if isinstance(item, Mapping))
    visible = []
    seen = set()
    for item in values:
        if not verbose and item.get("severity") not in ("warning", "error"):
            continue
        identity = tuple(
            item.get(name)
            for name in (
                "code",
                "severity",
                "message",
                "boundary",
                "stage",
                "source_path",
            )
        )
        if identity in seen:
            continue
        seen.add(identity)
        visible.append(item)
    return visible


def render_human(report: Mapping[str, Any], *, verbose: bool = False) -> str:
    lines = [f"status: {report.get('overall_status', 'failed')}"]
    entry = _mapping(report.get("entry"))
    if entry:
        lines.append(
            "entry:  "
            f"{entry.get('canonical_file')}:{entry.get('function_qualname')} "
            f"-> {entry.get('prim_func_name')}"
        )
    provenance = _mapping(report.get("analysis_provenance"))
    device = _mapping(report.get("device"))
    device_text = (
        f"device {device.get('ordinal')} ({device.get('name')})"
        if device
        else "device not queried"
    )
    if provenance:
        lines.append(
            f"target: {provenance.get('gpu_profile') or 'unknown'} / "
            f"{provenance.get('target_arch') or 'unknown'} / {device_text}"
        )
    outcome = _mapping(report.get("outcome"))
    if outcome:
        lines.append(
            f"model:  {outcome.get('model_semantics')} "
            f"(physical attainability validated="
            f"{str(bool(outcome.get('physical_attainability_validated'))).lower()})"
        )
    lines.append(f"cost:   {_cost_summary(report)}")
    lines.extend(_estimate_lines(report))
    plan = _mapping(report.get("plan"))
    facts_digest = plan.get("facts_digest")
    calibration = _mapping(report.get("calibration"))
    pack_id = calibration.get("pack_id")
    if facts_digest or pack_id:
        digest_text = str(facts_digest) if facts_digest else "unavailable"
        if facts_digest and not verbose and len(digest_text) > 12:
            digest_text = digest_text[:12] + "..."
        lines.append(
            f"facts:  {digest_text} | calibration {pack_id or 'none'}"
        )
    diagnostics = _visible_diagnostics(report, verbose=verbose)
    if diagnostics:
        lines.append("diagnostics:")
        for item in diagnostics:
            boundary = f" @{item.get('boundary')}" if item.get("boundary") else ""
            lines.append(
                f"  - [{item.get('severity', 'warning')}] {item.get('code', 'UNKNOWN')}"
                f"{boundary}: {item.get('message', '')}"
            )
    if verbose:
        stages = report.get("stages")
        if isinstance(stages, list):
            lines.append("stages:")
            for stage in stages:
                if not isinstance(stage, Mapping):
                    continue
                lines.append(
                    f"  - {stage.get('stage')}: {stage.get('status')} "
                    f"requested={stage.get('requested')} duration={_time(stage.get('duration_s'))}"
                )
                hashes = _mapping(stage.get("artifact_hashes"))
                if hashes:
                    lines.append(f"    hashes={json.dumps(hashes, sort_keys=True)}")
    return "\n".join(lines) + "\n"


def render_json(report: Mapping[str, Any]) -> str:
    return canonical_json(report)


__all__ = ["render_human", "render_json"]
