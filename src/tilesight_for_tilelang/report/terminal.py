"""Pure rendering helpers for the command-line interface."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from typing import Any

from tilesight_for_tilelang.contracts.codec.documents import canonical_document_json as canonical_json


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
    values = report.get("numeric_results")
    if not isinstance(values, list) or not values:
        return "not resolved"
    phase_count = sum(
        int(item.get("phase_cost_count", 0))
        for item in values
        if isinstance(item, Mapping)
    )
    contexts = sum(
        int(item.get("context_count", 0))
        for item in values
        if isinstance(item, Mapping)
    )
    return f"resolved phases={phase_count} contexts={contexts}"


def _estimate_lines(report: Mapping[str, Any]) -> list[str]:
    results = report.get("numeric_results")
    if not isinstance(results, list):
        return []
    lines: list[str] = []
    for result in results:
        if not isinstance(result, Mapping):
            continue
        request_id = str(result.get("request_id", "request"))
        periodic = result.get("periodic")
        if isinstance(periodic, list):
            for estimate in periodic:
                if isinstance(estimate, Mapping):
                    lines.append(
                        f"{request_id}/{estimate.get('region_id')}: "
                        f"II {_time(estimate.get('selected_ii_s'))} "
                        f"[best {_time(estimate.get('best_ii_s'))}, "
                        f"worst {_time(estimate.get('worst_ii_s'))}]"
                    )
        native = result.get("native")
        if isinstance(native, Mapping):
            lines.append(
                f"{request_id}: body {_time(native.get('kernel_body_s'))} | "
                f"total {_time(native.get('total_s'))}"
            )
    return lines


def _memory_lines(report: Mapping[str, Any]) -> list[str]:
    results = report.get("numeric_results")
    if not isinstance(results, list):
        return []
    lines = []
    for result in results:
        if not isinstance(result, Mapping):
            continue
        memory = _mapping(result.get("memory_analysis"))
        if not memory:
            continue
        request_id = str(result.get("request_id", "request"))
        status = str(memory.get("status", "unknown"))
        used = bool(memory.get("used_for_latency", False))
        hierarchy = memory.get("hierarchy")
        records = len(hierarchy) if isinstance(hierarchy, list) else 0
        detail = "used by latency" if used else str(memory.get("reason_code") or "not used")
        lines.append(
            f"memory {request_id}: {status}, hierarchy records={records}, {detail}"
        )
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
    numeric = report.get("numeric_results")
    if isinstance(numeric, list):
        for result in numeric:
            diagnostics = result.get("diagnostics") if isinstance(result, Mapping) else None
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
    numeric = report.get("numeric_results")
    if isinstance(numeric, list):
        lines.append(f"model:  official TileSight requests={len(numeric)}")
    lines.append(f"cost:   {_cost_summary(report)}")
    lines.extend(_estimate_lines(report))
    lines.extend(_memory_lines(report))
    plan = _mapping(report.get("semantic_plan"))
    facts_digest = plan.get("facts_digest")
    calibration = _mapping(report.get("calibration"))
    pack_id = calibration.get("profile_id")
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
