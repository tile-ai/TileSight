"""Export serialized model schedules to Perfetto's Chrome Trace JSON importer."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from tilesight_for_tilelang.contracts.codec.json import content_digest
from tilesight_for_tilelang.contracts.results.source import validate_source_report_payload
from .io import atomic_write_json
from .renderers import ReportRenderError, _exclusive_target_lock


_SCOPE = "Bounded periodic steady-state illustration; model times, not GPU measurements"
_NOTES = [
    "Repetition indices are synthetic; this is not startup, drain, or a full grid/CTA schedule.",
    "Resource service windows are model reservations, not measured hardware utilization.",
    "Native kernel totals have no placement on this local periodic time axis.",
    "Perfetto quantizes to nanoseconds; original seconds remain in slice details.",
]


def _time(value: Any) -> float:
    # Perfetto timestamps are signed 64-bit nanoseconds, even for JSON input.
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or value < 0 or value >= (2**63 - 1) / 1e9):
        raise ValueError("Perfetto timing must be nonnegative and fit signed 64-bit nanoseconds")
    return value


def _unique_pairs(pairs: list, label: str) -> dict:
    result = {}
    for pair in pairs:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError(f"malformed {label} pair")
        key, value = pair
        if not isinstance(key, str) or not key or key in result:
            raise ValueError(f"invalid or duplicate {label} ID")
        result[key] = value
    return result


def _select_loop(loops: list, loop_id: str | None) -> tuple[int, dict] | None:
    if loop_id is None and not loops:
        return None
    matches = [(i, loop) for i, loop in enumerate(loops)
               if loop_id is None or loop.get("annotation_id") == loop_id]
    if len(matches) != 1:
        raise ValueError("select exactly one periodic loop by annotation loop_id")
    return matches[0]


def _assign_tracks(slices: list[dict]) -> list[dict]:
    """Pack non-overlapping windows; reserve distinct lanes for quantized ties."""
    tracks = []
    groups: dict[tuple[int, str, str], list[dict]] = {}
    for event in slices:
        category = event['cat']
        name = event['args'].get('resource', event['args']['phase_id'])
        if category == 'model.dependency_endpoint':
            name = 'Dependency endpoints (zero duration)'
        elif event['args'].get('workload_owner') is False and category == 'model.phase_completion':
            name = 'Control nodes (zero work)'
        group = (event.get('pid', 1), category, name)
        groups.setdefault(group, []).append(event)
    for (pid, category, name), events in sorted(groups.items()):
        lanes: list[tuple[int, int, int]] = []
        for event in sorted(events, key=lambda e: (e["ts"], e["name"])):
            start = event["args"].get("display_start_ns", math.floor(event["ts"] * 1000))
            end = event["args"].get("display_end_ns", math.ceil((event["ts"] + event["dur"]) * 1000))
            lane = next((i for i, (_, previous_start, previous_end) in enumerate(lanes)
                         if start > previous_start and start >= previous_end), len(lanes))
            if lane == len(lanes):
                tid = len(tracks) + 2  # Track 1 contains report information only.
                tracks.append({"ph": "M", "pid": pid, "tid": tid, "name": "thread_name",
                               "args": {"name": f"{category} / {name} / lane {lane + 1}"}})
                lanes.append((tid, start, end))
            tid = lanes[lane][0]
            lanes[lane] = (tid, start, end)
            event["tid"] = tid
    return tracks


def _loop_slices(loop: dict, index: int, scenario: str, count: int, metadata: dict) -> list[dict]:
    starts_key = f"{scenario}_phase_starts_s"
    starts = _unique_pairs(loop.get(starts_key, []), "phase start")
    phases = _unique_pairs([[p["phase_id"], p] for p in loop.get("phases", [])], "phase")
    if starts.keys() - phases.keys():
        raise ValueError("phase starts reference unknown phases")
    for start in starts.values():
        _time(start)
    dependencies = loop.get("dependencies", [])
    for dependency in dependencies:
        distance = dependency["iteration_distance"]
        if type(distance) is not int or distance < 0:
            raise ValueError("dependency iteration_distance must be a nonnegative integer")
        if any(dependency[key] not in phases for key in ("source_phase_id", "target_phase_id")):
            raise ValueError("dependency references unknown phase")
    ii = loop.get(f"{scenario}_ii_s")
    if ii is not None:
        _time(ii)
    metadata.update({
        "loop_id": loop["annotation_id"], "region_id": loop["resolved_region_id"],
        "loop_status": loop.get("status"), "ii_s": ii,
        "search_status": {True: "search_complete", False: "search_incomplete", None: "unknown"}[loop.get("search_complete")],
        "loop_evidence": {key: loop[key] for key in (
            "official_callable", "search_complete", "orderings_explored", "search_config",
            "token_buffers", "resource_orders", "lower_bounds_s", "reason", f"{scenario}_resource_orders") if key in loop},
        "dependencies": dependencies, "omitted_phases": [],
        "omitted_boundary_flows": 0, "omitted_missing_phase_flows": 0,
    })
    slices = []
    endpoints = {}
    for phase_id, phase in sorted(phases.items()):
        reason = None
        if loop.get("status") == "unsupported" or phase.get("status") == "unsupported":
            reason = "unsupported"
        elif ii is None or ii <= 0:
            reason = "missing_positive_scenario_ii"
        elif phase_id not in starts:
            reason = "missing_scenario_start"
        elif phase.get("latency_s") is None:
            reason = "missing_phase_latency"
        if reason:
            metadata["omitted_phases"].append({"phase_id": phase_id, "reason": reason})
            continue
        latency = _time(phase["latency_s"])
        related = [d for d in dependencies if phase_id in (d["source_phase_id"], d["target_phase_id"])]
        for repetition in range(count):
            start = _time(starts[phase_id] + repetition * ii)
            _time(start + latency)
            args = {
                "phase_id": phase_id, "repetition": repetition, "loop_id": loop["annotation_id"],
                "region_id": loop["resolved_region_id"], "start_s": start, "duration_s": latency,
                "base_start_s": starts[phase_id], "ii_s": ii, "scenario": scenario,
                "phase_evidence": phase, "dependencies": related,
                "source_field": f"tilesight_periodic.loops[{index}].{starts_key}[{phase_id}]",
            }
            event = {"ph": "X", "pid": 1, "cat": "model.phase_completion",
                     "name": f"{phase_id} [repeat {repetition}]", "ts": start * 1e6,
                     "dur": latency * 1e6, "args": args}
            slices.append(event)
            endpoints[phase_id, repetition] = event
            for resource in phase.get("resources", []):
                offset = _time(resource.get("offset_s", 0))
                service = _time(resource["service_time_s"])
                resource_start = _time(start + offset)
                _time(resource_start + service)
                slices.append({"ph": "X", "pid": 1, "cat": "model.resource_service",
                    "name": event["name"], "ts": resource_start * 1e6, "dur": service * 1e6,
                    "args": {"phase_id": phase_id, "repetition": repetition,
                             "resource": resource["resource"], "owner": resource.get("owner"),
                             "start_s": resource_start, "duration_s": service, "offset_s": offset,
                             "source_field": f"tilesight_periodic.loops[{index}].phases[{phase_id}].resources"}})
    tracks = _assign_tracks(slices)
    flows = []
    for dependency_index, dependency in enumerate(dependencies):
        for repetition in range(count):
            target_repetition = repetition + dependency["iteration_distance"]
            if target_repetition >= count:
                metadata["omitted_boundary_flows"] += 1
                continue
            source = endpoints.get((dependency["source_phase_id"], repetition))
            target = endpoints.get((dependency["target_phase_id"], target_repetition))
            if source is None or target is None:
                metadata["omitted_missing_phase_flows"] += 1
                continue
            flow_id = dependency_index * count + repetition + 1
            args = {**dependency, "source_repetition": repetition, "target_repetition": target_repetition,
                    "source_completion_s": source["args"]["start_s"] + source["args"]["duration_s"],
                    "target_start_s": target["args"]["start_s"]}
            for kind, endpoint in (("s", source), ("f", target)):
                flow = {"ph": kind, "pid": 1, "tid": endpoint["tid"], "ts": endpoint["ts"],
                        "cat": "model.dependency", "name": "phase dependency", "id": flow_id, "args": args}
                if kind == "f":
                    flow["bp"] = "e"
                flows.append(flow)
    metadata["phase_slices"] = len(endpoints)
    metadata["resource_slices"] = len(slices) - len(endpoints)
    metadata["flows"] = len(flows) // 2
    metadata["coverage"] = "periodic_window" if endpoints else "metadata_only"
    return tracks + slices + flows


def build_perfetto_trace(
    payload: dict[str, Any], *, loop_id: str | None = None,
    scenario: str = "best", iterations: int = 4, schedule_id: str | None = None,
    thresholds: dict | None = None,
) -> dict[str, Any]:
    """Build one source-model loop/scenario trace; no model execution or GPU access.

    Repetitions are bounded to 32 and to a known loop trip count. Missing
    periodic starts produce explicit metadata, never inferred phase placement.
    """
    if not isinstance(payload, dict):
        raise ValueError("Perfetto export requires a source-profile payload dictionary")
    if payload.get("schema_version") == "tilesight-joint-result/v1":
        from .joint import joint_source_payload
        payload = joint_source_payload(payload)
    if scenario not in ("best", "worst"):
        raise ValueError("scenario must be best or worst")
    if type(iterations) is not int or not 1 <= iterations <= 32:
        raise ValueError("iterations must be an integer from 1 to 32")
    payload = validate_source_report_payload(payload)
    native = payload.get("tilesight_native_latency", {})
    metadata = {
        "schema_version": "tilesight-perfetto-model/v1", "source_schema": payload["schema_version"],
        "source_digest": content_digest(payload),
        "source_status": payload["status"], "scope": _SCOPE, "notes": list(_NOTES),
        "scenario": scenario, "requested_repetitions": iterations, "expanded_repetitions": 0,
        "coverage": "metadata_only", "entry": payload.get("entry", {}),
        "error": payload.get("error"), "phase_slices": 0, "resource_slices": 0, "flows": 0,
        "native_summary": {key: native[key] for key in (
            "architecture", "upstream_revision", "status", "assumptions",
            "periodic_best_order", "periodic_worst_order") if key in native},
        "unplaced_native_phase_count": len(native.get("phase_timings", [])),
        "assumptions": (payload.get("value_analysis") or {}).get("assumptions", []),
    }
    if loop_id is not None and schedule_id is not None:
        raise ValueError("select loop_id or schedule_id, not both")
    periodic = payload.get("tilesight_periodic", {})
    loops = periodic.get("loops", [])
    pipeline = periodic.get("source_pipeline")
    if schedule_id is not None:
        if not pipeline or (pipeline.get("report_schedule") or {}).get("schedule_id") != schedule_id:
            raise ValueError("unknown source schedule_id")
    if loops and pipeline and loop_id is None and schedule_id is None:
        raise ValueError("select loop_id or schedule_id for ambiguous schedule sources")
    use_pipeline = pipeline is not None and loop_id is None and (not loops or schedule_id is not None)
    selected = None if use_pipeline else _select_loop(loops, loop_id)
    events = []
    if use_pipeline and payload["status"] != "failed":
        from ._source_schedule import source_schedule_events
        try:
            events = source_schedule_events(payload, scenario, iterations, metadata)
        except (KeyError, TypeError, AttributeError) as error:
            raise ValueError("malformed source schedule payload") from error
    elif selected is not None and payload["status"] != "failed":
        index, loop = selected
        trip_count = loop.get("iterations")
        if trip_count is not None and (type(trip_count) is not int or trip_count < 0):
            raise ValueError("loop iterations must be a nonnegative integer or null")
        count = iterations if trip_count is None else min(iterations, trip_count)
        metadata.update(expanded_repetitions=count, loop_iterations=trip_count,
                        repetition_range=[0, count], repetition_range_end_exclusive=True)
        events = _loop_slices(loop, index, scenario, count, metadata)
    metadata.setdefault("coverage_reason", (
        "Available scheduled phases in a bounded local window" if metadata["phase_slices"]
        else "No usable periodic phase starts; native durations have no placement"
    ))
    from .presentation import pipeline_notice
    metadata['pipeline_notice'] = pipeline_notice(payload, has_placement=bool(metadata['phase_slices']))
    if any(e.get('pid') == 2 for e in events):
        events.extend([
            {'ph': 'M', 'pid': 2, 'tid': 0, 'name': 'process_name',
             'args': {'name': 'Auxiliary information / dependency endpoints and control nodes (no additional work)'}},
            {'ph': 'M', 'pid': 2, 'tid': 0, 'name': 'process_sort_index', 'args': {'sort_index': 100}},
        ])
    events.extend([
        {'ph': 'M', 'pid': 1, 'tid': 1, 'name': 'process_sort_index', 'args': {'sort_index': 0}},
        {"ph": "M", "pid": 1, "tid": 1, "name": "process_name", "args": {"name": f"TileSight model / {scenario} / {metadata['coverage']}"}},
        {"ph": "M", "pid": 1, "tid": 1, "name": "thread_name", "args": {"name": "Model scope and evidence"}},
        {"ph": "i", "s": "t", "pid": 1, "tid": 1, "ts": 0, "cat": "model.report",
         "name": f"{_SCOPE} / {metadata.get('search_status', 'unknown')}", "args": metadata},
    ])
    if metadata['pipeline_notice']['status'] != 'available':
        events.extend([
            {'ph': 'M', 'pid': 1, 'tid': 0, 'name': 'thread_name',
             'args': {'name': metadata['pipeline_notice']['title']}},
            {'ph': 'i', 's': 't', 'pid': 1, 'tid': 0, 'ts': 0, 'cat': 'report.pipeline_status',
             'name': metadata['pipeline_notice']['title'],
             'args': {**metadata['pipeline_notice'], 'display_anchor_only': True, 'not_execution_timestamp': True}},
        ])
    from .analysis import build_analysis, STATUS
    analysis = build_analysis(payload, thresholds=thresholds, scenario=scenario)
    metadata["analysis"] = analysis
    metadata["report_context"] = payload.get("report_context", {"mode": "model"})
    if payload.get("analysis_path") is not None:
        metadata["analysis_path"] = payload["analysis_path"]
    if metadata["report_context"].get("joint_latency_available") is False:
        events.append({"ph": "i", "s": "t", "pid": 1, "tid": 1, "ts": 0,
                       "cat": "report.joint_status", "name": "Joint result unavailable: showing the model-only baseline",
                       "args": {**metadata["report_context"], "display_anchor_only": True,
                                "not_execution_timestamp": True}})
    mode = metadata["report_context"]["mode"]
    facts = payload.get("report_facts", {})
    transfers = facts.get("transfer_modeling")
    if transfers is not None:
        metadata["transfer_modeling"] = transfers
        metadata["assumptions"] = [*metadata["assumptions"], *transfers.get("assumptions", [])]
    transfer_by_op = {s["operation_id"]: s for s in (transfers or {}).get("selections", [])}
    operations = facts.get("operations", [])
    by_phase = {}
    for operation in operations:
        for phase_id in operation.get("phase_ids", []):
            by_phase.setdefault(phase_id, []).append(operation)
    for event in events:
        if event.get("cat") in {"model.phase_completion", "model.resource_service"}:
            args = event["args"]
            pid = args.get("source_phase_id", args.get("phase_id"))
            args["semantic_operations"] = by_phase.get(pid, [])
            if transfers is not None:
                args["transfer_modeling"] = [transfer_by_op[o["id"]] for o in by_phase.get(pid, []) if o["id"] in transfer_by_op]
            args["diagnosis_ids"] = [f["id"] for f in analysis["findings"] if pid in f["phase_ids"]]
            args["report_mode"] = mode
    tid = max((e.get("tid", 0) for e in events), default=1) + 1
    for finding in analysis["findings"]:
        # Separate records also avoid overlapping markers within one category.
        events.append({"ph": "M", "pid": 1, "tid": tid, "name": "thread_name",
                       "args": {"name": f'{mode} / Diagnostics / {finding["title"]} / {STATUS[finding["status"]]} / {finding["id"]} (not execution events)'}})
        events.append({"ph": "i", "s": "t", "pid": 1, "tid": tid, "ts": 0,
                       "cat": "report.diagnosis", "name": STATUS[finding["status"]] + " / " + finding["title"],
                       "args": {**finding, "display_anchor_only": True, "not_execution_timestamp": True}})
        tid += 1
    # Finite-only results expose costs without inventing their starts.
    phase_records = {}
    for phase in native.get('phase_timings', []):
        phase_records.setdefault(phase['source_phase_id'], []).append(phase)
    cost_tid = tid + 1
    events.append({'ph': 'M', 'pid': 1, 'tid': cost_tid, 'name': 'thread_name',
                   'args': {'name': f'{mode} / Phase cost table (not execution events)'}})
    for pid, records in sorted(phase_records.items()):
        events.append({'ph': 'i', 's': 't', 'pid': 1, 'tid': cost_tid, 'ts': 0,
            'cat': 'report.phase_cost', 'name': pid,
            'args': {'source_phase_id': pid, 'reported_occurrences': len(records),
                     'latency_min_s': min(p['latency_s'] for p in records),
                     'latency_max_s': max(p['latency_s'] for p in records),
                     'timings': records, 'semantic_operations': by_phase.get(pid, []),
                     **({'transfer_modeling': [transfer_by_op[o['id']] for o in by_phase.get(pid, []) if o['id'] in transfer_by_op]} if transfers is not None else {}),
                     'display_anchor_only': True, 'not_execution_timestamp': True,
                     'scope': 'reported instances, not whole-grid counts or measured Phase durations'}})
    for event in events:
        if event.get('name') == 'process_name' and event.get('pid') == 1:
            event['args']['name'] = f'TileSight {mode} prediction / {scenario} / {metadata["coverage"]}'
    order = {"M": 0, "i": 1, "X": 2, "s": 3, "f": 4}
    events.sort(key=lambda e: (e.get("ts", -1), order[e["ph"]], e["tid"], e.get("id", 0)))
    return {"traceEvents": events, "displayTimeUnit": "ns", "tilesight": metadata}


def render_report_perfetto(
    payload: dict[str, Any], path: str | Path, *, loop_id: str | None = None,
    scenario: str = "best", iterations: int = 4, overwrite: bool = False,
    schedule_id: str | None = None,
    thresholds: dict | None = None,
) -> Path:
    """Write Chrome Trace JSON for opening in https://ui.perfetto.dev."""
    trace = build_perfetto_trace(payload, loop_id=loop_id, scenario=scenario, iterations=iterations, schedule_id=schedule_id, thresholds=thresholds)
    destination = Path(path).expanduser().resolve()
    with _exclusive_target_lock(destination, boundary="report.perfetto"):
        if destination.is_dir() or (destination.exists() and not overwrite):
            raise ReportRenderError(f"Perfetto target already exists: {destination}", boundary="report.perfetto")
        try:
            atomic_write_json(destination, trace)
        except OSError as error:
            raise ReportRenderError(str(error), boundary="report.perfetto") from error
    return destination
