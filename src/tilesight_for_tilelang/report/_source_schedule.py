"""Read serialized official source-pipeline facts; no model imports or solving."""
from __future__ import annotations

import math

from tilesight_for_tilelang.contracts.codec.json import content_digest


def source_schedule_events(payload, scenario, requested, metadata):
    # Imported at consumption time to share existing timestamp/track rules.
    from .perfetto import _assign_tracks, _time, _unique_pairs

    periodic = payload["tilesight_periodic"]
    pipeline = periodic["source_pipeline"]
    record = pipeline.get("report_schedule")
    metadata.update(schedule_source="tilesight_periodic.source_pipeline",
                    omitted_phases=[], omitted_boundary_flows=0,
                    omitted_before_window_flows=0, omitted_after_window_flows=0,
                    omitted_missing_phase_flows=0, endpoint_markers=0,
                    workload_slices=0, zero_work_markers=0, expanded_nodes=0)
    if record is None:
        metadata["coverage_reason"] = "missing_structured_schedule_export"
        return []
    if not isinstance(record, dict) or record.get("schema_version") != "source-pipeline-report-schedule/v1":
        raise ValueError("unsupported source schedule schema")
    metadata.update(schedule_id=record["schedule_id"], finite_placement=record.get("finite_placement"))
    if record.get("status") == "unavailable":
        metadata["coverage_reason"] = record.get("unavailable_reason", "source_schedule_unavailable")
        return []
    if record.get("status") != "available":
        raise ValueError("invalid source schedule status")
    if record.get("kind") != "periodic_template":
        metadata["coverage_reason"] = "unsupported_source_schedule_kind"
        return []
    provenance = record["provenance"]
    for key in ("upstream_revision", "architecture", "operation_cost_digest", "memory_cost_digest"):
        if provenance[key] != periodic.get(key):
            raise ValueError("source schedule provenance mismatch: " + key)
    if provenance["projection_digest"] != pipeline["costs"]["periodic_projection"]["projection_digest"]:
        raise ValueError("source schedule projection identity mismatch")
    native = payload.get("tilesight_native_latency", {})
    for key in ("operation_cost_digest", "memory_cost_digest"):
        if native.get(key) is not None and native[key] != provenance[key]:
            raise ValueError("native source schedule cost identity mismatch: " + key)
    native_ref = native.get("source_pipeline", {}).get("periodic_schedule_digest")
    if native_ref is not None and native_ref != content_digest(pipeline):
        raise ValueError("native source schedule digest mismatch")
    choice = record["scenarios"].get(scenario)
    if choice is None:
        metadata["coverage_reason"] = "missing_scenario_witness"
        return []
    witness_key = f"{scenario}_periodic_witness"
    if choice["witness_path"] != witness_key:
        raise ValueError("source schedule witness reference mismatch")
    witness = pipeline.get(witness_key)
    if witness is None:
        metadata["coverage_reason"] = "missing_scenario_witness"
        return []
    if choice["witness_digest"] != content_digest(witness):
        raise ValueError("source schedule witness digest mismatch")
    ii = witness.get("ii")
    if ii != choice["combined_ii_s"] or ii != pipeline[f"{scenario}_combined_ii_s"]:
        raise ValueError("source schedule combined II mismatch")
    if ii is not None:
        _time(ii)
    period = record["period"]
    width = period["logical_iterations_per_period"]
    if (period["unit"] != "combined_period" or type(width) is not int or width <= 0
            or width != pipeline["logical_iterations_per_period"]
            or period["finite_time_origin_s"] is not None
            or period["time_scope"] != "local_periodic_steady_state"):
        raise ValueError("invalid source schedule period units or scope")
    windows = period["verified_window_ids"]
    if (not isinstance(windows, list) or any(type(q) is not int for q in windows)
            or windows != sorted(set(windows))):
        raise ValueError("invalid verified source windows")
    if windows != pipeline["costs"]["periodic_projection"]["verified_windows"]:
        raise ValueError("source schedule verified windows mismatch")
    shown = []
    for q in windows[:requested]:
        if shown and q != shown[-1] + 1:
            break
        shown.append(q)
    selected_order = payload.get("results", {}).get("kernel_body_latency", {}).get("selected_order", "periodic_best_order")
    selected_candidate = (native.get(selected_order) or {}).get("ii_mode")
    search_complete = choice["search_complete"]
    if type(search_complete) is not bool:
        raise ValueError("source schedule search_complete must be boolean")
    metadata.update(provenance=provenance, requested_witness_scenario=scenario,
                    witness_path="tilesight_periodic.source_pipeline." + witness_key,
                    witness_digest=choice["witness_digest"], resource_orders=witness.get("resource_orders", {}),
                    native_selected_order=selected_order, native_selected_candidate=selected_candidate,
                    matches_selected_native_candidate=(selected_candidate == "periodic_" + scenario
                        if selected_candidate in ("periodic_best", "periodic_worst", "finite_source_order") else None),
                    ii_s=ii, repetition_unit="combined_period", period=period,
                    expanded_repetitions=len(shown), verified_window_ids=shown,
                    repetition_range=[0, len(shown)], repetition_range_end_exclusive=True,
                    search_status="search_complete" if search_complete else "search_incomplete")
    nodes = _unique_pairs([[n["node_id"], n] for n in record["nodes"]], "schedule node")
    if not isinstance(record["schedule_id"], str) or not record["schedule_id"]:
        raise ValueError("invalid source schedule ID")
    raw_starts = witness.get("phase_starts", {})
    if not isinstance(raw_starts, dict):
        raise ValueError("source schedule starts must be a mapping")
    starts = _unique_pairs(list(raw_starts.items()), "schedule start")
    if starts.keys() - nodes.keys():
        raise ValueError("source schedule starts reference unknown node")
    for start in starts.values():
        _time(start)
    dependencies = record["dependencies"]
    _unique_pairs([[e["edge_id"], e] for e in dependencies], "schedule edge")
    for edge in dependencies:
        if any(edge[key] not in nodes for key in ("source_node_id", "target_node_id")):
            raise ValueError("source schedule dependency references unknown node")
        if (type(edge["iteration_distance"]) is not int
                or edge["source_endpoint"] not in ("start", "done") or edge["target_endpoint"] != "start"):
            raise ValueError("invalid source schedule dependency endpoint or distance")
        delay = _time(edge["min_delay_s"])
        latency = nodes[edge["source_node_id"]].get("latency_s")
        if (edge["source_endpoint"] == "start" and delay != 0
                or edge["source_endpoint"] == "done" and latency is not None and delay != latency):
            raise ValueError("source schedule dependency delay disagrees with endpoint")
    for node in nodes.values():
        if type(node["workload_owner"]) is not bool:
            raise ValueError("source schedule workload_owner must be boolean")
        if node.get("latency_s") is not None:
            _time(node["latency_s"])
        resources = node["resources"]
        _unique_pairs([[r["resource"], r] for r in resources], "schedule resource")
        for resource in resources:
            _time(resource["service_time_s"])
            _time(resource["offset_s"])
        if not node["workload_owner"] and (node.get("latency_s") not in (None, 0) or resources):
            raise ValueError("zero-work schedule node has nonzero Timing")
    counts = record["counts"]
    if (counts["template_nodes"] != len(nodes) or counts["dependencies"] != len(dependencies)
            or counts["workload_nodes"] != sum(n["workload_owner"] for n in nodes.values())):
        raise ValueError("source schedule count mismatch")
    metadata.update(template_nodes=len(nodes), workload_nodes=counts["workload_nodes"],
                    boundary_instances=counts["boundary_instances"], dependencies=dependencies)
    slices, occurrences = [], {}
    for node_id, node in sorted(nodes.items()):
        reason = ("missing_positive_scenario_ii" if ii is None or ii <= 0 else
                  "missing_verified_windows" if not shown else
                  "missing_scenario_start" if node_id not in starts else
                  "missing_phase_latency" if node.get("latency_s") is None else None)
        if reason:
            metadata["omitted_phases"].append({"node_id": node_id, "reason": reason})
            continue
        for repetition, window in enumerate(shown):
            start = _time(starts[node_id] + repetition * ii)
            duration = node["latency_s"]
            _time(start + duration)
            args = {**node, "phase_id": node_id, "repetition": repetition,
                    "verified_window_id": window, "start_s": start, "duration_s": duration,
                    "base_start_s": starts[node_id], "ii_s": ii, "scenario": scenario,
                    "source_field": metadata["witness_path"] + ".phase_starts[" + node_id + "]"}
            event = {"ph": "X", "pid": 1 if node['workload_owner'] else 2, "cat": "model.phase_completion",
                     "name": f"{node_id} [period {repetition}]", "ts": start * 1e6,
                     "dur": duration * 1e6, "args": args}
            slices.append(event)
            occurrences[node_id, repetition] = event
            # Ownership is an explicit fact: a zero-latency workload is still work.
            metadata["workload_slices" if node["workload_owner"] else "zero_work_markers"] += 1
            for resource in node["resources"]:
                resource_start = _time(start + resource["offset_s"])
                service = resource["service_time_s"]
                _time(resource_start + service)
                slices.append({"ph": "X", "pid": 1, "cat": "model.resource_service",
                    "name": event["name"], "ts": resource_start * 1e6, "dur": service * 1e6,
                    "args": {**args, **resource, "start_s": resource_start, "duration_s": service,
                             "source_field": node["timing_source_path"]}})
    anchors, connections = {}, []

    def anchor(node_id, repetition, endpoint):
        key = (node_id, repetition, endpoint)
        if key not in anchors:
            event = occurrences[node_id, repetition]
            seconds = event["args"]["start_s"] + (event["args"]["duration_s"] if endpoint == "done" else 0)
            anchors[key] = {"ph": "X", "pid": 2, "cat": "model.dependency_endpoint",
                "name": f"{event['name']} {endpoint}", "ts": seconds * 1e6, "dur": 0,
                "args": {"phase_id": node_id, "node_id": node_id, "repetition": repetition,
                         "source_phase_id": nodes[node_id]["source_phase_id"],
                         "endpoint": endpoint, "start_s": seconds, "duration_s": 0}}
        return anchors[key]

    for edge in dependencies:
        for repetition in range(len(shown)):
            target_r = repetition + edge["iteration_distance"]
            if not 0 <= target_r < len(shown):
                metadata["omitted_boundary_flows"] += 1
                metadata["omitted_before_window_flows" if target_r < 0 else "omitted_after_window_flows"] += 1
                continue
            if ((edge["source_node_id"], repetition) not in occurrences
                    or (edge["target_node_id"], target_r) not in occurrences):
                metadata["omitted_missing_phase_flows"] += 1
                continue
            source = anchor(edge["source_node_id"], repetition, edge["source_endpoint"])
            target = anchor(edge["target_node_id"], target_r, "start")
            connections.append((edge, repetition, target_r, source, target))
    metadata.update(phase_slices=len(occurrences), expanded_nodes=len(occurrences),
                    resource_slices=len(slices) - len(occurrences), endpoint_markers=len(anchors))
    slices.extend(anchors.values())
    # Perfetto 57.2 misparses some long fractional JSON durations. Quantize
    # display endpoints once to its native ns grid; retain all model seconds.
    # Taking the difference of rounded endpoints also keeps done anchors at
    # exactly the displayed completion boundary, including half-ns ties.
    def display_ns(seconds):
        value = math.floor(seconds * 1e9 + 0.5)
        if not 0 <= value < 2**63:
            raise ValueError("source display timestamp exceeds signed 64-bit nanoseconds")
        return value

    for event in slices:
        args = event["args"]
        start_ns = display_ns(args["start_s"])
        end_ns = display_ns(args["start_s"] + args["duration_s"])
        args.update(display_start_ns=start_ns, display_end_ns=end_ns)
        event.update(ts=start_ns / 1000, dur=(end_ns - start_ns) / 1000)
    metadata["display_quantization"] = "nearest integer nanosecond, half up; duration from quantized endpoints; original model seconds retained"
    tracks = _assign_tracks(slices)
    flows = []
    for flow_id, (edge, repetition, target_r, source, target) in enumerate(connections, 1):
        args = {**edge, "source_repetition": repetition, "target_repetition": target_r,
                "source_endpoint_s": source["args"]["start_s"], "target_start_s": target["args"]["start_s"]}
        for kind, endpoint in (("s", source), ("f", target)):
            flows.append({"ph": kind, "pid": endpoint['pid'], "tid": endpoint["tid"], "ts": endpoint["ts"],
                "cat": "model.dependency", "name": "source dependency", "id": flow_id, "args": args,
                **({"bp": "e"} if kind == "f" else {})})
    metadata["flows"] = len(connections)
    metadata["coverage"] = ("partial_periodic_window" if metadata["omitted_phases"] else "periodic_window") if occurrences else "metadata_only"
    metadata["coverage_reason"] = "official_source_periodic_witness" if occurrences else "no_usable_source_periodic_placement"
    return tracks + slices + flows
