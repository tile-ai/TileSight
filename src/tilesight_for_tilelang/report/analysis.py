"""Data-only report facts and screening policies. Never prices or schedules work."""
from __future__ import annotations

import math
from collections import defaultdict

VERSION = "source-report-diagnosis/v1"
DEFAULTS = {"resource_pressure": .9, "low_cache_hit_rate": .2,
            "low_overlap_fraction": .1, "low_grid_fill": .9,
            "transaction_amplification": .1, "deviation_fraction": .1,
            "cta_imbalance_fraction": .1}
KINDS = {"pipeline_bottleneck": "Pipeline constraints", "transfer_anomaly": "Memory transfers",
         "cache_utilization": "Cache utilization", "compute_io_overlap": "Compute–memory overlap",
         "load_imbalance": "Grid and load balance", "model_deviation": "Model–measurement difference"}
STATUS = {"detected": "Rule triggered", "not_detected": "Checked, not triggered",
          "insufficient_evidence": "Insufficient evidence", "not_applicable": "Not applicable",
          "information": "Analysis result"}


def policy(overrides=None):
    values = dict(DEFAULTS)
    if overrides is not None:
        if not isinstance(overrides, dict) or set(overrides) - set(values):
            raise ValueError("unknown report diagnostic threshold")
        for key, val in overrides.items():
            if type(val) not in (int, float) or not math.isfinite(val) or not 0 <= val <= 1:
                raise ValueError("report threshold must be finite and in [0, 1]: " + key)
        values.update(overrides)
    return {"version": VERSION, "thresholds": values,
            "basis": "configurable screening heuristics, not hardware limits or accuracy acceptance criteria"}


def selected_native(payload):
    key = payload.get("results", {}).get("kernel_body_latency", {}).get("selected_order", "periodic_best_order")
    return (payload.get("tilesight_native_latency", {}).get(key) or {})


def memory_evidence(payload):
    direct = payload.get("report_facts", {}).get("memory_cost")
    if direct is not None:
        return direct
    return ((payload.get("tilesight_periodic", {}).get("source_pipeline") or {})
            .get("costs", {}).get("memory_cost") or {})


def execution_evidence(payload):
    native = payload.get("tilesight_native_latency", {})
    pipeline = native.get("source_pipeline") or {}
    residency = pipeline.get("source_residency") or payload.get("report_facts", {}).get("execution", {})
    key = payload.get("results", {}).get("kernel_body_latency", {}).get("selected_order", "periodic_best_order")
    candidate = key.removesuffix("_order")
    summaries = pipeline.get("grid_summaries", [])
    selected_result = selected_native(payload)
    candidates = [candidate, selected_result.get('ii_mode'), selected_result.get('boundary_policy')]
    selected = next((r for c in candidates for r in summaries if c and r.get("candidate") == c), None)
    # Never select a different candidate just because it is first.
    grid = (selected or {}).get("grid", {})
    provenance = dict((selected or {}).get("provenance", []))
    sm_count = (provenance.get("primary_wave_context") or {}).get("physical_sm_count")
    return {"residency": residency, "grid": grid, "sm_count": sm_count, "selected": selected_native(payload)}


def schedules(payload, scenario="best"):
    """One record per independent periodic scope, not an invented global DAG."""
    periodic = payload.get("tilesight_periodic", {})
    for loop in periodic.get("loops", []):
        yield {"id": loop["annotation_id"], "region_id": loop["resolved_region_id"],
               "ii_s": loop.get(f"{scenario}_ii_s"), "worst_ii_s": loop.get("worst_ii_s"),
               "logical_ii_s": loop.get(f"{scenario}_ii_s"), "width": 1,
               "phases": loop.get("phases", []), "starts": dict(loop.get(f"{scenario}_phase_starts_s", [])),
               "search_complete": loop.get("search_complete"),
               "bounds": dict(loop.get("lower_bounds_s", [])),
               "source": "tilesight_periodic.loops/" + loop["annotation_id"]}
    pipeline = periodic.get("source_pipeline") or {}
    if pipeline:
        record = pipeline.get("report_schedule") or {}
        witness = pipeline.get(f"{scenario}_periodic_witness") or {}
        yield {"id": record.get("schedule_id", "source_pipeline"), "region_id": "source_pipeline",
               "ii_s": pipeline.get(f"{scenario}_combined_ii_s"), "worst_ii_s": pipeline.get("worst_combined_ii_s"),
               "logical_ii_s": pipeline.get(f"{scenario}_logical_ii_s"),
               "width": pipeline.get("logical_iterations_per_period"),
               "phases": [dict(n, phase_id=n.get("source_phase_id"), schedule_node_id=n["node_id"])
                          for n in record.get("nodes", []) if n.get("workload_owner")],
               "starts": witness.get("phase_starts", {}), "search_complete": pipeline.get("search_complete"),
               "bounds": {}, "source": "tilesight_periodic.source_pipeline"}


def _union(intervals):
    out = []
    for start, end in sorted(intervals):
        if end <= start:
            continue
        if out and start <= out[-1][1]:
            out[-1] = (out[-1][0], max(end, out[-1][1]))
        else:
            out.append((start, end))
    return out


def _period_windows(start, duration, ii):
    if duration >= ii:
        return [(0., ii)]
    start %= ii
    end = start + duration
    return [(start, min(end, ii))] + ([(0., end - ii)] if end > ii else [])


def _resource_class(name):
    if name in {"tensor", "cuda", "sfu"}:
        return "compute"
    if name in {"ddr", "l2", "l1_5", "smem", "tma", "memory_copy"} or name.startswith("memory."):
        return "memory"
    return None


def build_analysis(payload, *, thresholds=None, scenario=None):
    """Central diagnostic records consumed unchanged by CSV, HTML and Perfetto."""
    config = policy(thresholds)
    limits = config["thresholds"]
    findings = []

    def add(kind, rule, status, summary, metrics=None, *, scope="kernel", source=None,
            phase_ids=(), missing=()):
        findings.append({"id": f"{kind}/{scope}/{rule}", "kind": kind, "title": KINDS[kind],
                         "rule_id": rule, "status": status, "summary": summary, "scope": scope,
                         "metrics": metrics or {}, "source": source, "phase_ids": sorted(set(phase_ids)),
                         "missing": list(missing), "rule_version": VERSION})

    if scenario is None:
        scenario = "worst" if payload.get("results", {}).get("kernel_body_latency", {}).get("selected_order") == "periodic_worst_order" else "best"
    if scenario not in ("best", "worst"):
        raise ValueError("unknown diagnostic schedule scenario")
    scopes = list(schedules(payload, scenario))
    for s in scopes:
        ii = s["ii_s"]
        if not ii or not s["phases"]:
            continue
        demand = defaultdict(float)
        owners = defaultdict(list)
        windows = {"compute": [], "memory": []}
        absent_start = False
        for phase in s["phases"]:
            pid = phase["phase_id"]
            start = s["starts"].get(phase.get("schedule_node_id", pid))
            for resource in phase.get("resources", []):
                name, service = resource["resource"], resource["service_time_s"]
                demand[name] += service
                owners[name].append(pid)
                category = _resource_class(name)
                if category and service > 0:
                    if start is None:
                        absent_start = True
                    else:
                        windows[category].extend(_period_windows(start + resource.get("offset_s", 0), service, ii))
        if demand:
            largest = max(demand.values())
            resources = sorted(k for k, v in demand.items() if math.isclose(v, largest, rel_tol=1e-9))
            ratio = largest / ii
            add("pipeline_bottleneck", "period_resource_pressure", "detected" if ratio >= limits["resource_pressure"] else "information",
                "Resource service demand approaches the scheduled initiation interval." if ratio >= limits["resource_pressure"] else "Resource demand is below the screening threshold; this does not rule out a dependency bottleneck.",
                {"combined_ii_s": ii, "logical_ii_s": s["logical_ii_s"], "resource_service_s": dict(demand),
                 "largest_resources": resources, "service_to_ii_ratio": ratio, "threshold": limits["resource_pressure"],
                 "official_bounds_s": s["bounds"], "search_complete": s["search_complete"],
                 "interpretation": "local periodic resource pressure, not measured utilization or proof of global critical path"},
                scope=s["id"], source=s["source"], phase_ids=[p for r in resources for p in owners[r]])
        if s['bounds']:
            maximum = max(s['bounds'].values())
            names = sorted(k for k, v in s['bounds'].items() if math.isclose(v, maximum, rel_tol=1e-9))
            add('pipeline_bottleneck', 'official_periodic_bounds', 'information',
                'Resource, dependency and capacity lower bounds returned by TileSight; the largest lower bound need not equal the final II.',
                {'bounds_s': s['bounds'], 'largest_bounds': names, 'ii_s': ii,
                 'bound_to_ii_ratio': maximum / ii}, scope=s['id'], source=s['source'] + '.lower_bounds_s')
        compute, memory = _union(windows["compute"]), _union(windows["memory"])
        if absent_start:
            add("compute_io_overlap", "period_service_overlap", "insufficient_evidence", "Some resource service start times are unavailable.",
                scope=s["id"], source=s["source"], missing=["phase_start"])
        elif compute and memory:
            overlap = sum(max(0., min(b, d) - max(a, c)) for a, b in compute for c, d in memory)
            denominator = min(sum(b-a for a,b in compute), sum(b-a for a,b in memory))
            ratio = overlap / denominator
            add("compute_io_overlap", "period_service_overlap", "detected" if ratio < limits["low_overlap_fraction"] else "not_detected",
                "Overlap was checked between compute and memory service windows in the modeled period; this is not NCU-measured overlap.",
                {"overlap_s": overlap, "shorter_union_s": denominator, "overlap_fraction": ratio,
                 "threshold": limits["low_overlap_fraction"], "combined_ii_s": ii,
                 "scope_note": "periodic modulo windows; not startup, drain or grid"},
                scope=s["id"], source=s["source"], phase_ids=[p["phase_id"] for p in s["phases"]])
        else:
            add("compute_io_overlap", "period_service_overlap", "not_applicable", "This period does not contain both compute and memory service windows.",
                scope=s["id"], source=s["source"])

    mem = memory_evidence(payload)
    aggregate = mem.get("cache_aggregate", {})
    for name in ("l1_5_hit_rate", "l2_hit_rate_of_l1_5_misses"):
        rate = aggregate.get(name)
        if rate is not None:
            valid = type(rate) in (int, float) and math.isfinite(rate) and 0 <= rate <= 1
            add("cache_utilization", name, ("detected" if rate < limits["low_cache_hit_rate"] else "not_detected") if valid else "insufficient_evidence",
                "Cache-model hit-rate screening: the L2 denominator is L1.5 misses, not all NCU L2 requests." if valid else "The cache hit rate is outside the valid range; no conclusion is available.",
                {"rate": rate, "threshold": limits["low_cache_hit_rate"], "cache_status": mem.get("cache_status"),
                 "estimate_scope": mem.get("cache_estimate_scope", "source cache prediction")},
                scope="cache_problem", source="memory_cost.cache_aggregate." + name)
    traffic = mem.get("cache_traffic", {})
    base = traffic.get("payload_read_bytes", 0) + traffic.get("payload_write_bytes", 0)
    extra = traffic.get("transaction_amplification_bytes")
    if extra is not None and base > 0:
        ratio = extra / base
        add("transfer_anomaly", "transaction_amplification", "detected" if ratio > limits["transaction_amplification"] else "not_detected",
            "Checks transaction amplification reported by the cache model; excludes spills, bank conflicts and unmodeled transfers.",
            {"extra_bytes": extra, "payload_bytes": base, "ratio": ratio, "threshold": limits["transaction_amplification"]},
            scope="cache_problem", source="memory_cost.cache_traffic")
    elif mem and base == 0 and extra == 0:
        add("transfer_anomaly", "transaction_amplification", "not_applicable", "There is no transfer volume in the current cache-access scope.", source="memory_cost.cache_traffic")

    execution = execution_evidence(payload)
    grid = execution["grid"]
    work, active, waves = grid.get("work_units"), grid.get("active_work_units"), grid.get("waves")
    if work is not None and active and waves:
        fill = work / (active * waves)
        add("load_imbalance", "grid_slot_fill", "detected" if fill < limits["low_grid_fill"] else "not_detected",
            "Checks vacant wave slots using work-unit counts; this is not measured SM utilization and does not rule out data-dependent divergence within a CTA.",
            {"work_units": work, "wave_capacity": active, "waves": waves, "slot_fill": fill,
             "tail_work_units": grid.get("tail_work_units"), "threshold": limits["low_grid_fill"]},
            source="tilesight_native_latency.source_pipeline.grid_summaries", scope="grid")

    pipeline_evidence = payload.get("tilesight_native_latency", {}).get("source_pipeline") or {}
    workload = pipeline_evidence.get("cta_workload_summary")
    if workload:
        values = [workload.get(k) for k in ("minimum_flops", "mean_flops", "maximum_flops")]
        count = workload.get("cta_count")
        if (type(count) is int and count > 0
                and all(type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in values)
                and values[0] <= values[1] <= values[2]
                and (values[1] > 0 or values[2] == 0)):
            ratio = values[2] / values[1] - 1 if values[1] else 0.
            add("load_imbalance", "cta_compute_work_spread",
                "detected" if ratio > limits["cta_imbalance_fraction"] else "not_detected",
                "Compares maximum and mean compute work per CTA. Assumes the same pipeline structure and builds a graph only for the CTA with the most compute work. These are not per-CTA durations or measured loads.",
                {**workload, "max_over_mean_minus_one": ratio,
                 "threshold": limits["cta_imbalance_fraction"]}, scope="cta",
                source="tilesight_native_latency.source_pipeline.cta_workload_summary")

    completion = pipeline_evidence.get("cta_completion_summary")
    if completion:
        values = [completion.get(k) for k in ("minimum_s", "mean_s", "maximum_s")]
        count = completion.get("cta_count")
        if (type(count) is int and count > 0
                and all(type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in values)
                and values[0] <= values[1] <= values[2]
                and (values[1] > 0 or values[2] == 0)):
            ratio = values[2] / values[1] - 1 if values[1] else 0.
            add("load_imbalance", "cta_completion_spread",
                "detected" if ratio > limits["cta_imbalance_fraction"] else "not_detected",
                "Compares maximum and mean predicted full-CTA duration. Differences are reported without blocking analysis. A single wave of independent CTAs uses the maximum duration.",
                {**completion, "max_over_mean_minus_one": ratio,
                 "threshold": limits["cta_imbalance_fraction"]}, scope="cta",
                source="tilesight_native_latency.source_pipeline.cta_completion_summary")

    if not scopes and payload.get('tilesight_native_latency', {}).get('phase_timings'):
        phases = payload['tilesight_native_latency']['phase_timings']
        # This is an occurrence inventory, not a critical path or whole-grid sum.
        services = defaultdict(float)
        for p in phases:
            for resource, service, _ in p['resources']:
                services[resource] += service
        add('pipeline_bottleneck', 'finite_service_inventory', 'information',
            'This finite execution structure has no periodic II. Reported phase instances expose resource service demand; their sum is not the kernel latency.',
            {'reported_occurrences': len(phases), 'resource_service_s': dict(services),
             'scope_note': 'reported occurrence set only; no critical-path attribution'},
            scope='finite_occurrences', source='tilesight_native_latency.phase_timings')
    joint_mode = payload.get('report_context', {}).get('mode') == 'joint'
    comparison = payload.get('report_context', {}).get('comparison')
    difference = (comparison or {}).get('joint_relative_difference')
    if joint_mode and difference is not None:
        add('model_deviation', 'measurement_comparison',
            'detected' if abs(difference) > limits['deviation_fraction'] else 'not_detected',
            'Numerical comparison of the joint prediction and the matching NCU kernel-body duration. Environment matching is recorded separately; differences are not used to fit phase costs.',
            {'joint_relative_difference': difference, 'threshold': limits['deviation_fraction'], 'comparison': comparison},
            source='report_context.comparison')
    else:
        add("model_deviation", "measurement_comparison", "insufficient_evidence" if joint_mode else "not_applicable",
            "No eligible measured comparison is available in the joint data; measured total duration is not used to scale phases." if joint_mode else
            "The model-only result contains no matching measurement; comparisons are provided in the joint report.")
    missing_by_kind = {"pipeline_bottleneck": "periodic phase service / II", "compute_io_overlap": "periodic scheduled resource windows",
                       "cache_utilization": "cache hit-rate evidence", "transfer_anomaly": "comparable transaction/payload bytes",
                       "load_imbalance": "grid work units / wave capacity"}
    for kind, missing in missing_by_kind.items():
        if not any(f["kind"] == kind for f in findings):
            add(kind, "coverage", "insufficient_evidence", "The current result does not provide the evidence required by this rule.", missing=[missing])
    return {"schema_version": VERSION, "policy": config, "scenario": scenario,
            "mode": payload.get("report_context", {}).get("mode", "model"),
            "findings": findings, "execution": execution, "memory": mem,
            "coverage_note": "Each conclusion is restricted to its stated rule and scope; untested effects are not cleared."}
