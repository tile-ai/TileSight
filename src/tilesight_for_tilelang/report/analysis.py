"""Data-only report facts and screening policies. Never prices or schedules work."""
from __future__ import annotations

import math
from collections import defaultdict

VERSION = "source-report-diagnosis/v1"
DEFAULTS = {"resource_pressure": .9, "low_cache_hit_rate": .2,
            "low_overlap_fraction": .1, "low_grid_fill": .9,
            "transaction_amplification": .1, "deviation_fraction": .1,
            "cta_imbalance_fraction": .1}
KINDS = {"pipeline_bottleneck": "流水约束", "transfer_anomaly": "跨层搬运",
         "cache_utilization": "缓存利用", "compute_io_overlap": "计算与访存重叠",
         "load_imbalance": "网格与负载", "model_deviation": "模型与实测差异"}
STATUS = {"detected": "规则触发", "not_detected": "已检查，未触发",
          "insufficient_evidence": "缺少所需信息", "not_applicable": "不适用",
          "information": "分析结果"}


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
                "周期内资源服务需求接近排程周期。" if ratio >= limits["resource_pressure"] else "资源需求未达到筛查阈值；不能据此断言无依赖瓶颈。",
                {"combined_ii_s": ii, "logical_ii_s": s["logical_ii_s"], "resource_service_s": dict(demand),
                 "largest_resources": resources, "service_to_ii_ratio": ratio, "threshold": limits["resource_pressure"],
                 "official_bounds_s": s["bounds"], "search_complete": s["search_complete"],
                 "interpretation": "local periodic resource pressure, not measured utilization or proof of global critical path"},
                scope=s["id"], source=s["source"], phase_ids=[p for r in resources for p in owners[r]])
        if s['bounds']:
            maximum = max(s['bounds'].values())
            names = sorted(k for k, v in s['bounds'].items() if math.isclose(v, maximum, rel_tol=1e-9))
            add('pipeline_bottleneck', 'official_periodic_bounds', 'information',
                '展示 TileSight 返回的资源、依赖和容量下界；最大下界未必等于最终 II。',
                {'bounds_s': s['bounds'], 'largest_bounds': names, 'ii_s': ii,
                 'bound_to_ii_ratio': maximum / ii}, scope=s['id'], source=s['source'] + '.lower_bounds_s')
        compute, memory = _union(windows["compute"]), _union(windows["memory"])
        if absent_start:
            add("compute_io_overlap", "period_service_overlap", "insufficient_evidence", "缺少部分资源服务起点。",
                scope=s["id"], source=s["source"], missing=["phase_start"])
        elif compute and memory:
            overlap = sum(max(0., min(b, d) - max(a, c)) for a, b in compute for c, d in memory)
            denominator = min(sum(b-a for a,b in compute), sum(b-a for a,b in memory))
            ratio = overlap / denominator
            add("compute_io_overlap", "period_service_overlap", "detected" if ratio < limits["low_overlap_fraction"] else "not_detected",
                "已检查模型周期内计算与访存资源窗口的交叠；不是 NCU 实测重叠。",
                {"overlap_s": overlap, "shorter_union_s": denominator, "overlap_fraction": ratio,
                 "threshold": limits["low_overlap_fraction"], "combined_ii_s": ii,
                 "scope_note": "periodic modulo windows; not startup, drain or grid"},
                scope=s["id"], source=s["source"], phase_ids=[p["phase_id"] for p in s["phases"]])
        else:
            add("compute_io_overlap", "period_service_overlap", "not_applicable", "此周期没有同时存在的计算和访存服务窗口。",
                scope=s["id"], source=s["source"])

    mem = memory_evidence(payload)
    aggregate = mem.get("cache_aggregate", {})
    for name in ("l1_5_hit_rate", "l2_hit_rate_of_l1_5_misses"):
        rate = aggregate.get(name)
        if rate is not None:
            valid = type(rate) in (int, float) and math.isfinite(rate) and 0 <= rate <= 1
            add("cache_utilization", name, ("detected" if rate < limits["low_cache_hit_rate"] else "not_detected") if valid else "insufficient_evidence",
                "缓存模型命中率筛查；L2 分母为 L1.5 miss，不是 NCU 的全部 L2 请求。" if valid else "缓存命中率超出有效范围，不能判断。",
                {"rate": rate, "threshold": limits["low_cache_hit_rate"], "cache_status": mem.get("cache_status"),
                 "estimate_scope": mem.get("cache_estimate_scope", "source cache prediction")},
                scope="cache_problem", source="memory_cost.cache_aggregate." + name)
    traffic = mem.get("cache_traffic", {})
    base = traffic.get("payload_read_bytes", 0) + traffic.get("payload_write_bytes", 0)
    extra = traffic.get("transaction_amplification_bytes")
    if extra is not None and base > 0:
        ratio = extra / base
        add("transfer_anomaly", "transaction_amplification", "detected" if ratio > limits["transaction_amplification"] else "not_detected",
            "检查缓存模型报告的事务放大，不涵盖 spill、bank conflict 或未建模的实际搬运。",
            {"extra_bytes": extra, "payload_bytes": base, "ratio": ratio, "threshold": limits["transaction_amplification"]},
            scope="cache_problem", source="memory_cost.cache_traffic")
    elif mem and base == 0 and extra == 0:
        add("transfer_anomaly", "transaction_amplification", "not_applicable", "当前缓存访问范围没有搬运量。", source="memory_cost.cache_traffic")

    execution = execution_evidence(payload)
    grid = execution["grid"]
    work, active, waves = grid.get("work_units"), grid.get("active_work_units"), grid.get("waves")
    if work is not None and active and waves:
        fill = work / (active * waves)
        add("load_imbalance", "grid_slot_fill", "detected" if fill < limits["low_grid_fill"] else "not_detected",
            "按工作单元数量检查波次空槽；不是实测 SM 利用率，也不证明 CTA 内无数据相关分歧。",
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
                "按 CTA 计算工作量比较最大值与平均值；假设流水结构相同，仅为最大计算量 CTA 建图。这里不是逐 CTA 耗时或实测负载。",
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
                "按完整 CTA 预测时间比较最大值与平均值；差异仅用于报告，不阻止分析。单波独立 CTA 的整体时间取最大值。",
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
            '本次为有限执行结构，没有周期 II。列出所报告阶段实例的资源服务需求，不将其相加当作 kernel 延迟。',
            {'reported_occurrences': len(phases), 'resource_service_s': dict(services),
             'scope_note': 'reported occurrence set only; no critical-path attribution'},
            scope='finite_occurrences', source='tilesight_native_latency.phase_timings')
    joint_mode = payload.get('report_context', {}).get('mode') == 'joint'
    comparison = payload.get('report_context', {}).get('comparison')
    difference = (comparison or {}).get('joint_relative_difference')
    if joint_mode and difference is not None:
        add('model_deviation', 'measurement_comparison',
            'detected' if abs(difference) > limits['deviation_fraction'] else 'not_detected',
            '联合预测与同源 NCU kernel 主体时间的数值比较；环境匹配情况单独保留，不以差异倒推阶段成本。',
            {'joint_relative_difference': difference, 'threshold': limits['deviation_fraction'], 'comparison': comparison},
            source='report_context.comparison')
    else:
        add("model_deviation", "measurement_comparison", "insufficient_evidence" if joint_mode else "not_applicable",
            "当前联合数据没有合格的实测数值比较记录；不以实测总时间缩放阶段。" if joint_mode else
            "纯模型结果不包含同测例实测；差异由联合报告的比较记录提供。")
    missing_by_kind = {"pipeline_bottleneck": "periodic phase service / II", "compute_io_overlap": "periodic scheduled resource windows",
                       "cache_utilization": "cache hit-rate evidence", "transfer_anomaly": "comparable transaction/payload bytes",
                       "load_imbalance": "grid work units / wave capacity"}
    for kind, missing in missing_by_kind.items():
        if not any(f["kind"] == kind for f in findings):
            add(kind, "coverage", "insufficient_evidence", "当前结果未提供此项规则所需信息。", missing=[missing])
    return {"schema_version": VERSION, "policy": config, "scenario": scenario,
            "mode": payload.get("report_context", {}).get("mode", "model"),
            "findings": findings, "execution": execution, "memory": mem,
            "coverage_note": "Each conclusion is restricted to its stated rule and scope; untested effects are not cleared."}
