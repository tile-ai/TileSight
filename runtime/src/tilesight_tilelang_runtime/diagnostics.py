"""Central, explainable screening rules; thresholds are heuristics, not SLAs."""

import math

from .associate import metric

RULE_VERSION = "ncu-diagnostics/v1"
THRESHOLDS = {"utilization_pct": 80, "stall_pct": 20, "sectors_per_request": 16,
              "traffic_ratio": 1.25, "low_cache_hit_pct": 20, "sm_cycle_spread": 0.25,
              "occupancy_gap_pct_points": 15}
THRESHOLD_SOURCE = "TileSight runtime screening defaults v1; tool heuristics, not NVIDIA limits or acceptance criteria"
NVIDIA_GUIDE = "https://docs.nvidia.com/nsight-compute/ProfilingGuide/#memory-tables"


def thresholds(overrides=None):
    result = dict(THRESHOLDS)
    if overrides is not None:
        if not isinstance(overrides, dict) or set(overrides) - set(result):
            raise ValueError("unknown diagnostic threshold configuration")
        for key, value in overrides.items():
            if type(value) not in {int, float} or not math.isfinite(value) or value < 0 or ("pct" in key and value > 100):
                raise ValueError("invalid diagnostic threshold: " + key)
        result.update(overrides)
    return {"version": RULE_VERSION, "values": result, "source": THRESHOLD_SOURCE,
            "overrides": overrides or {}, "override_source": "explicit report configuration" if overrides else None}


def _baseline_group_bytes(joint, group):
    """Compare only the very same access owners and complete occurrence counts."""
    baseline = (joint or {}).get("baseline_memory") or {}
    records = [r for phase in baseline.get("phases", []) for r in phase.get("cache_accesses", [])]
    resource = group.get("owner", "").split("/")[0]
    total = 0.0
    for member in group.get("members", []):
        matches = [r for r in records if set(r["semantic_access_ids"]) == set(member["access_ids"]) and r["phase_id"] == member["phase_id"]]
        if len(matches) != 1 or matches[0]["transport"].startswith("source_no_reuse") or matches[0]["request_count"] != member["occurrences"]:
            return None
        value = matches[0].get(resource + "_bytes_per_phase_occurrence")
        if value is None:
            return None
        total += value * member["occurrences"]
    return total if group.get("members") else None


def diagnose(observation, joint=None, overrides=None):
    config = thresholds(overrides)
    limits = config["values"]
    checks = {k: [] for k in ("pipeline", "traffic", "cache", "overlap", "imbalance", "model_bias")}
    def check(question, rule, keys, value, threshold_key, operator, text, *, scope="kernel_launch", evidence=None, observed=False, invalid=False):
        threshold = limits[threshold_key] if threshold_key else 0
        missing = [k for k in keys if metric(observation, k) is None]
        triggered = value is not None and not invalid and ({">=": value >= threshold, ">": value > threshold, "<": value < threshold}[operator])
        status = "invalid_evidence" if invalid else "insufficient_evidence" if value is None else ("observed_difference" if observed else "diagnostic_hint") if triggered else "not_triggered"
        checks[question].append({"rule_id": rule, "status": status, "scope": scope, "metric_keys": list(keys), "missing_metric_keys": missing,
            "value": value, "operator": operator, "threshold": threshold, "threshold_key": threshold_key,
            "threshold_source": ("explicit report configuration" if threshold_key in config["overrides"] else config["source"]) if threshold_key else "nonzero presence / count consistency",
            "evidence": evidence or {k: metric(observation, k) for k in keys}, "interpretation": text,
            "metric_definitions": NVIDIA_GUIDE})
    for key, label in (("tensor_utilization_pct", "Tensor Core"), ("fma_utilization_pct", "CUDA FMA"), ("sfu_utilization_pct", "SFU"), ("dram_bandwidth_pct", "DRAM")):
        check("pipeline", "high_" + key, [key], metric(observation, key), "utilization_pct", ">=", f"{label}利用较高，是资源压力线索；不能据此确定瓶颈或定位实测Phase。")
    for key, label in (("stall_barrier_pct", "barrier等待"), ("stall_long_scoreboard_pct", "长scoreboard等待")):
        check("pipeline", "high_" + key, [key], metric(observation, key), "stall_pct", ">=", f"{label}占比较高，建议结合源依赖检查；汇总stall不等于Phase耗时。")
    for direction in ("read", "write"):
        sector_key, request_key = f"global_{direction}_sectors", f"global_{direction}_requests"
        sectors, requests = metric(observation, sector_key), metric(observation, request_key)
        check("traffic", "sectors_per_request_" + direction, [sector_key, request_key], sectors / requests if sectors is not None and requests else None,
              "sectors_per_request", ">", "每请求sector较多，可能来自分散访问或宽向量访问；未按指令宽度归一，不能判定不合并。", scope="kernel_launch/l1tex/lsu/global/" + direction)
        key = "local_" + direction + "_sectors"
        check("traffic", "local_present_" + direction, [key], metric(observation, key), None, ">", "观测到local流量；可能含spill，当前模型不解析其归属，未分给Phase或加入联合成本。", observed=True)
        key = "bank_conflicts_" + direction
        check("traffic", "bank_conflict_present_" + direction, [key], metric(observation, key), None, ">", "观测到shared bank conflict计数；不能由计数推导额外Phase时间。", observed=True)
    for group in (joint or {}).get("joint", {}).get("memory_cost", {}).get("observed_demand_evidence", []):
        if group.get("status") != "applied":
            continue
        baseline = _baseline_group_bytes(joint, group)
        observed = group["observation"]["bytes"]
        check("traffic", "baseline_flow_" + group["owner"], [], observed / baseline if baseline else None, "traffic_ratio", ">",
              "同访问集合的观测流量高于纯模型原估计；这是数值差异，尚未证明具体原因。", scope=group["scope"], observed=True,
              evidence={"baseline_bytes": baseline, "observed_bytes": observed, "owner": group["owner"], "members": group["members"], "source": "joint.baseline_memory; exact access IDs and occurrence counts"})
    rates = []
    for layer, prefix, denominator_prefix, path in (("l1tex", "l1tex", "global", "lsu"), ("l2", "l2", "l2", "all")):
        for direction in ("read", "write"):
            hit_key, total_key = f"{prefix}_{direction}_hit_sectors", f"{denominator_prefix}_{direction}_sectors"
            hit, total = metric(observation, hit_key), metric(observation, total_key)
            invalid = hit is not None and total is not None and hit > total
            rate = hit / total if hit is not None and total is not None and total > 0 and not invalid else None
            scope = f"kernel_launch/{layer}/{path}/{direction}"
            rates.append({"scope": scope, "numerator_metric": hit_key, "denominator_metric": total_key, "numerator": hit, "denominator": total,
                          "rate": rate, "status": "invalid_evidence" if invalid else "derived_from_counts" if rate is not None else "insufficient_evidence"})
            check("cache", "low_hit_" + layer + "_" + direction, [hit_key, total_key], None if rate is None else 100 * rate, "low_cache_hit_pct", "<",
                  "同口径命中率较低，提示低缓存复用；流式访问也可能合理，不能单凭低命中判定异常。" if not invalid else "命中计数超过总计数，不能计算该组命中率或采用反馈。",
                  scope=scope, invalid=invalid)
    keys = ["sm_active_cycles_min", "sm_active_cycles_max", "sm_active_cycles_avg"]
    lo, hi, avg = (metric(observation, k) for k in keys)
    invalid = all(v is not None for v in (lo, hi, avg)) and not lo <= avg <= hi
    check("imbalance", "sm_cycle_spread", keys, (hi - lo) / avg if all(v is not None for v in (lo, hi, avg)) and avg > 0 else None,
          "sm_cycle_spread", ">=", "SM活动周期离散较大，提示负载差异或尾部效应；不能定位具体CTA。", invalid=invalid)
    keys = ["theoretical_occupancy_pct", "achieved_occupancy_pct"]
    theoretical, achieved = (metric(observation, k) for k in keys)
    check("imbalance", "occupancy_gap", keys, theoretical - achieved if theoretical is not None and achieved is not None else None,
          "occupancy_gap_pct_points", ">=", "平均活跃warp占比低于理论占比，提示调度或尾部损失；平均占比不是理论CTA容量。")
    titles = {"pipeline": "Tile pipeline 瓶颈", "traffic": "跨层搬运与访问效率", "cache": "缓存利用", "overlap": "计算与 IO 重叠不足", "imbalance": "负载不均", "model_bias": "模型预测差异"}
    questions = []
    for key, rules in checks.items():
        triggered = [r for r in rules if r["status"] in {"diagnostic_hint", "observed_difference", "invalid_evidence"}]
        evaluated = any(r["value"] is not None for r in rules)
        status = "invalid_evidence" if any(r["status"] == "invalid_evidence" for r in triggered) else "observed_difference" if any(r["status"] == "observed_difference" for r in triggered) else "diagnostic_hint" if triggered else "not_triggered" if evaluated else "insufficient_evidence"
        text = "；".join(dict.fromkeys(r["interpretation"] for r in triggered)) if triggered else "已检查的数值未触发筛查阈值，不代表没有性能问题。" if evaluated else "缺少足够的同口径数值证据，尚不能判断。"
        if key == "overlap":
            text = "单kernel汇总计数没有Phase起止时间，无法判断真实重叠比例或定位失败Phase。"
        if key == "model_bias":
            status, text = "not_compared", "无同源同计时范围模型，尚未比较；缺失不表示预测准确。"
        questions.append({"id": key, "question": titles[key], "status": status, "scope": "kernel_launch; rule scopes listed separately",
            "metric_keys": sorted({k for r in rules for k in r["metric_keys"] if metric(observation, k) is not None}),
            "missing_metric_keys": sorted({k for r in rules for k in r["missing_metric_keys"]}), "interpretation": text, "rules": rules})
    return questions, rates, config
