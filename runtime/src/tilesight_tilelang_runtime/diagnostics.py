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
        check("pipeline", "high_" + key, [key], metric(observation, key), "utilization_pct", ">=", f"{label} utilization is high, suggesting resource pressure; this neither proves a bottleneck nor locates measured phases.")
    for key, label in (("stall_barrier_pct", "barrier waits"), ("stall_long_scoreboard_pct", "long-scoreboard waits")):
        check("pipeline", "high_" + key, [key], metric(observation, key), "stall_pct", ">=", f"{label} account for a large fraction; inspect source dependencies. Aggregate stalls are not phase durations.")
    for direction in ("read", "write"):
        sector_key, request_key = f"global_{direction}_sectors", f"global_{direction}_requests"
        sectors, requests = metric(observation, sector_key), metric(observation, request_key)
        check("traffic", "sectors_per_request_" + direction, [sector_key, request_key], sectors / requests if sectors is not None and requests else None,
              "sectors_per_request", ">", "High sectors per request may reflect scattered or wide-vector accesses. Without instruction-width normalization, this does not prove uncoalesced access.", scope="kernel_launch/l1tex/lsu/global/" + direction)
        key = "local_" + direction + "_sectors"
        check("traffic", "local_present_" + direction, [key], metric(observation, key), None, ">", "Local-memory traffic was observed and may include spills. The current model cannot attribute it; it is not assigned to phases or added to joint costs.", observed=True)
        key = "bank_conflicts_" + direction
        check("traffic", "bank_conflict_present_" + direction, [key], metric(observation, key), None, ">", "Shared-memory bank-conflict counts were observed; these counts do not determine additional phase duration.", observed=True)
    for group in (joint or {}).get("joint", {}).get("memory_cost", {}).get("observed_demand_evidence", []):
        if group.get("status") != "applied":
            continue
        baseline = _baseline_group_bytes(joint, group)
        observed = group["observation"]["bytes"]
        check("traffic", "baseline_flow_" + group["owner"], [], observed / baseline if baseline else None, "traffic_ratio", ">",
              "Observed traffic exceeds the model-only estimate for the same access set; this is a numerical difference with no proven cause.", scope=group["scope"], observed=True,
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
                  "A low hit rate on a matching basis suggests limited cache reuse. Streaming access may be appropriate; a low hit rate alone does not prove a problem." if not invalid else "Hit counts exceed total counts; this group cannot provide a valid hit rate or feedback.",
                  scope=scope, invalid=invalid)
    keys = ["sm_active_cycles_min", "sm_active_cycles_max", "sm_active_cycles_avg"]
    lo, hi, avg = (metric(observation, k) for k in keys)
    invalid = all(v is not None for v in (lo, hi, avg)) and not lo <= avg <= hi
    check("imbalance", "sm_cycle_spread", keys, (hi - lo) / avg if all(v is not None for v in (lo, hi, avg)) and avg > 0 else None,
          "sm_cycle_spread", ">=", "A large spread in SM active cycles suggests load differences or tail effects; it does not identify individual CTAs.", invalid=invalid)
    keys = ["theoretical_occupancy_pct", "achieved_occupancy_pct"]
    theoretical, achieved = (metric(observation, k) for k in keys)
    check("imbalance", "occupancy_gap", keys, theoretical - achieved if theoretical is not None and achieved is not None else None,
          "occupancy_gap_pct_points", ">=", "Average active-warp occupancy is below theoretical occupancy, suggesting scheduling or tail losses. Average occupancy is not theoretical CTA capacity.")
    titles = {"pipeline": "Tile pipeline bottlenecks", "traffic": "Memory transfers and access efficiency", "cache": "Cache utilization", "overlap": "Limited compute–I/O overlap", "imbalance": "Load imbalance", "model_bias": "Prediction differences"}
    questions = []
    for key, rules in checks.items():
        triggered = [r for r in rules if r["status"] in {"diagnostic_hint", "observed_difference", "invalid_evidence"}]
        evaluated = any(r["value"] is not None for r in rules)
        status = "invalid_evidence" if any(r["status"] == "invalid_evidence" for r in triggered) else "observed_difference" if any(r["status"] == "observed_difference" for r in triggered) else "diagnostic_hint" if triggered else "not_triggered" if evaluated else "insufficient_evidence"
        text = "; ".join(dict.fromkeys(r["interpretation"] for r in triggered)) if triggered else "Checked values did not trigger screening thresholds; this does not rule out performance issues." if evaluated else "There is insufficient numerical evidence on a matching basis to draw a conclusion."
        if key == "overlap":
            text = "Kernel-level aggregate counters contain no phase start or end times; actual overlap and problematic phases cannot be determined."
        if key == "model_bias":
            status, text = "not_compared", "No model with matching source and timing scope is available for comparison; missing evidence does not imply accuracy."
        questions.append({"id": key, "question": titles[key], "status": status, "scope": "kernel_launch; rule scopes listed separately",
            "metric_keys": sorted({k for r in rules for k in r["metric_keys"] if metric(observation, k) is not None}),
            "missing_metric_keys": sorted({k for r in rules for k in r["missing_metric_keys"]}), "interpretation": text, "rules": rules})
    return questions, rates, config
