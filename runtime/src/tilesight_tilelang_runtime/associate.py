"""Thin source/observation matching and input selection; no cost calculation."""

from .contracts import digest, validate_observation
from .source_identity import identity_view, verify_receipt


def metric(observation, key):
    record = observation.get("metrics", {}).get(key, {})
    return record.get("value") if record.get("status") == "supported" else None


def select_inputs(observation, manifest, *, model_source_digest, model_context_digest, persistent=False):
    from tilesight_for_tilelang.contracts.model_observation import ObservedCacheCounts, ObservedExecution, ObservedModelInputs, ObservedTraffic
    validate_observation(observation)
    request = observation["request"]
    captured_manifest = request.get("source_manifest", {})
    if manifest.get("schema_version") == "tilesight-runtime-source-manifest/v3":
        if request.get("target", {}).get("symbol") != manifest.get("device_kernel"):
            raise ValueError("runtime target symbol differs from compiled device kernel")
    # The index is a presentation of source facts; source/IR/input identity is
    # checked independently so enriching the index cannot change workload identity.
    if identity_view(captured_manifest) != identity_view(manifest):
        raise ValueError("source manifest mismatch: re-prepare and capture the matching source")
    receipt = observation.get("provenance", {}).get("driver_receipt", {})
    verify_receipt(receipt, captured_manifest)
    if receipt.get("device_uuid") != request["device"]["uuid"]:
        raise ValueError("driver device UUID mismatch")
    if receipt.get("source_identity") != manifest["source_identity"] or receipt.get("warmup") != request["capture"]["warmup"] or receipt.get("target_calls") != 1:
        raise ValueError("driver source or launch protocol differs from request")
    if "driver_runtime" in request:
        from .source_identity import verify_driver_runtime
        verify_driver_runtime(request["driver_runtime"], receipt)
    if manifest.get("schema_version") == "tilesight-runtime-source-manifest/v3":
        from .source_identity import verify_compiled_driver
        verify_compiled_driver(manifest, receipt)
    if observation["status"] == "failed":
        raise ValueError("failed capture cannot supply model inputs")
    decisions = []
    execution = None
    traffic = []
    number = lambda key: metric(observation, key)
    compiled_dynamic = manifest.get("execution_facts", {}).get("dynamic_shared_bytes")
    if compiled_dynamic is not None and number("smem_dynamic") is not None and number("smem_dynamic") != compiled_dynamic:
        raise ValueError("observed dynamic shared launch differs from compiled pool")
    dimensions = {kind: tuple(number(kind + "_" + axis) for axis in "xyz") for kind in ("grid", "block", "cluster")}
    if dimensions["cluster"] == (0, 0, 0) and number("cluster_size") == 0:
        dimensions["cluster"] = (1, 1, 1)
        decisions.append({"category": "A", "status": "normalized", "metric": "cluster", "raw_dimensions": [0, 0, 0], "reason": "NCU zero cluster size denotes an unclustered launch; official adapter uses singleton cluster"})
    required = ["blocks", "registers", "shared_mem", "warps"]
    limits = {name: number("cta_limit_" + name) for name in required}
    if number("cta_limit_barriers"):
        limits["barriers"] = number("cta_limit_barriers")
    problems = []
    if persistent:
        problems.append("persistent specialty path has no validated observed-input consumer")
    if any(x is None or x != int(x) for shape in dimensions.values() for x in shape):
        problems.append("launch dimensions missing or nonintegral")
    elif dimensions["grid"] != tuple(manifest["grid"]) or dimensions["block"] != tuple(manifest["block"]):
        raise ValueError("observed grid/block differs from source workload; re-extract matching kernel configuration")
    if dimensions["cluster"] != (1, 1, 1):
        problems.append("nontrivial or unknown cluster is unsupported")
    if number("sm_count") != manifest["sm_count"]:
        problems.append("GPU SM count mismatch or missing")
    if "H200" not in receipt.get("device_name", ""):
        problems.append("driver did not identify H200")
    if any(v is None or v <= 0 or int(v) != v for v in limits.values()):
        problems.append("incomplete theoretical CTA/SM resource limits")
    if not problems:
        def integer(key):
            value = number(key)
            return int(value) if value is not None and value == int(value) else None
        execution = ObservedExecution(tuple(map(int, dimensions["grid"])), tuple(map(int, dimensions["block"])), (1, 1, 1), int(number("sm_count")),
            tuple((k, int(v)) for k, v in sorted(limits.items())), integer("registers_per_thread_allocated"), integer("smem_static"), integer("smem_dynamic"), integer("smem_allocated"))
        decisions.append({"category": "A", "status": "selected", "reason": "matched launch and theoretical resource capacity"})
    else:
        decisions.append({"category": "A", "status": "not_applied", "reason": "; ".join(problems)})
    # All-path L2/DRAM counters include traffic outside the currently parsed global
    # workload. Require explicit zero evidence for known excluded paths.
    exclusions = [key for key in ("local_read_sectors", "local_write_sectors", "atomic_sectors") if number(key) != 0]
    for key, resource, direction, scale in (("dram_read_bytes", "ddr", "read", 1), ("dram_write_bytes", "ddr", "write", 1),
                                          ("l2_read_sectors", "l2", "read", 32), ("l2_write_sectors", "l2", "write", 32)):
        item = observation["metrics"].get(key, {})
        reason = None
        if persistent or execution is None:
            reason = "execution scope is not validated"
        elif exclusions:
            reason = "local/spill/atomic traffic is nonzero or unavailable: " + ", ".join(exclusions)
        elif item.get("status") != "supported":
            reason = item.get("reason") or "metric unavailable"
        if reason:
            decisions.append({"metric": key, "category": "B", "status": "not_applied", "reason": reason})
        else:
            traffic.append(ObservedTraffic(key, resource, direction, "all", item["value"] * scale, item["name"], item["value"], item["unit"]))
            decisions.append({"metric": key, "category": "B", "status": "selected", "reason": "direct hierarchy traffic; allocation still requires binder scope/weight proof"})
    cache_counts = []
    count_keys = ("l1tex_read_hit_sectors", "global_read_sectors")
    hit, total = (number(k) for k in count_keys)
    count_records = [observation["metrics"].get(k, {}) for k in count_keys]
    count_scope_ok = all(r.get("scope") == "kernel_launch" and r.get("layer") == "l1tex" and r.get("path") == "lsu" and r.get("direction") == "read" and r.get("unit") == "sector" for r in count_records)
    if any(t.resource == "l2" and t.direction == "read" for t in traffic):
        reason = "direct L2/read/all demand selected; overlapping derived owner is not added"
    elif execution is None or persistent:
        reason = "execution scope is not validated"
    elif not count_scope_ok or hit is None or total is None or not 0 <= hit <= total or total <= 0:
        reason = "LSU read hit/total sector counts are missing, inconsistent or not same-scope"
    else:
        reason = None
        cache_counts.append(ObservedCacheCounts("l1tex_lsu_read_counts", hit, total, count_records[0]["name"], count_records[1]["name"]))
    decisions.append({"metrics": list(count_keys), "category": "B", "status": "selected" if cache_counts else "not_applied",
                      "reason": reason or "L1 missed LSU global-load sectors become L2 request demand; binder must prove complete LSU read ownership"})
    for key, item in observation["metrics"].items():
        if key in count_keys:
            continue
        if item["category"] == "B" and key not in {t.observation_id for t in traffic} and key not in {d.get("metric") for d in decisions}:
            decisions.append({"metric": key, "category": "B", "status": "report_only", "reason": "no equivalent official demand unit/path mapping; count/rate retained, no L1/TEX to L1.5 substitution"})
    inputs = ObservedModelInputs(model_source_digest, model_context_digest, digest(observation), execution, tuple(traffic), cache_counts=tuple(cache_counts))
    return inputs, decisions
