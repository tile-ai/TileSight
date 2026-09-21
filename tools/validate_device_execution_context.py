"""Small CPU validation utility for saved profiles and exact manifest identity.

This does not compile device code, run a kernel, or approximate IR identities.
"""
import argparse
import json
from pathlib import Path
import time
import gzip
import hashlib
from collections import Counter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "summarize", "compare", "residency", "scan-compare"))
    parser.add_argument("--case", choices=("gemm", "gqa", "gelu", "sum"))
    parser.add_argument("--model", type=Path)
    parser.add_argument("--first", type=Path)
    parser.add_argument("--second", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    start = time.perf_counter()
    if args.mode == "prepare":
        from examples.run import entry_for
        import os
        from tilesight_for_tilelang.model.api import prepare_source_file
        from tilesight_tilelang_runtime.joint import prepare_manifest
        entry = entry_for(args.case, os.environ["TILESIGHT_SOURCE_ROOT"])
        prepared = prepare_source_file(**entry)
        result = {"manifest": prepare_manifest(entry, prepared=prepared),
                  "capture": prepared.capture.payload(), "gpu_execution": False,
                  "seconds": time.perf_counter() - start}
    elif args.mode == "summarize":
        payload = json.loads(args.model.read_text())
        execution = payload["compiled_execution"]["device_execution"]
        result = {"profile": str(args.model), "status": payload["status"],
                  "native_reason": payload["tilesight_native_latency"].get("reason"),
                  "periodic_status": payload["tilesight_periodic"].get("status"),
                  "composite_status": payload["tilesight_composite"].get("status"),
                  "kernel_body_seconds": payload["results"]["kernel_body_latency"]["seconds"],
                  "execution": execution, "capture": payload["compiled_execution"]["capture"],
                  "gpu_execution": False}
    elif args.mode == "residency":
        def read(path):
            return json.loads(gzip.decompress(path.read_bytes()) if path.suffix == ".gz" else path.read_text())
        def records(value, path=""):
            found = []
            if isinstance(value, dict):
                if "selected_ctas_per_sm" in value or "modeled_ctas_per_sm" in value:
                    found.append({"path": path, "value": value})
                    return found
                for key, item in value.items():
                    found.extend(records(item, path + "." + key))
            elif isinstance(value, list):
                for index, item in enumerate(value):
                    found.extend(records(item, path + f"[{index}]"))
            return found
        result = {"first": records(read(args.first)), "second": records(read(args.second))}
    elif args.mode == "scan-compare":
        first = {r["case_id"]: r for r in json.loads(args.first.read_text(encoding="utf-8"))}
        second = {r["case_id"]: r for r in json.loads(args.second.read_text(encoding="utf-8"))}
        def category(row):
            reason = row.get("reason") or ""
            if row["status"] == "complete":
                return "complete"
            if row["status"] == "timeout":
                return "timeout"
            if "completion_unproved" in reason or "arrival_unproved" in reason:
                return "R2a_unproved_request"
            if "DEVICE_KERNEL_AMBIGUOUS" in reason:
                return "device_kernel_ambiguous"
            if "absent from the remaining census" in reason:
                return "middle_census_missing"
            if row.get("stage") == "get_tir":
                trace = row.get("traceback", "").replace("\\", "/")
                if "tilelang/jit" in trace:
                    return "builder_early_compile"
                if "torch/cuda/" in trace or "No CUDA GPUs are available" in reason:
                    return "builder_import_gpu_query"
            return row.get("stage", "unknown") + ":" + row["status"]
        changed = [{"case_id": key, "before": first[key]["status"], "after": second[key]["status"],
                    "category": category(second[key]), "before_seconds": first[key].get("kernel_body_seconds"),
                    "after_seconds": second[key].get("kernel_body_seconds")}
                   for key in sorted(first.keys() & second.keys())
                   if first[key]["status"] != second[key]["status"]]
        result = {"before_path": str(args.first.resolve()), "after_path": str(args.second.resolve()),
                  "before_sha256": hashlib.sha256(args.first.read_bytes()).hexdigest(),
                  "after_sha256": hashlib.sha256(args.second.read_bytes()).hexdigest(),
                  "before_count": len(first), "after_count": len(second),
                  "before_statuses": dict(Counter(r["status"] for r in first.values())),
                  "after_statuses": dict(Counter(r["status"] for r in second.values())),
                  "after_categories": dict(Counter(category(r) for r in second.values())),
                  "status_transitions": dict(Counter(r["before"] + "->" + r["after"] for r in changed)),
                  "changed": changed,
                  "new_complete": [r["case_id"] for r in changed if r["after"] == "complete"],
                  "lost_complete": [r for r in changed if r["before"] == "complete"],
                  "common_complete_latency_changes": [{"case_id": key,
                      "before_seconds": first[key].get("kernel_body_seconds"), "after_seconds": second[key].get("kernel_body_seconds")}
                      for key in sorted(first.keys() & second.keys()) if first[key]["status"] == second[key]["status"] == "complete"
                      and first[key].get("kernel_body_seconds") != second[key].get("kernel_body_seconds")],
                  "note": "before is historical pre-R2a experimental scan; not a same-version regression oracle"}
    else:
        from tilesight_tilelang_runtime.source_identity import identity_view
        first = json.loads(args.first.read_text())["manifest"]
        second = json.loads(args.second.read_text())["manifest"]
        a, b = identity_view(first), identity_view(second)
        result = {"exact_match": a == b,
                  "differing_top_level_fields": sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k)),
                  "differing_source_identity_fields": sorted(k for k in a["source_identity"].keys() | b["source_identity"].keys()
                      if a["source_identity"].get(k) != b["source_identity"].get(k)),
                  "cross_process_cache": "disabled", "approximate_match": False}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"mode": args.mode, "output": str(args.output), "seconds": time.perf_counter()-start,
                      "exact_match": result.get("exact_match"), "status": result.get("status")}), flush=True)


if __name__ == "__main__":
    main()
