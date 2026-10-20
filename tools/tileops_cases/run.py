"""Profile explicit TileOps kernel cases (never ``Op.forward`` or automatic dispatch).

    python -m tools.tileops_cases.run list
    python -m tools.tileops_cases.run check
    python -m tools.tileops_cases.run model --case gemm-ws-f16-8192 --output out/gemm
    python -m tools.tileops_cases.run coverage --output out/coverage --jobs 8

Each case is built and profiled in its own process with the GPU hidden. A
refusal is recorded with its code; it is never turned into a time.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import csv
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

from .core import ROOT, build_source, identity, load_suite, profile_case

REPO = ROOT.parents[1]


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=1, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_csv(results, path: Path) -> None:
    """One row per case; messages are cut to one line of 300 characters, without local paths."""

    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("case_id", "op", "kernel", "status", "estimate_us", "resident_ctas_per_sm", "refusal_code",
                         "refusal"))
        for r in results:
            problem = r.get("refusal") or r.get("error") or {}
            message = (problem.get("message") or "").replace(str(REPO) + os.sep, "").replace(str(Path.home()), "~")
            writer.writerow((r["case_id"], r["op"], r["kernel"], r["status"],
                             "" if r.get("estimate_us") is None else "%.3f" % r["estimate_us"], r.get("residency", ""),
                             problem.get("code") or problem.get("type") or "", message.replace("\n", " ")[:300]))


def find_case(case_id: str):
    suite, snapshot = load_suite()
    matches = [case for case in suite["cases"] if case["id"] == case_id]
    if len(matches) != 1:
        raise ValueError("unknown case: %s" % case_id)
    return matches[0], snapshot


def model_worker(args) -> int:
    """Runs inside the isolated process: build the PrimFunc, profile it, write result.json."""

    result = {"case_id": args.case, "status": "failed", "stage": "case"}
    started = time.time()
    try:
        case, snapshot = find_case(args.case)
        result["stage"] = "build"
        jit, prim = build_source(case)
        script = prim.script()
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "kernel.tir.txt").write_text(script, encoding="utf-8")
        result["identity"] = identity(case, snapshot, script)
        result["stage"] = "profile"
        profile = profile_case(case, jit, prim, args.tilesight_source_root)
        from tilesight_for_tilelang.report import write_bundle
        write_bundle(profile, args.output / "report", perfetto=False)
        result.update(status=profile.status, stage="done", refusal=profile.refusal)
        if profile.status == "complete":
            result["estimate_us"] = profile.estimate.kernel_body_s * 1e6
            result["residency"] = profile.estimate.residency
    except Exception as error:  # a build or model failure is a result of this case
        result.update(error={"type": type(error).__name__, "message": str(error)[:2000],
                             "traceback": traceback.format_exc()[-4000:]})
    result["seconds"] = round(time.time() - started, 2)
    write_json(args.output / "result.json", result)
    return 0 if result["status"] == "complete" else 3 if result["status"] in ("refused", "partial") else 2


def run_isolated(case_id: str, output: Path, tilesight_source_root, timeout: float) -> dict:
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "",
           "PYTHONPATH": os.pathsep.join([str(REPO / "src"), str(REPO), os.environ.get("PYTHONPATH", "")])}
    if tilesight_source_root:
        env["TILESIGHT_SOURCE_ROOT"] = str(tilesight_source_root)
    output.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-m", "tools.tileops_cases.run", "_model", "--case", case_id, "--output", str(output)]
    try:
        with (output / "worker.log").open("w", encoding="utf-8") as log:
            subprocess.run(command, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"case_id": case_id, "status": "failed", "stage": "timeout", "error": {"type": "Timeout",
                                                                                      "message": "%ss" % timeout}}
    path = output / "result.json"
    if not path.is_file():
        return {"case_id": case_id, "status": "failed", "stage": "worker", "error": {
            "type": "WorkerCrashed", "message": "no result.json; see worker.log"}}
    return json.loads(path.read_text(encoding="utf-8"))


def coverage(args) -> int:
    suite, _snapshot = load_suite()
    cases = [c for c in suite["cases"] if not args.case or c["id"] in args.case]
    args.output.mkdir(parents=True, exist_ok=True)
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = {pool.submit(run_isolated, c["id"], args.output / c["id"], args.tilesight_source_root,
                               args.timeout): c for c in cases}
        for future in concurrent.futures.as_completed(futures):
            case = futures[future]
            row = future.result()
            row["op"] = case["op"]
            row["kernel"] = case["kernel"]["symbol"]
            results.append(row)
            print("%-60s %-9s %s" % (case["id"], row["status"], row.get("estimate_us") or
                                     (row.get("refusal") or {}).get("code") or row.get("error", {}).get("type")),
                  flush=True)
    results.sort(key=lambda r: r["case_id"])
    write_csv(results, args.output / "coverage.csv")
    summary ={"cases": len(results), "status": dict(collections.Counter(r["status"] for r in results)),
               "reasons": dict(collections.Counter((r.get("refusal") or {}).get("code") or (r.get("error") or {}).get("type")
                                                   for r in results if r["status"] != "complete").most_common())}
    write_json(args.output / "coverage.json", {"summary": summary, "results": results})
    print(json.dumps(summary, indent=1))
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("mode", choices=("list", "check", "model", "coverage", "_model"))
    parser.add_argument("--case", action="append", help="case id (repeatable for coverage)")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--tilesight-source-root", default=os.environ.get("TILESIGHT_SOURCE_ROOT"))
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=900)
    args = parser.parse_args(argv)
    if args.mode == "list":
        suite, _ = load_suite()
        for case in suite["cases"]:
            print("%-60s %-40s %s" % (case["id"], case["op"], case["kernel"]["symbol"]))
        return 0
    if args.mode == "check":
        suite, snapshot = load_suite()
        print("%d cases, snapshot %s (TileOps %s): OK" % (len(suite["cases"]), snapshot["id"], snapshot["commit"]))
        return 0
    if args.output is None:
        parser.error("--output is required")
    if args.mode == "_model":
        args.case = args.case[0]
        return model_worker(args)
    if args.mode == "model":
        if not args.case or len(args.case) != 1:
            parser.error("model needs exactly one --case")
        result = run_isolated(args.case[0], args.output, args.tilesight_source_root, args.timeout)
        print(json.dumps({k: result.get(k) for k in ("case_id", "status", "estimate_us", "refusal", "error")}, default=str))
        return 0 if result["status"] == "complete" else 3 if result["status"] in ("refused", "partial") else 2
    return coverage(args)


if __name__ == "__main__":
    raise SystemExit(main())
