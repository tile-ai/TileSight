"""Official paired-IR scan of the frozen explicit TileOps suite.

The adapter does not call device compilation or Op.forward. Builders must expose
IR without compiling or querying GPUs themselves; this runner is not a Python
sandbox. Each case has a process; unknown/error/timeout are retained as results.
"""

import argparse
from collections import Counter
import csv
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback


def write(path, data):
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )


def packed(path, data):
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        stream.write(data)


def worker(args):
    from tools.tileops_cases.core import build_source

    case = json.loads((args.output / "case.json").read_text())
    start = time.perf_counter()
    row = dict(
        case_id=case["id"],
        op=case["op"],
        kernel=case["kernel"],
        status="running",
        stage="get_tir",
        seconds={},
        boundary="official_paired_ir_profile",
        official_entry="model.api.prepare_source_primfunc/profile_prepared_source",
        gpu_execution=False,
    )

    def checkpoint(stage):
        row["stage"] = stage
        row["elapsed_seconds"] = time.perf_counter() - start
        write(args.output / "result.json", row)
        return time.perf_counter()

    try:
        t = checkpoint("get_tir")
        jit, prim = build_source(case)
        row["seconds"]["get_tir"] = time.perf_counter() - t
        from tilesight_for_tilelang.model.api import prepare_source_primfunc, profile_prepared_source
        from tilesight_for_tilelang.model.work.source import project_source_work
        from tilesight_for_tilelang.model.codec import encode_analysis_plan_bundle
        previous = ["prepare", time.perf_counter()]
        def progress(stage):
            now = time.perf_counter()
            row["seconds"][previous[0]] = now - previous[1]
            previous[:] = [stage, now]
            checkpoint(stage)
        prepared = prepare_source_primfunc(prim, builder=jit, kernel_id=case["id"], model_parameters={},
            target={"kind": "cuda", "arch": case["target"]["architecture"]},
            source_ref=case["builder"]["path"] + ":" + case["builder"]["symbol"],
            input_values=case.get("input_values", {}), progress=progress)
        row["seconds"][previous[0]] = time.perf_counter() - previous[1]
        for name, data in prepared.capture.artifacts:
            packed(args.output / f"{name}.json.gz", data)
        write(args.output / "capture.json", prepared.capture.payload())
        source, bindings = prepared.source_dag, prepared.parameters
        row["execution_environment"] = None if source.bundle.device_execution is None else asdict(source.bundle.device_execution)
        row["execution_selection"] = asdict(source.bundle.execution_selection)
        row["runtime_eligibility"] = prepared.payload()["runtime_eligibility"]
        row["assessment"] = asdict(source.assessment)
        t = checkpoint("work_report")
        packed(
            args.output / "bundle.json.gz",
            json.dumps(encode_analysis_plan_bundle(source.bundle)),
        )
        work = project_source_work(
            source, parameter_bindings=bindings, lift_periodic_axes=False
        )
        row["work"] = dict(
            partial_compute=sum(
                o.compute.status != "complete" for o in work.interpreted_operations
            ),
            partial_access=sum(
                o.access.status != "complete" for o in work.interpreted_operations
            ),
        )
        row["seconds"]["work_report"] = time.perf_counter() - t
        t = checkpoint("tilesight_native")
        profile = profile_prepared_source(prepared)
        native = profile.native
        payload = native.payload()
        packed(args.output / "profile.json.gz", json.dumps(profile.payload()))
        packed(args.output / "native.json.gz", json.dumps(payload))
        row["seconds"]["tilesight_native"] = time.perf_counter() - t
        row.update(status=native.status, reason=native.reason)
        best = payload.get("periodic_best_order") or {}
        row["kernel_body_seconds"] = best.get("kernel_body_s")
        row["ii_seconds"] = best.get("periodic_ii_s")
        seconds = row["kernel_body_seconds"]
        if native.status == "complete" and (
            not isinstance(seconds, (int, float))
            or not math.isfinite(seconds)
            or seconds <= 0
        ):
            row.update(
                status="complete_without_single_latency",
                reason="native result has no finite positive single kernel-body time",
            )
    except Exception as error:
        code = getattr(error, "code", None)
        saved = getattr(error, "artifacts", ())
        for name, data in saved:
            packed(args.output / f"{name}.json.gz", data)
        if hasattr(error, "capture_diagnostic"):
            write(args.output / "capture-failure.json", error.capture_diagnostic)
        row.update(
            status="unsupported" if code and code.startswith("MIDDLE_") and code.endswith("_UNSUPPORTED") else "failed",
            error_code=code,
            capture_artifact_sha256={name: hashlib.sha256(data.encode()).hexdigest() for name, data in saved},
            error_type=type(error).__name__,
            reason=str(error),
            traceback=traceback.format_exc(),
        )
    row["elapsed_seconds"] = time.perf_counter() - start
    write(args.output / "result.json", row)


def batch(args):
    from tools.tileops_cases.core import load_suite
    from tools.tileops_cases.inventory import build_inventory

    suite, snapshot = load_suite()
    cases = [c for c in suite["cases"] if not args.case or c["id"] in args.case]
    if args.case and {c["id"] for c in cases} != set(args.case):
        raise ValueError("unknown requested case")
    args.output.mkdir(parents=True, exist_ok=False)
    write(args.output / "inventory.json", build_inventory())
    repo = Path(__file__).resolve().parents[1]
    files = list((repo / "src").rglob("*.py")) + list(
        (repo / "tools/tileops_cases").glob("*.py")
    )
    files += [Path(__file__), repo / "tools/tileops_cases/cases.yaml"]
    write(
        args.output / "manifest.json",
        dict(
            snapshot=snapshot,
            cases=cases,
            timeout=args.timeout,
            workers=args.workers,
            executable=sys.executable,
            environment={
                k: os.environ.get(k)
                for k in (
                    "CUDA_VISIBLE_DEVICES",
                    "V2P_NUM_SMS",
                    "TILESIGHT_SOURCE_ROOT",
                    "TILELANG_DISABLE_CACHE",
                )
            },
            base_commit=(subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo,
                capture_output=True, text=True).stdout.strip() or None),
            file_sha256={
                p.relative_to(repo).as_posix(): hashlib.sha256(
                    p.read_bytes()
                ).hexdigest()
                for p in files
            },
        ),
    )

    def one(case):
        dest = args.output / case["id"]
        dest.mkdir()
        write(dest / "case.json", case)
        start = time.perf_counter()
        with (dest / "worker.log").open("w") as log:
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "tools.scan_middle_ir",
                    "--worker",
                    "--output",
                    str(dest),
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            timed_out = False
            try:
                proc.wait(timeout=args.timeout)
            except subprocess.TimeoutExpired:
                timed_out = True
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
        path = dest / "result.json"
        row = (
            json.loads(path.read_text())
            if path.exists()
            else dict(case_id=case["id"], stage="worker_start")
        )
        row.update(
            exit_code=proc.returncode, process_seconds=time.perf_counter() - start
        )
        if timed_out or proc.returncode:
            row["status"] = "timeout" if timed_out else "process_failed"
        write(path, row)
        return row

    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed([pool.submit(one, case) for case in cases]):
            row = future.result()
            results.append(row)
            write(
                args.output / "results.json",
                sorted(results, key=lambda r: r["case_id"]),
            )
            print(
                len(results), "/", len(cases), row["case_id"], row["status"], flush=True
            )
    summary = dict(
        total=len(cases),
        finished=len(results),
        statuses=dict(Counter(r["status"] for r in results)),
        gap_stages=dict(
            Counter(r.get("stage") for r in results if r["status"] != "complete")
        ),
        gap_reasons=dict(
            Counter(
                r.get("reason", r["status"])
                for r in results
                if r["status"] != "complete"
            )
        ),
    )
    write(args.output / "summary.json", summary)
    columns = [
        "case_id",
        "op",
        "kernel",
        "status",
        "stage",
        "kernel_body_seconds",
        "ii_seconds",
        "elapsed_seconds",
        "process_seconds",
        "reason",
    ]
    with (args.output / "results.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in sorted(results, key=lambda r: r["case_id"]):
            writer.writerow(
                {**row, "kernel": json.dumps(row.get("kernel"), ensure_ascii=False)}
            )
    print(json.dumps(summary, ensure_ascii=False), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--case", action="append")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--timeout", type=int, default=360)
    args = ap.parse_args()
    args.output = args.output.resolve()
    worker(args) if args.worker else batch(args)


if __name__ == "__main__":
    main()
