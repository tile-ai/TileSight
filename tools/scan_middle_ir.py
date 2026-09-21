"""Experimental pre-LowerTileOp scan of the frozen explicit TileOps suite.

No Op.forward, device compilation, GPU execution, or model implementation patch.
Each case has a separate process; unknown/error/timeout are retained as results.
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


def normalize_threads(func, tvm):
    def post(node):
        if (
            isinstance(node, tvm.tirx.AttrStmt)
            and str(node.attr_key) == "thread_extent"
        ):
            iv = node.node
            if not isinstance(iv, tvm.tirx.IterVar) or not iv.thread_tag:
                raise ValueError("thread_extent without a typed thread axis")
            binding = tvm.tirx.IterVar(
                tvm.ir.Range.from_min_extent(0, node.value),
                iv.var,
                tvm.tirx.IterVar.ThreadIndex,
                iv.thread_tag,
            )
            return tvm.tirx.For(
                iv.var,
                0,
                node.value,
                tvm.tirx.ForKind.THREAD_BINDING,
                node.body,
                thread_binding=binding,
            )
        return node

    return func.with_body(
        tvm.tirx.stmt_functor.ir_transform(func.body, None, post, ["tirx.AttrStmt"])
    )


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
        boundary="before_LowerTileOp",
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
        from tilelang import tvm
        from tilelang.engine.lower import lower_to_host_device_ir

        packed(
            args.output / "source.json.gz",
            tvm.ir.save_json(tvm.IRModule({"main": prim})),
        )
        row["seconds"]["get_tir"] = time.perf_counter() - t
        config = dict(getattr(jit, "pass_configs", None) or {})
        flags = getattr(jit, "compile_flags", None)
        if flags:
            config["tl.device_compile_flags"] = flags
        row["pass_configs"] = config
        target = tvm.target.Target(
            {"kind": "cuda", "arch": case["target"]["architecture"]}
        )
        row["target"] = str(target)
        t = checkpoint("lower_to_checkpoint")
        captures = []

        class CheckpointReached(Exception):
            pass

        @tvm.ir.instrument.pass_instrument
        class Capture:
            def run_before_pass(self, mod, info):
                if info.name.split(".")[-1] == "LowerTileOp":
                    captures.append(tvm.ir.save_json(mod))
                    raise CheckpointReached("intentional stop before LowerTileOp")

        try:
            with (
                tvm.transform.PassContext(
                    opt_level=3, config=config, instruments=[Capture()]
                ),
                target,
            ):
                lower_to_host_device_ir(prim, target=target)
        except Exception:
            # TVM can wrap Python callback exceptions. The capture proves that
            # this is our deliberate stop, not a failed pass accepted as valid.
            if len(captures) != 1:
                raise
        if len(captures) != 1:
            raise ValueError("expected exactly one pre-LowerTileOp checkpoint")
        packed(args.output / "middle.json.gz", captures[0])
        row["middle_sha256"] = hashlib.sha256(captures[0].encode()).hexdigest()
        mod = tvm.ir.load_json(captures[0])
        funcs = list(mod.functions.values())
        if len(funcs) != 1:
            raise ValueError("checkpoint contains multiple PrimFuncs")
        prim = normalize_threads(funcs[0], tvm)
        row["seconds"]["lower_to_checkpoint"] = time.perf_counter() - t
        t = checkpoint("semantic_graph")
        from tilesight_for_tilelang.model.analysis import build_source_dag
        from tilesight_for_tilelang.model.values.analysis import prepare_source_values
        from tilesight_for_tilelang.model.work.source import project_source_work
        from tilesight_for_tilelang.model.backends.tilesight.native import (
            model_source_native_latency,
        )
        from tilesight_for_tilelang.model.codec import encode_analysis_plan_bundle

        source = build_source_dag(
            prim,
            kernel_id=case["id"],
            target_arch=case["target"]["architecture"],
            source_ref=case["builder"]["path"] + ":" + case["builder"]["symbol"],
        )
        row["assessment"] = asdict(source.assessment)
        row["seconds"]["semantic_graph"] = time.perf_counter() - t
        t = checkpoint("values_work")
        source, bindings, _ = prepare_source_values(
            source, {}, input_values=case.get("input_values", {})
        )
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
        row["seconds"]["values_work"] = time.perf_counter() - t
        t = checkpoint("tilesight_native")
        native = model_source_native_latency(source, parameter_bindings=bindings)
        payload = native.payload()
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
        row.update(
            status="failed",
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
            base_commit=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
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
