"""Fresh Python -> TIR -> official TileSight -> JSON/HTML/CSV smoke test.

Run with the installed adapter and existing TileLang dependencies. Each case
uses a fresh subprocess; no saved PrimFunc or prediction is supplied.

This preserves the M6 specimens: pass --examples tests/fixtures/source_examples/kernels.
The four current public examples instead use examples/python_api.py.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch


CASES = {
    "gemm": ("gemm.py", {"m": 8192, "n": 8192, "k": 8192}, {
        "block_M": 128, "block_N": 128, "block_K": 64,
        "num_stages": 3, "thread_num": 128, "enable_rasteration": False,
    }),
    "attention": ("softcap_attention.py", {
        "batch": 1, "heads": 16, "seq_q": 8192, "seq_kv": 8192,
        "head_dim": 64, "softcap": 50.0,
    }, {}),
    "elementwise_reduction": ("elementwise_reduction.py", {
        "rows": 128, "columns": 128, "threads": 128,
    }, {}),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--examples", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tilesight-root", required=True)
    parser.add_argument("--case", choices=CASES)
    args = parser.parse_args()
    if not args.case:
        args.output.mkdir(parents=True, exist_ok=False)
        records = []
        for name in CASES:
            command = [sys.executable, "-I", str(Path(__file__).resolve()),
                       "--examples", str(args.examples.resolve()),
                       "--output", str(args.output.resolve()),
                       "--tilesight-root", args.tilesight_root, "--case", name]
            started = time.time()
            with (args.output / f"{name}.log").open("w") as log:
                result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                                        env={**os.environ, "CUDA_VISIBLE_DEVICES": "",
                                             "TILELANG_DISABLE_CACHE": "1"}, timeout=600)
            records.append({"case": name, "command": command,
                            "returncode": result.returncode,
                            "elapsed_seconds": time.time() - started})
            print(json.dumps(records[-1]), flush=True)
            (args.output / "run.json").write_text(json.dumps(records, indent=2) + "\n")
        return int(any(r["returncode"] for r in records))

    import tilelang
    from tilelang.jit import JITImpl
    from tilesight_for_tilelang import source_cli
    from tilesight_for_tilelang.model.api import profile_source_file

    # Verify that the actual public entry comes from the new installed wheel.
    import inspect
    implementation = Path(inspect.getfile(profile_source_file)).resolve()
    if not implementation.is_relative_to(Path(sys.prefix).resolve()):
        raise RuntimeError(f"adapter is not installed in this isolated environment: {implementation}")
    filename, factory, specialization = CASES[args.case]
    source = args.examples / filename
    json_path = args.output / f"{args.case}.json"
    html_path = args.output / f"{args.case}.html"
    tables = args.output / f"{args.case}-tables"
    argv = [f"{source}:build_kernel", "--factory-args", json.dumps(factory),
            "--specialization", json.dumps(specialization),
            "--tilesight-source-root", args.tilesight_root,
            "--kernel-id", args.case, "--output", str(json_path),
            "--report-html", str(html_path), "--report-tables", str(tables)]
    real_get_tir = JITImpl.get_tir
    calls = []

    def get_tir(self, *positional, **keywords):
        calls.append({"positional_count": len(positional), "keyword_names": sorted(keywords)})
        return real_get_tir(self, *positional, **keywords)

    with patch.object(JITImpl, "get_tir", get_tir), patch.object(
        JITImpl, "compile", side_effect=RuntimeError("compilation forbidden in source test")
    ) as compile_guard:
        code = source_cli.main(argv)
    payload = json.loads(json_path.read_text())
    evidence = {
        "case": args.case, "cli_argv": argv, "exit_code": code,
        "python": sys.version, "tilelang": tilelang.__version__,
        "implementation": str(implementation), "sys_prefix": sys.prefix,
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "fresh_get_tir_calls": calls, "compile_calls": compile_guard.call_count,
        "status": payload.get("status"), "results": payload.get("results"),
        "error": payload.get("error"),
        "csv_files": sorted(p.name for p in tables.glob("*.csv")),
        "html_bytes": html_path.stat().st_size if html_path.exists() else 0,
    }
    (args.output / f"{args.case}-evidence.json").write_text(json.dumps(evidence, indent=2) + "\n")
    if code or payload.get("status") != "complete" or not calls or compile_guard.call_count:
        raise RuntimeError(json.dumps(evidence))
    seconds = payload["results"]["kernel_body_latency"]["seconds"]
    if not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or seconds <= 0:
        raise RuntimeError(f"invalid kernel body latency: {seconds!r}")
    if not evidence["csv_files"] or not evidence["html_bytes"]:
        raise RuntimeError("missing rendered reports")
    print(json.dumps(evidence), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
