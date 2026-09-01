"""Exercise the public v0.3 API on the frozen DAG-lowering anchors."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from experiments.reproducers.gate_dag_lowering_stage1_semantics import (
    _primfunc,
    _resolve_symbol,
)
from tilesight_for_tilelang import profile_primfunc
from tilesight_for_tilelang.report_validation import require_valid_report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--numeric", action="store_true")
    parser.add_argument("--case", action="append", default=[])
    arguments = parser.parse_args()
    manifest = json.loads(Path(arguments.manifest).read_text(encoding="utf-8"))
    rows = []
    errors = []
    for case in manifest["cases"]:
        if arguments.case and case["case_id"] not in arguments.case:
            continue
        builder = _resolve_symbol(case["factory_symbol"])(
            *case["factory_args"], **case["factory_kwargs"]
        )
        prim_func = _primfunc(builder.get_tir(**case["get_tir_kwargs"]))
        report = profile_primfunc(
            prim_func,
            gpu="h200",
            kernel_id=case["case_id"],
            ir_only=not arguments.numeric,
            specialization=case["get_tir_kwargs"],
            cache_dir=None,
        )
        payload = require_valid_report(report)
        row = {
            "case_id": case["case_id"],
            "overall_status": report.overall_status,
            "stages": [
                {
                    "stage": item.stage,
                    "status": item.status,
                    "requested": item.requested,
                    "diagnostics": [
                        {
                            "code": diagnostic.code,
                            "message": diagnostic.message,
                            "boundary": diagnostic.boundary,
                        }
                        for diagnostic in item.diagnostics
                    ],
                }
                for item in report.stages
            ],
            "numeric_requests": [
                {
                    "request_id": item.request_id,
                    "numeric_scope": item.numeric_scope,
                    "overall_status": item.overall_status,
                }
                for item in report.numeric_results
            ],
            "schema_version": payload["schema_version"],
        }
        rows.append(row)
        is_fft = case["case_id"].startswith("fft_")
        expected = "partial" if is_fft else "complete"
        if report.overall_status != expected:
            errors.append(
                f"{case['case_id']}: expected {expected}, got {report.overall_status}"
            )
        if arguments.numeric and not is_fft and not report.numeric_results:
            errors.append(f"{case['case_id']}: numeric result is missing")
        if not arguments.numeric and report.numeric_results:
            errors.append(f"{case['case_id']}: ir-only returned numeric results")
    print(json.dumps({"rows": rows, "errors": errors}, indent=2, sort_keys=True))
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
