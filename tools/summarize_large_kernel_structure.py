"""Produce a compact, hashed summary of source structure verification reports."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for path in sorted(args.input.glob("*.fp16.*.json")):
        raw = path.read_bytes()
        report = json.loads(raw)
        rows.append(
            {
                "case": report["case"],
                "raw_report_sha256": hashlib.sha256(raw).hexdigest(),
                "tree_status": report["assessment"]["status"],
                "cta_count": report["cta_count"],
                "work_totals": report["work_totals"],
                "checks": report["checks"],
                "lse_output_bytes_amendment": report[
                    "theory_lse_output_bytes_amendment"
                ],
                "finite_axis_ids": report["execution_plan"]["finite_region_axis_ids"],
                "periodic_axis_ids": report["execution_plan"]["periodic_axis_ids"],
                "disabled_operations": [
                    item["semantic_operation_id"]
                    for item in report["accounting"]
                    if item["disposition"] == "predicate_disabled"
                ],
                "condition_proofs": report["condition_proofs"],
                "selector_proofs": report["execution_plan"]["branch_partition_proofs"],
                "periodic_status": report["periodic"]["status"],
                "periodic_loops": [
                    {
                        key: value
                        for key, value in loop.items()
                        if key
                        in (
                            "annotation_id",
                            "iterations",
                            "stages",
                            "best_ii_s",
                            "worst_ii_s",
                            "search_complete",
                            "search_config",
                            "orderings_explored",
                            "reason",
                            "phase_ids",
                            "dependencies",
                            "token_buffers",
                        )
                    }
                    for loop in report["periodic"]["loops"]
                ],
                "finite_witnesses": report["finite_witnesses"],
                "witness_checks": report["witness_checks"],
            }
        )
    root = Path(__file__).resolve().parents[1]
    source_files = {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted((root / "src").rglob("*.py"))
    }
    payload = {
        "schema_version": "large-kernel-source-structure-verification/v1",
        "baseline_adapter_revision": "62201aad51c7bc5651879e8d7aad7e1d063a7bee",
        "adapter_source_file_sha256": source_files,
        "tilesight_revision": "48e4158459bee5df830ae4ab7dda541edaa3dc4d",
        "tileops_revision": "95ba6cae78856ec2f610535fde3d44df198d39e8",
        "environment": {
            "server": "183.166.183.33",
            "remote_workspace": "/home/ang.gao/tilesight-structure-check-2u8ucE",
            "python": "/home/ang.gao/miniforge3/envs/tilesight-tl012/bin/python",
            "tilelang_version": "0.1.12",
            "model_architecture": "H200_SXM.microbench",
            "model_input": "Python/get_tir; no generated CUDA or binary metadata",
            "timing_measurement": "none; no CUPTI or CUDA event run in this verification",
        },
        "case_count": len(rows),
        "structural_checks_pass": bool(rows)
        and all(all(row["checks"].values()) for row in rows),
        "complete_periodic_search_count": sum(
            loop["search_complete"] is True
            for row in rows
            for loop in row["periodic_loops"]
        ),
        "cases": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                key: payload[key]
                for key in (
                    "case_count",
                    "structural_checks_pass",
                    "complete_periodic_search_count",
                )
            }
        )
    )
    return 0 if payload["structural_checks_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
