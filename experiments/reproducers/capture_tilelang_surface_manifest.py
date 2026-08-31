#!/usr/bin/env python3
"""Capture inventory once and materialize every Stage-B derived artifact."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from tilesight_for_tilelang.catalog import build_stage_a_catalog
from tilesight_for_tilelang.catalog.inventory import (
    CaptureMode,
    InventoryContext,
    InventoryWorkflowPublicationError,
    SourceRevision,
    compatibility_manifest_to_payload,
    default_inventory_profile_contract,
    default_inventory_scanner_registry,
    git_worktree_identity,
    inventory_capture_to_payload,
    reconciliation_report_to_payload,
    run_inventory_workflow,
    summarize_reconciliation_issues,
    synchronize_catalog_docs,
)
from tilesight_for_tilelang.catalog.tilelang.v0_1_12 import (
    TILELANG_REVISION,
)


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _issue_groups(report, capture) -> list[dict[str, object]]:
    return [
        {
            "severity": item.severity.value,
            "status": item.status.value,
            "code": item.code,
            "observation_kind": item.observation_kind,
            "count": item.count,
        }
        for item in summarize_reconciliation_issues(report, capture)
    ]


def _write_publication_rejection(
    output: Path,
    error: InventoryWorkflowPublicationError,
    *,
    wall_time_seconds: float,
) -> None:
    """Persist failed publication evidence without retaining a stale manifest."""

    manifest_path = output / "compatibility-manifest.json"
    try:
        manifest_path.unlink(missing_ok=True)
    except OSError as unlink_error:
        raise RuntimeError(
            "cannot clear stale compatibility manifest after publication rejection"
        ) from unlink_error
    _write_json(
        output / "inventory-capture.json",
        inventory_capture_to_payload(error.capture),
    )
    _write_json(
        output / "reconciliation-report.json",
        reconciliation_report_to_payload(error.reconciliation),
    )
    _write_json(
        output / "gate-summary.json",
        {
            "capture_digest": error.capture.capture_digest,
            "manifest_digest": None,
            "capture_scan_passes": error.capture_scan_passes,
            "scanner_runs": error.scanner_runs,
            "observations": len(error.capture.payload.observations),
            "wall_time_seconds": wall_time_seconds,
            "matched": len(error.reconciliation.matched_subject_keys),
            "issue_groups": _issue_groups(error.reconciliation, error.capture),
            "publication_error": str(error),
        },
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tilelang-source", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--captured-at-utc", required=True)
    parser.add_argument("--generated-at-utc", required=True)
    parser.add_argument("--published", action="store_true")
    parser.add_argument("--write-generated-docs", action="store_true")
    arguments = parser.parse_args()
    if arguments.write_generated_docs and not arguments.published:
        parser.error("PREVIEW capture cannot overwrite checked-in generated docs")

    catalog = build_stage_a_catalog()
    worktree_identity = git_worktree_identity(REPO_ROOT)
    adapter_revision = worktree_identity.head_revision
    context = InventoryContext(
        REPO_ROOT,
        REPO_ROOT / "src" / "tilesight_for_tilelang",
        REPO_ROOT / "tests",
        catalog,
        adapter_revision,
        "tilelang-v0.1.12-sm90a-v1",
        "sm_90a",
        tilelang_source_root=arguments.tilelang_source.resolve(),
    )
    started = time.perf_counter()
    try:
        result = run_inventory_workflow(
            context,
            default_inventory_scanner_registry(),
            profile=default_inventory_profile_contract(),
            capture_mode=(
                CaptureMode.PUBLISHED if arguments.published else CaptureMode.PREVIEW
            ),
            source_revisions=(
                SourceRevision("superAngGao/tilesight-for-tilelang", adapter_revision),
                SourceRevision("tile-ai/tilelang", TILELANG_REVISION),
            ),
            captured_at_utc=arguments.captured_at_utc,
            generated_at_utc=arguments.generated_at_utc,
            worktree_identity=worktree_identity,
        )
    except InventoryWorkflowPublicationError as error:
        wall_time_seconds = time.perf_counter() - started
        output = arguments.output_dir.resolve()
        _write_publication_rejection(
            output,
            error,
            wall_time_seconds=wall_time_seconds,
        )
        return 1
    wall_time_seconds = time.perf_counter() - started
    output = arguments.output_dir.resolve()
    _write_json(
        output / "inventory-capture.json", inventory_capture_to_payload(result.capture)
    )
    _write_json(
        output / "reconciliation-report.json",
        reconciliation_report_to_payload(result.reconciliation),
    )
    _write_json(
        output / "compatibility-manifest.json",
        compatibility_manifest_to_payload(result.manifest),
    )
    _write_json(
        output / "gate-summary.json",
        {
            "capture_digest": result.capture.capture_digest,
            "manifest_digest": result.manifest.manifest_digest,
            "capture_scan_passes": result.capture_scan_passes,
            "scanner_runs": result.scanner_runs,
            "observations": len(result.capture.payload.observations),
            "wall_time_seconds": wall_time_seconds,
            "matched": len(result.reconciliation.matched_subject_keys),
            "issue_groups": _issue_groups(result.reconciliation, result.capture),
        },
    )
    if arguments.write_generated_docs:
        synchronize_catalog_docs(REPO_ROOT, result.generated_docs, check=False)
    return 0 if result.reconciliation.valid else 1


if __name__ == "__main__":
    raise SystemExit(main())
