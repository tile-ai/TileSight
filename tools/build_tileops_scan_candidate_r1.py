"""Promote the immutable R0 scan baseline with reviewed Stage-R1 entry facts."""

from __future__ import annotations

import argparse
import json
from copy import deepcopy
from pathlib import Path
from typing import Any

try:
    from tools.tileops_scan_r0 import (
        _canonical_identity_promotions,
        derived_child_lineage_id,
        publish_immutable,
        sha256_file,
        sha256_json,
        validate_candidate_snapshot,
    )
except ModuleNotFoundError:  # Direct ``python tools/...`` execution.
    from tileops_scan_r0 import (  # type: ignore[no-redef]
        _canonical_identity_promotions,
        derived_child_lineage_id,
        publish_immutable,
        sha256_file,
        sha256_json,
        validate_candidate_snapshot,
    )

R1_SOURCE_MANIFESTS = (
    "tileops-entry-provider-observation-r1.json",
    "tileops-entry-provider-stability-r1.json",
    "tileops-entry-surface-audit-r1.json",
    "tileops-entry-transition-r1.json",
)


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _source_record(path: Path) -> dict[str, Any]:
    return {
        "name": path.name,
        "sha256": sha256_file(path),
        "size_bytes": path.stat().st_size,
    }


def _promoted_row(
    parent: dict[str, Any],
    candidate: dict[str, Any],
    *,
    resolution_status: str,
    diagnostic_codes: list[str],
    split: bool,
) -> dict[str, Any]:
    row = deepcopy(parent)
    parent_id = parent["baseline_row_id"]
    identity = row["identity"]
    identity["identity_payload"] = deepcopy(candidate["identity_payload"])
    identity["status"] = "complete"
    identity["missing_identity_fields"] = []
    stable_id = candidate["concrete_specialization_id"]
    row["stable_specialization_id"] = stable_id
    row["parent_baseline_row_ids"] = [parent_id]
    if split:
        row["baseline_row_id"] = derived_child_lineage_id([parent_id], stable_id)
    row["layer_snapshot"]["entry"] = {
        "status": "resolved",
        "disposition": resolution_status,
        "entry_id": candidate["entry_id"],
        "source_surface_id": candidate["source_surface_id"],
        "execution_ordinal": candidate["execution_ordinal"],
    }
    row["layer_snapshot"]["diagnostic_codes"] = sorted(set(diagnostic_codes))
    row["row_metadata"]["r1_entry_disposition"] = resolution_status
    row["row_metadata"]["r1_entry_id"] = candidate["entry_id"]
    row["row_metadata"]["r1_execution_ordinal"] = candidate[
        "execution_ordinal"
    ]
    return row


def _disposition_row(
    parent: dict[str, Any], resolution: dict[str, Any]
) -> dict[str, Any]:
    row = deepcopy(parent)
    codes = [item["code"] for item in resolution["diagnostics"]]
    row["layer_snapshot"]["entry"] = {
        "status": "resolved_disposition",
        "disposition": resolution["status"],
        "candidate_count": 0,
    }
    row["layer_snapshot"]["diagnostic_codes"] = sorted(set(codes))
    row["row_metadata"]["r1_entry_disposition"] = resolution["status"]
    row["row_metadata"]["r1_entry_diagnostic_codes"] = sorted(set(codes))
    return row


def build_candidate(
    baseline: dict[str, Any],
    observation: dict[str, Any],
    *,
    manifest_dir: Path,
) -> dict[str, Any]:
    result = deepcopy(baseline)
    payload = result["payload"]
    payload["parent_payload_sha256"] = baseline["integrity"]["payload_sha256"]
    observed = {
        (item["test_id"], item["kernel_class"]): item
        for item in observation["records"]
    }
    matched: set[tuple[str, str]] = set()
    rows: list[dict[str, Any]] = []
    for parent in payload["rows"]:
        key = (parent["fixture_id"], parent["kernel_class"])
        record = observed.get(key)
        if record is None:
            rows.append(parent)
            continue
        matched.add(key)
        resolution = record["resolution"]
        candidates = resolution["candidates"]
        codes = [item["code"] for item in resolution["diagnostics"]]
        if not candidates:
            rows.append(_disposition_row(parent, resolution))
            continue
        split = len(candidates) > 1
        rows.extend(
            _promoted_row(
                parent,
                candidate,
                resolution_status=resolution["status"],
                diagnostic_codes=codes,
                split=split,
            )
            for candidate in candidates
        )
    missing = sorted(set(observed) - matched)
    if missing:
        raise ValueError(f"R1 observations lack R0 baseline lineage: {missing!r}")
    payload["rows"] = rows
    payload["row_count"] = len(rows)
    payload["identity_promotions"] = _canonical_identity_promotions(rows)
    existing_names = {item["name"] for item in payload["source_manifests"]}
    for name in R1_SOURCE_MANIFESTS:
        if name not in existing_names:
            payload["source_manifests"].append(_source_record(manifest_dir / name))
    result["integrity"]["payload_sha256"] = sha256_json(payload)
    errors = validate_candidate_snapshot(result, manifest_dir=manifest_dir)
    if errors:
        raise ValueError(f"invalid R1 scan candidate: {errors!r}")
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--observation", type=Path, required=True)
    parser.add_argument("--manifest-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    candidate = build_candidate(
        _load(arguments.baseline),
        _load(arguments.observation),
        manifest_dir=arguments.manifest_dir,
    )
    status = publish_immutable(arguments.output, candidate)
    print(
        json.dumps(
            {
                "status": status,
                "path": str(arguments.output),
                "row_count": candidate["payload"]["row_count"],
                "promotion_count": len(candidate["payload"]["identity_promotions"]),
                "payload_sha256": candidate["integrity"]["payload_sha256"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
