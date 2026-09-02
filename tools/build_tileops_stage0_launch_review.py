"""Render structural multi-launch candidates for explicit human review."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path

from tilesight_for_tilelang.contracts import content_digest
from tilesight_for_tilelang.coverage_contracts import CompiledKernelKey, EntryAttemptKey
from tilesight_for_tilelang.coverage_stage0 import (
    _capture_identity_evidence,
    _catalog_entry_surface_id,
    _entry_catalog,
)


def _domains(axes: list[dict]) -> list[list[dict]]:
    result = []
    current = []
    seen = set()
    for axis in axes:
        tag = axis["binding_tag"]
        if tag in seen:
            result.append(current)
            current = []
            seen = set()
        current.append(axis)
        seen.add(tag)
    if current:
        result.append(current)
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--tileops-revision", required=True)
    parser.add_argument("--entry-provider-catalog", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--accept", action="store_true")
    parser.add_argument("--reviewer", default="unreviewed")
    arguments = parser.parse_args()
    raw = arguments.capture.read_bytes()
    capture = json.loads(raw)
    entry_catalog = json.loads(
        arguments.entry_provider_catalog.read_text(encoding="utf-8")
    )
    _catalog_digest, catalog_by_class = _entry_catalog(
        entry_catalog, tileops_revision=arguments.tileops_revision
    )
    rows = []
    for profile in capture["profile_observations"]:
        materialization = profile.get("entry_materialization", {})
        launch = materialization.get("tir_launch_evidence", {})
        if launch.get("status") != "complete":
            continue
        axes = launch.get("block_axes")
        if not isinstance(axes, list):
            continue
        domains = _domains(axes)
        if len(domains) <= 1:
            continue
        specialization = profile.get(
            "entry_specialization", profile.get("kernel_config", {})
        )
        attempt = EntryAttemptKey(
            tileops_revision=arguments.tileops_revision,
            entry_surface_id=_catalog_entry_surface_id(
                row=catalog_by_class[profile["kernel_class"]],
                entry_surface=profile.get("entry_surface"),
                specialization=specialization,
            ),
            kernel_class=profile["kernel_class"],
            specialization_digest=content_digest(specialization),
        )
        compiled = CompiledKernelKey(
            entry_attempt=attempt,
            primfunc_symbol=materialization["primfunc_symbol"],
            primfunc_digest=materialization["primfunc_digest"],
        )
        rows.append(
            {
                "kernel_class": profile["kernel_class"],
                "primfunc_digest": materialization["primfunc_digest"],
                "disposition": (
                    "reviewed_multi_unsupported"
                    if arguments.accept
                    else "pending_review"
                ),
                "block_axes": axes,
                "launch_domains": domains,
                "launch_signature_digest": content_digest(
                    {"block_axes": axes, "launch_domains": domains}
                ),
                "compiled_kernel_digest": compiled.digest,
                "rationale": (
                    "preorder block-binding axes split at a repeated binding tag; "
                    "each resulting group is one logical launch domain"
                ),
            }
        )
    payload = {
        "schema_version": "tileops-launch-cardinality-review/v1",
        "tileops_revision": arguments.tileops_revision,
        "projector_id": "tilelang.tirx.repeated-block-binding-domain.v1",
        "source_capture_sha256": sha256(raw).hexdigest(),
        "source_capture_identity_digest": content_digest(
            _capture_identity_evidence(capture)
        ),
        "review_status": "accepted" if arguments.accept else "pending",
        "reviewer": arguments.reviewer,
        "review_date": datetime.now(timezone.utc).date().isoformat(),
        "reviewed_candidates": sorted(rows, key=lambda item: item["kernel_class"]),
    }
    arguments.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        json.dumps({"candidate_count": len(rows), "status": payload["review_status"]})
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
