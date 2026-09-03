"""Build the frozen scale inventory from compile-only residency evidence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from tileops_cupti_validation import file_sha256
from tileops_scale_acceptance import build_frozen_inventory


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"JSON root must be an object: {path}")
    return value


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe-evidence", type=Path, required=True)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--tileops-revision", required=True)
    parser.add_argument("--adapter-revision", required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    probes = _read(arguments.probe_evidence)
    if probes.get("complete") is not True:
        raise ValueError("residency probe set is incomplete")
    inventory = build_frozen_inventory(
        probe_evidence=probes["probes"],
        source_provenance={
            "adapter_revision": arguments.adapter_revision,
            "tileops_revision": arguments.tileops_revision,
            "fixture_sha256": file_sha256(arguments.fixture),
            "probe_evidence_sha256": file_sha256(arguments.probe_evidence),
            "probe_evidence_digest": probes.get("evidence_set_digest"),
        },
    )
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(inventory, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
