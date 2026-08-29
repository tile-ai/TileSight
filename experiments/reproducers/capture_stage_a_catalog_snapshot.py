#!/usr/bin/env python3
"""Write the deterministic, non-final Stage-A catalog baseline snapshot."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from tilesight_for_tilelang.catalog import (
    build_stage_a_catalog,
    validate_stage_a_baseline,
)
from tilesight_for_tilelang.serialization import dump


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    registry = build_stage_a_catalog()
    validate_stage_a_baseline(registry).require_valid()
    dump(
        {
            "catalog_schema_version": registry.snapshot_payload()[
                "catalog_schema_version"
            ],
            "snapshot_digest": f"sha256:{registry.snapshot_digest}",
            "payload": registry.snapshot_payload(),
        },
        args.output,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
