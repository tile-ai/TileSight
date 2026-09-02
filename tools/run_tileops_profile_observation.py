"""Run one official pytest case per observed TileOps kernel class."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import pytest


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reconciliation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--mode",
        choices=("ir-only", "numeric"),
        default="ir-only",
    )
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--include-access-audit", action="store_true")
    parser.add_argument(
        "--stage0",
        action="store_true",
        help="capture materialization, semantic universes, and launch evidence",
    )
    parser.add_argument(
        "--stage0-environment-manifest",
        type=Path,
        help="required in Stage-0 mode; binds the capture to a versioned environment",
    )
    arguments = parser.parse_args()
    payload = json.loads(arguments.reconciliation.read_text(encoding="utf-8"))
    os.environ["TILESIGHT_TILEOPS_CAPTURE"] = str(arguments.output.resolve())
    os.environ["TILESIGHT_TILEOPS_PROFILE_MODE"] = arguments.mode
    os.environ["TILESIGHT_TILEOPS_DEVICE"] = str(arguments.device)
    if arguments.include_access_audit:
        os.environ["TILESIGHT_TILEOPS_INCLUDE_ACCESS_AUDIT"] = "1"
    if arguments.stage0:
        if arguments.stage0_environment_manifest is None:
            parser.error("--stage0 requires --stage0-environment-manifest")
        environment = json.loads(
            arguments.stage0_environment_manifest.read_text(encoding="utf-8")
        )
        from tilesight_for_tilelang.contracts import content_digest

        os.environ["TILESIGHT_TILEOPS_STAGE0_ENVIRONMENT_DIGEST"] = content_digest(
            environment
        )
        os.environ["TILESIGHT_TILEOPS_STAGE0"] = "1"
    node_ids = list(payload["representative_test_ids"])
    return int(
        pytest.main(
            [
                "-p",
                "tileops_scan_pytest_plugin",
                "-q",
                "--disable-warnings",
                *node_ids,
            ]
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
