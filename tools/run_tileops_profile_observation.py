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
    arguments = parser.parse_args()
    payload = json.loads(arguments.reconciliation.read_text(encoding="utf-8"))
    os.environ["TILESIGHT_TILEOPS_CAPTURE"] = str(arguments.output.resolve())
    os.environ["TILESIGHT_TILEOPS_PROFILE_MODE"] = arguments.mode
    os.environ["TILESIGHT_TILEOPS_DEVICE"] = str(arguments.device)
    if arguments.include_access_audit:
        os.environ["TILESIGHT_TILEOPS_INCLUDE_ACCESS_AUDIT"] = "1"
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
