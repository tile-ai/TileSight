"""Run one official pytest dispatch case per Stage-7 observed kernel class."""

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
    parser.add_argument("--tileops-revision", required=True)
    arguments = parser.parse_args()
    payload = json.loads(arguments.reconciliation.read_text(encoding="utf-8"))
    os.environ["TILESIGHT_TILEOPS_ENTRY_CAPTURE"] = str(arguments.output.resolve())
    os.environ["TILESIGHT_TILEOPS_REVISION"] = arguments.tileops_revision
    node_ids = list(payload["representative_test_ids"])
    return int(
        pytest.main(
            [
                "-p",
                "tileops_entry_provider_pytest_plugin",
                "-q",
                "--disable-warnings",
                *node_ids,
            ]
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
