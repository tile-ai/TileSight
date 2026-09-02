"""Run the frozen Stage-B full-semantic TileOps capture."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--stage0-baseline", type=Path, required=True)
    parser.add_argument("--stagef-delta", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    if os.environ.get("PYTHONHASHSEED") != "0":
        parser.error("Stage-B capture requires PYTHONHASHSEED=0 before startup")
    selection = json.loads(arguments.selection.read_text(encoding="utf-8"))
    records = selection.get("records")
    if not isinstance(records, list) or not records:
        parser.error("Stage-B selection has no records")
    node_ids = [item["test_id"] for item in records]
    if len(node_ids) != len(set(node_ids)):
        parser.error("Stage-B selection repeats a pytest node ID")
    os.environ["TILESIGHT_TILEOPS_STAGEB_SELECTION"] = str(
        arguments.selection.resolve()
    )
    os.environ["TILESIGHT_TILEOPS_STAGEB_STAGE0"] = str(
        arguments.stage0_baseline.resolve()
    )
    os.environ["TILESIGHT_TILEOPS_STAGEB_STAGEF"] = str(
        arguments.stagef_delta.resolve()
    )
    os.environ["TILESIGHT_TILEOPS_STAGEB_CAPTURE"] = str(arguments.output.resolve())
    import pytest

    return int(
        pytest.main(
            [
                "-p",
                "tileops_stageb_pytest_plugin",
                "-q",
                "--disable-warnings",
                *node_ids,
            ]
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
