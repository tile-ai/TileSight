#!/usr/bin/env python3
"""Run the exact Stage-F pending tests without executing their kernels."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import pytest

from tilesight_for_tilelang.contracts import content_digest


def main() -> int:
    if os.environ.get("PYTHONHASHSEED") != "0":
        raise RuntimeError(
            "Stage-F capture requires PYTHONHASHSEED=0 before interpreter startup"
        )
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage0-baseline", type=Path, required=True)
    parser.add_argument("--stage0-capture", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()

    envelope = json.loads(arguments.stage0_baseline.read_text(encoding="utf-8"))
    payload = envelope.get("payload")
    if not isinstance(payload, dict) or envelope.get(
        "payload_digest"
    ) != content_digest(payload):
        raise ValueError("Stage-F input baseline is invalid")
    failures = payload.get("adapter_hard_failures")
    if not isinstance(failures, list) or len(failures) != 13:
        raise ValueError("Stage-F input baseline lacks its 13 pending failures")
    pending = {item["attempt"]["kernel_class"] for item in failures}

    capture = json.loads(arguments.stage0_capture.read_text(encoding="utf-8"))
    rows = capture.get("records")
    if not isinstance(rows, list):
        raise TypeError("Stage-0 source capture has no test records")
    test_by_class = {}
    for row in rows:
        selected = row.get("selected_kernel", {})
        kernel_class = selected.get("kernel_class")
        if kernel_class not in pending:
            continue
        if kernel_class in test_by_class:
            raise ValueError(f"Stage-F class has multiple source tests: {kernel_class}")
        test_by_class[kernel_class] = row["test_id"]
    if set(test_by_class) != pending:
        raise ValueError("Stage-F source tests do not cover the pending denominator")

    os.environ["TILESIGHT_TILEOPS_STAGEF_BASELINE"] = str(
        arguments.stage0_baseline.resolve()
    )
    os.environ["TILESIGHT_TILEOPS_STAGEF_SOURCE_CAPTURE"] = str(
        arguments.stage0_capture.resolve()
    )
    os.environ["TILESIGHT_TILEOPS_STAGEF_CAPTURE"] = str(arguments.output.resolve())
    return int(
        pytest.main(
            [
                "-p",
                "tileops_stagef_pytest_plugin",
                "-q",
                "--disable-warnings",
                *[test_by_class[item] for item in sorted(test_by_class)],
            ]
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
