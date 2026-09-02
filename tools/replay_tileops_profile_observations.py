"""Replay one pytest node per profiled TileOps kernel class.

This avoids shell/xargs tokenization of parametrized pytest node IDs and makes
calibration-only rescans reuse the exact specialization set from a prior
observation capture.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("capture", type=Path)
    parser.add_argument("--tileops-root", type=Path, required=True)
    parser.add_argument(
        "--request-status",
        help="only replay classes with a prior numeric request of this status",
    )
    arguments = parser.parse_args()

    payload = json.loads(arguments.capture.read_text(encoding="utf-8"))
    node_ids: list[str] = []
    seen: set[str] = set()
    for observation in payload["profile_observations"]:
        if arguments.request_status is not None and not any(
            request.get("overall_status") == arguments.request_status
            for request in observation.get("numeric_requests", ())
        ):
            continue
        node_id = observation["test_id"]
        if node_id not in seen:
            node_ids.append(node_id)
            seen.add(node_id)
    if not node_ids:
        raise ValueError("capture has no profiled TileOps pytest nodes")

    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-p",
            "tileops_scan_pytest_plugin",
            *node_ids,
        ],
        cwd=arguments.tileops_root,
        env=os.environ.copy(),
        check=False,
    )
    raise SystemExit(completed.returncode)


if __name__ == "__main__":
    main()
