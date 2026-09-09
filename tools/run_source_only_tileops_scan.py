"""Launch one temporary read-only source-DAG TileOps census shard."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


def _source_tree_identity(root: Path) -> dict[str, object]:
    files = sorted(root.rglob("*.py"))
    digest = hashlib.sha256()
    for path in files:
        relative = path.relative_to(root).as_posix()
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return {
        "root": str(root.resolve()),
        "python_file_count": len(files),
        "sha256": digest.hexdigest(),
    }


def _git_identity(root: Path, expected_revision: str) -> dict[str, object]:
    def git(*arguments: str) -> str:
        return subprocess.run(
            ["git", "-C", str(root), *arguments],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    revision = git("rev-parse", "HEAD")
    if revision != expected_revision:
        raise ValueError(
            f"checkout revision mismatch for {root}: {revision} != {expected_revision}"
        )
    tracked_status = git("status", "--porcelain", "--untracked-files=no")
    if tracked_status:
        raise ValueError(f"checkout has tracked modifications: {root}")
    return {
        "root": str(root.resolve()),
        "revision": revision,
        "tracked_clean": True,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reconciliation", type=Path, required=True)
    parser.add_argument("--tileops-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--shard-count", type=int, required=True)
    parser.add_argument("--timeout-seconds", type=float, default=900.0)
    parser.add_argument("--tilesight-revision", required=True)
    parser.add_argument(
        "--rescan-problems-from",
        type=Path,
        nargs="*",
        default=(),
        help="rescan native failures and semantic-partial records from prior shards",
    )
    arguments = parser.parse_args()
    if not 0 <= arguments.shard_index < arguments.shard_count:
        parser.error("invalid shard index/count")
    payload = json.loads(arguments.reconciliation.read_text(encoding="utf-8"))
    expected_tileops_revision = str(payload["tileops_revision"])
    node_ids = sorted(payload["representative_test_ids"])
    if arguments.rescan_problems_from:
        selected_classes = set()
        for path in arguments.rescan_problems_from:
            prior = json.loads(path.read_text(encoding="utf-8"))
            for item in prior["profile_observations"]:
                if item.get("disposition") in {
                    "latency_unsupported",
                    "probe_exception",
                } or item.get("cost_probe_status") == "unsupported" or "semantic_facts_partial" in item.get(
                    "source_blocking_reasons", ()
                ):
                    selected_classes.add(item["kernel_class"])
        by_class = {
            row["kernel_class"]: row["representative"]["test_id"]
            for row in payload["rows"]
            if isinstance(row.get("representative"), dict)
        }
        node_ids = sorted(by_class[item] for item in selected_classes)
    selected = node_ids[arguments.shard_index :: arguments.shard_count]
    source_root = arguments.tileops_root.resolve() / "src"
    adapter_source_root = Path(__file__).resolve().parents[1] / "src"
    sys.path.insert(0, str(adapter_source_root))
    sys.path.insert(0, str(source_root))
    adapter = importlib.import_module("tilesight_for_tilelang")
    adapter_import_path = Path(adapter.__file__).resolve()
    if adapter_source_root.resolve() not in adapter_import_path.parents:
        raise ValueError(
            "scanner imported tilesight_for_tilelang outside its source checkout: "
            f"{adapter_import_path}"
        )
    tilesight_root_raw = os.environ.get("TILESIGHT_SOURCE_ROOT")
    if not tilesight_root_raw:
        raise ValueError("TILESIGHT_SOURCE_ROOT is required for source-only scan")
    tilesight_root = Path(tilesight_root_raw).resolve()
    source_identity = {
        "adapter": {
            **_source_tree_identity(adapter_source_root / "tilesight_for_tilelang"),
            "import_path": str(adapter_import_path),
        },
        "tileops": _git_identity(
            arguments.tileops_root.resolve(), expected_tileops_revision
        ),
        "tilesight": _git_identity(
            tilesight_root, arguments.tilesight_revision
        ),
    }
    os.environ["TILESIGHT_SOURCE_SCAN_IDENTITY_JSON"] = json.dumps(
        source_identity, sort_keys=True
    )
    os.environ["TILESIGHT_TILEOPS_SOURCE_ROOT"] = str(source_root)
    os.environ["TILESIGHT_TILEOPS_CAPTURE"] = str(arguments.output.resolve())
    os.environ["TILESIGHT_TILEOPS_PROFILE_MODE"] = "ir-only"
    os.environ["TILESIGHT_TILEOPS_PROFILE_TIMEOUT_SECONDS"] = str(
        arguments.timeout_seconds
    )
    os.chdir(arguments.tileops_root)
    return int(
        pytest.main(
            [
                "-p",
                "tileops_scan_pytest_plugin",
                "-p",
                "source_only_tileops_plugin",
                "-q",
                "--disable-warnings",
                *selected,
            ]
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
