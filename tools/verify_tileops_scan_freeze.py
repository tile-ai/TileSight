"""Capture or verify that production adapter sources stay frozen during a scan."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def _snapshot(root: Path) -> dict[str, object]:
    source = root / "src" / "tilesight_for_tilelang"
    files = {}
    for path in sorted(source.rglob("*.py")):
        relative = str(path.relative_to(root)).replace("\\", "/")
        files[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    canonical = json.dumps(files, sort_keys=True, separators=(",", ":")).encode()
    return {
        "schema_version": "tileops-scan-production-freeze/v1",
        "frozen_scope": "src/tilesight_for_tilelang/**/*.py",
        "file_count": len(files),
        "aggregate_sha256": hashlib.sha256(canonical).hexdigest(),
        "files": files,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--capture", action="store_true")
    arguments = parser.parse_args()
    observed = _snapshot(arguments.repo_root.resolve())
    if arguments.capture:
        arguments.manifest.parent.mkdir(parents=True, exist_ok=True)
        arguments.manifest.write_text(
            json.dumps(observed, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(observed["aggregate_sha256"])
        return 0
    expected = json.loads(arguments.manifest.read_text(encoding="utf-8"))
    if expected != observed:
        expected_files = expected.get("files", {})
        observed_files = observed["files"]
        changed = sorted(
            key
            for key in set(expected_files) | set(observed_files)
            if expected_files.get(key) != observed_files.get(key)
        )
        print(json.dumps({"frozen": False, "changed": changed}, indent=2))
        return 1
    print(json.dumps({"frozen": True, "aggregate_sha256": observed["aggregate_sha256"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
