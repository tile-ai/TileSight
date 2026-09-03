"""Build the frozen environment identity for a formal Stage-5 cache scan."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path


def _file_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tree_digest(root: Path) -> str:
    if not root.is_dir():
        raise ValueError(f"source tree does not exist: {root}")
    digest = hashlib.sha256()
    files = sorted(
        path
        for path in root.rglob("*")
        if path.is_file()
        and ".git" not in path.parts
        and "__pycache__" not in path.parts
        and path.suffix not in {".pyc", ".pyo"}
    )
    if not files:
        raise ValueError(f"source tree is empty: {root}")
    for path in files:
        relative = path.relative_to(root).as_posix().encode()
        payload = path.read_bytes()
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        digest.update(len(payload).to_bytes(8, "big"))
        digest.update(payload)
    return digest.hexdigest()


def _git_revision(root: Path, *, required: bool) -> str | None:
    result = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        if required:
            raise ValueError(f"no Git revision is available for {root}")
        return None
    revision = result.stdout.strip()
    if len(revision) != 40:
        raise ValueError(f"invalid Git revision for {root}")
    return revision


def _gpu(device: int) -> dict[str, object]:
    query = subprocess.run(
        [
            "nvidia-smi",
            f"--id={device}",
            "--query-gpu=name,clocks.current.sm,clocks.current.memory",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    parts = [item.strip() for item in query.split(",")]
    if len(parts) != 3:
        raise ValueError("GPU identity query is malformed")
    return {
        "device_index": device,
        "name": parts[0],
        "sm_clock_mhz": int(parts[1]),
        "memory_clock_mhz": int(parts[2]),
        "clock_lock_state": "locked",
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter-root", type=Path, required=True)
    parser.add_argument(
        "--adapter-revision",
        help="required when the transferred adapter source has no .git directory",
    )
    parser.add_argument("--tileops-root", type=Path, required=True)
    parser.add_argument(
        "--tileops-revision",
        help="required when the transferred TileOps source has no .git directory",
    )
    parser.add_argument("--tilesight-root", type=Path, required=True)
    parser.add_argument("--reconciliation", type=Path, required=True)
    parser.add_argument("--historical-latency-manifest", type=Path, required=True)
    parser.add_argument("--calibration-profile-dir", type=Path, required=True)
    parser.add_argument("--calibration-profile-id", required=True)
    parser.add_argument("--per-test-timeout-seconds", type=float, required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    if arguments.per_test_timeout_seconds <= 0:
        parser.error("--per-test-timeout-seconds must be positive")

    scanner_paths = (
        arguments.adapter_root
        / "tools"
        / "build_tileops_cache_stage5_environment.py",
        arguments.adapter_root / "tools" / "run_tileops_cache_stage5_shards.py",
        arguments.adapter_root / "tools" / "run_tileops_profile_observation.py",
        arguments.adapter_root / "tools" / "tileops_scan_pytest_plugin.py",
        arguments.adapter_root / "tools" / "summarize_tileops_cache_stage5.py",
    )
    scanner_digest = hashlib.sha256()
    for path in scanner_paths:
        scanner_digest.update(path.name.encode())
        scanner_digest.update(path.read_bytes())

    payload = {
        "schema_version": "tileops-cache-stage5-environment/v2",
        "adapter_revision": (
            arguments.adapter_revision
            or _git_revision(arguments.adapter_root, required=True)
        ),
        "adapter_source_digest": _tree_digest(
            arguments.adapter_root / "src" / "tilesight_for_tilelang"
        ),
        "scanner_source_digest": scanner_digest.hexdigest(),
        "tileops_revision": (
            arguments.tileops_revision
            or _git_revision(arguments.tileops_root, required=True)
        ),
        "tilesight_source_revision": _git_revision(
            arguments.tilesight_root, required=False
        ),
        "tilesight_source_digest": _tree_digest(arguments.tilesight_root),
        "calibration_profile_id": arguments.calibration_profile_id,
        "calibration_profile_digest": _tree_digest(
            arguments.calibration_profile_dir
        ),
        "reconciliation_sha256": _file_digest(arguments.reconciliation),
        "historical_latency_manifest_sha256": _file_digest(
            arguments.historical_latency_manifest
        ),
        "gpu": _gpu(arguments.device),
        "per_test_timeout_seconds": float(arguments.per_test_timeout_seconds),
        "compiler_cache_policy": {
            "tilelang_disable_cache": "0",
            "cache_dir_scope": "per_worker_initial_empty",
            "tmp_dir_scope": "per_worker_initial_empty",
            "reuse_scope": "within_worker_only",
            "adapter_cache_dir": None,
        },
    }
    reconciliation = json.loads(arguments.reconciliation.read_text(encoding="utf-8"))
    if len(str(payload["adapter_revision"])) != 40:
        raise ValueError("adapter revision must be a 40-character Git identity")
    if payload["tileops_revision"] != reconciliation.get("tileops_revision"):
        raise ValueError("TileOps checkout and reconciliation revisions differ")
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
