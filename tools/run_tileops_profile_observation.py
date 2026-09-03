"""Run one official pytest case per observed TileOps kernel class."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _validate_stage5_environment(
    environment: object,
    *,
    reconciliation_path: Path,
    reconciliation: dict[str, object],
    timeout_seconds: float | None,
) -> dict[str, object]:
    if not isinstance(environment, dict):
        raise TypeError("Stage-5 environment manifest must be an object")
    required = {
        "schema_version",
        "adapter_revision",
        "adapter_source_digest",
        "scanner_source_digest",
        "tileops_revision",
        "tilesight_source_revision",
        "tilesight_source_digest",
        "calibration_profile_id",
        "calibration_profile_digest",
        "reconciliation_sha256",
        "historical_latency_manifest_sha256",
        "gpu",
        "per_test_timeout_seconds",
        "compiler_cache_policy",
    }
    if set(environment) != required:
        raise ValueError("Stage-5 environment manifest field inventory drifted")
    if environment["schema_version"] != "tileops-cache-stage5-environment/v2":
        raise ValueError("Stage-5 environment schema is unsupported")
    for name in (
        "adapter_revision",
        "adapter_source_digest",
        "scanner_source_digest",
        "tileops_revision",
        "tilesight_source_digest",
        "calibration_profile_digest",
        "reconciliation_sha256",
        "historical_latency_manifest_sha256",
    ):
        value = environment[name]
        if not isinstance(value, str):
            raise TypeError(f"Stage-5 environment {name} is invalid")
        if name.endswith("revision") and len(value) != 40:
            raise ValueError(f"Stage-5 environment {name} is invalid")
        if name.endswith(("sha256", "digest")) and len(value) != 64:
            raise ValueError(f"Stage-5 environment {name} is invalid")
    tilesight_revision = environment["tilesight_source_revision"]
    if tilesight_revision is not None and (
        not isinstance(tilesight_revision, str) or len(tilesight_revision) != 40
    ):
        raise ValueError("Stage-5 TileSight source revision is invalid")
    if environment["tileops_revision"] != reconciliation.get("tileops_revision"):
        raise ValueError("Stage-5 environment TileOps revision drifted")
    if environment["reconciliation_sha256"] != _sha256(reconciliation_path):
        raise ValueError("Stage-5 environment reconciliation digest drifted")
    if timeout_seconds is None or environment["per_test_timeout_seconds"] != float(
        timeout_seconds
    ):
        raise ValueError("Stage-5 environment timeout policy drifted")
    gpu = environment["gpu"]
    if not isinstance(gpu, dict) or set(gpu) != {
        "device_index",
        "name",
        "sm_clock_mhz",
        "memory_clock_mhz",
        "clock_lock_state",
    }:
        raise ValueError("Stage-5 environment GPU identity is invalid")
    if gpu["clock_lock_state"] != "locked":
        raise ValueError("Stage-5 scan requires a locked GPU environment")
    query = subprocess.run(
        [
            "nvidia-smi",
            f"--id={gpu['device_index']}",
            "--query-gpu=name,clocks.current.sm,clocks.current.memory",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    parts = [item.strip() for item in query.split(",")]
    if len(parts) != 3:
        raise ValueError("Stage-5 GPU identity query is malformed")
    actual_gpu = (parts[0], int(parts[1]), int(parts[2]))
    expected_gpu = (
        gpu["name"],
        gpu["sm_clock_mhz"],
        gpu["memory_clock_mhz"],
    )
    if actual_gpu != expected_gpu:
        raise ValueError(
            f"Stage-5 GPU identity/clock drifted: {actual_gpu!r} != {expected_gpu!r}"
        )
    if (
        not isinstance(environment["calibration_profile_id"], str)
        or not environment["calibration_profile_id"]
    ):
        raise ValueError("Stage-5 calibration profile identity is invalid")
    expected_cache_policy = {
        "tilelang_disable_cache": "0",
        "cache_dir_scope": "per_worker_initial_empty",
        "tmp_dir_scope": "per_worker_initial_empty",
        "reuse_scope": "within_worker_only",
        "adapter_cache_dir": None,
    }
    if environment["compiler_cache_policy"] != expected_cache_policy:
        raise ValueError("Stage-5 compiler-cache policy drifted")
    cache_dir = os.environ.get("TILELANG_CACHE_DIR")
    temporary_dir = os.environ.get("TILELANG_TMP_DIR")
    if (
        os.environ.get("TILELANG_DISABLE_CACHE") != "0"
        or os.environ.get("TILESIGHT_STAGE5_CACHE_INITIAL_EMPTY") != "1"
        or not cache_dir
        or not temporary_dir
    ):
        raise ValueError("Stage-5 worker cache environment is not isolated")
    for label, raw_path in (
        ("cache", cache_dir),
        ("temporary", temporary_dir),
    ):
        path = Path(raw_path)
        if not path.is_dir() or any(path.iterdir()):
            raise ValueError(f"Stage-5 TileLang {label} directory is not initially empty")
    return environment


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reconciliation", type=Path, required=True)
    parser.add_argument("--tileops-root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--mode",
        choices=("ir-only", "numeric"),
        default="ir-only",
    )
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--include-access-audit", action="store_true")
    parser.add_argument(
        "--per-test-timeout-seconds",
        type=float,
        help="isolate pathological scan subjects with a typed scan deadline",
    )
    parser.add_argument(
        "--stage5-environment-manifest",
        type=Path,
        help="enable the fail-closed Stage-5 cache scan contract",
    )
    parser.add_argument(
        "--stage5-cache-scan",
        action="store_true",
        help="run the formal Stage-5 full-repository cache scan",
    )
    parser.add_argument(
        "--kernel-class",
        action="append",
        default=[],
        help="select a Stage-5 replay subset by exact reconciled kernel class",
    )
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
    if arguments.tileops_root is not None:
        tileops_root = arguments.tileops_root.resolve()
        if not tileops_root.is_dir():
            parser.error("--tileops-root must be an existing directory")
        source_root = tileops_root / "src"
        if not (source_root / "tileops").is_dir():
            parser.error("--tileops-root does not contain src/tileops")
        sys.path.insert(0, str(source_root))
        os.environ["TILESIGHT_TILEOPS_SOURCE_ROOT"] = str(source_root)
        os.chdir(tileops_root)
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
    if arguments.stage5_cache_scan:
        if arguments.mode != "numeric":
            parser.error("--stage5-cache-scan requires --mode numeric")
        if arguments.stage5_environment_manifest is None:
            parser.error("--stage5-cache-scan requires --stage5-environment-manifest")
        if arguments.per_test_timeout_seconds is None:
            parser.error("--stage5-cache-scan requires --per-test-timeout-seconds")
        for path in (
            arguments.output,
            Path(f"{arguments.output}.checkpoint.jsonl"),
            Path(f"{arguments.output}.requests"),
        ):
            if path.exists():
                parser.error(f"Stage-5 output must be fresh: {path}")
        environment = _validate_stage5_environment(
            json.loads(
                arguments.stage5_environment_manifest.read_text(encoding="utf-8")
            ),
            reconciliation_path=arguments.reconciliation,
            reconciliation=payload,
            timeout_seconds=arguments.per_test_timeout_seconds,
        )
        from tilesight_for_tilelang.contracts import content_digest

        os.environ["TILESIGHT_TILEOPS_STAGE5_ENVIRONMENT_DIGEST"] = content_digest(
            environment
        )
        expected_tests = {
            row["kernel_class"]: row["representative"]["test_id"]
            for row in payload["rows"]
            if isinstance(row, dict) and isinstance(row.get("representative"), dict)
        }
        if sorted(expected_tests.values()) != sorted(payload["representative_test_ids"]):
            parser.error("Stage-5 reconciliation representative mapping drifted")
        requested_classes = set(arguments.kernel_class)
        if requested_classes:
            unknown = requested_classes - set(expected_tests)
            if unknown:
                parser.error(f"unknown Stage-5 kernel classes: {sorted(unknown)!r}")
            expected_tests = {
                kernel_class: test_id
                for kernel_class, test_id in expected_tests.items()
                if kernel_class in requested_classes
            }
        os.environ["TILESIGHT_TILEOPS_STAGE5_EXPECTED_COUNT"] = str(
            len(expected_tests)
        )
        os.environ["TILESIGHT_TILEOPS_STAGE5_RECONCILIATION_COUNT"] = str(
            len(payload["representative_test_ids"])
        )
        os.environ["TILESIGHT_TILEOPS_STAGE5_EXPECTED_TESTS"] = json.dumps(
            expected_tests, sort_keys=True, separators=(",", ":")
        )
        os.environ["TILESIGHT_TILEOPS_STAGE5"] = "1"
    elif arguments.stage5_environment_manifest is not None:
        parser.error(
            "--stage5-environment-manifest is valid only with --stage5-cache-scan"
        )
    if arguments.kernel_class and not arguments.stage5_cache_scan:
        parser.error("--kernel-class is valid only with --stage5-cache-scan")
    if arguments.stage5_cache_scan:
        node_ids = list(
            json.loads(
                os.environ["TILESIGHT_TILEOPS_STAGE5_EXPECTED_TESTS"]
            ).values()
        )
    else:
        node_ids = list(payload["representative_test_ids"])
    if arguments.per_test_timeout_seconds is not None:
        if arguments.per_test_timeout_seconds <= 0:
            parser.error("--per-test-timeout-seconds must be positive")
        os.environ["TILESIGHT_TILEOPS_PROFILE_TIMEOUT_SECONDS"] = str(
            arguments.per_test_timeout_seconds
        )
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
