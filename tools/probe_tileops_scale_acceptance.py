"""Compile the scale candidates and record occupancy without timing them."""

from __future__ import annotations

import argparse
import base64
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from tileops_cupti_validation import file_sha256, stable_json_digest
from tileops_scale_acceptance import probe_recipes


def _write(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _native_whole_kernel(record: dict[str, Any]) -> dict[str, Any]:
    reports = record.get("model_performance", {}).get("request_reports", [])
    matches = [
        item
        for item in reports
        if isinstance(item, dict)
        and item.get("request_id") == "native.full_kernel"
        and item.get("status") == "complete"
        and isinstance(item.get("whole_kernel"), dict)
    ]
    if len(matches) != 1:
        raise ValueError("probe did not produce exactly one complete native result")
    return matches[0]["whole_kernel"]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter-root", type=Path, required=True)
    parser.add_argument("--tileops-root", type=Path, required=True)
    parser.add_argument("--tilesight-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--case-timeout-seconds", type=float, default=900.0)
    arguments = parser.parse_args()
    if arguments.output_dir.exists():
        parser.error("--output-dir must be fresh")
    arguments.output_dir.mkdir(parents=True)
    fixture = arguments.adapter_root / "experiments" / "tileops_scale_acceptance_fixture.py"
    plugin = arguments.adapter_root / "tools"
    python_paths = [
        arguments.adapter_root / "src",
        plugin,
        arguments.tileops_root / "src",
        arguments.tilesight_root,
    ]
    evidence: list[dict[str, Any]] = []
    for index, recipe in enumerate(probe_recipes()):
        stem = f"{index:02d}-{recipe['declared_workload']}-{recipe['work_tier']}"
        capture = arguments.output_dir / f"{stem}.json"
        stdout = arguments.output_dir / f"{stem}.stdout"
        encoded = base64.b64encode(
            json.dumps(recipe, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).decode("ascii")
        environment = dict(os.environ)
        environment.update(
            {
                "CUDA_VISIBLE_DEVICES": str(arguments.device),
                "PYTHONPATH": os.pathsep.join(str(path) for path in python_paths),
                "TILESIGHT_TILEOPS_CAPTURE": str(capture),
                "TILESIGHT_TILEOPS_PROFILE_MODE": "numeric",
                "TILESIGHT_TILEOPS_DEVICE": "0",
                "TILESIGHT_TILEOPS_SOURCE_ROOT": str(arguments.tileops_root / "src"),
                "TILESIGHT_SCALE_CASE_B64": encoded,
            }
        )
        command = [
            sys.executable,
            "-m",
            "pytest",
            "-p",
            "tileops_scan_pytest_plugin",
            "-q",
            f"{fixture}::test_scale_acceptance_case",
        ]
        completed = subprocess.run(
            command,
            cwd=arguments.tileops_root,
            env=environment,
            check=False,
            capture_output=True,
            text=True,
            timeout=arguments.case_timeout_seconds,
        )
        stdout.write_text(
            completed.stdout + "\n--- stderr ---\n" + completed.stderr,
            encoding="utf-8",
        )
        if completed.returncode != 0 or not capture.is_file():
            raise RuntimeError(f"scale probe failed: {stem}; see {stdout}")
        root = json.loads(capture.read_text(encoding="utf-8"))
        records = root.get("profile_observations")
        if not isinstance(records, list) or len(records) != 1:
            raise ValueError(f"scale probe has an invalid observation count: {stem}")
        record = records[0]
        whole = _native_whole_kernel(record)
        if int(whole["resident_ctas_per_sm"]) <= 0:
            raise ValueError(f"residency probe has no positive occupancy: {stem}")
        facts = {
            "declared_workload": recipe["declared_workload"],
            "work_tier": recipe["work_tier"],
            "fixture_case": recipe,
            "kernel_class": record["kernel_class"],
            "kernel_config": record["kernel_config"],
            "tir_structural_hash": record["tir_structural_hash"],
            "sm_count": int(whole["sm_count"]),
            "resident_ctas_per_sm": int(whole["resident_ctas_per_sm"]),
            "wave_capacity": int(whole["wave_capacity"]),
            "model_active_physical_ctas_for_one_requested_cta": int(
                whole["active_physical_ctas"]
            ),
            "model_physical_programs": int(whole["physical_programs"]),
            "capture_sha256": file_sha256(capture),
        }
        facts["evidence_digest"] = stable_json_digest(facts)
        evidence.append(facts)
        partial = {
            "schema_version": "tileops-scale-residency-probes/v1",
            "complete": False,
            "probe_count": len(evidence),
            "probes": evidence,
        }
        _write(arguments.output_dir / "probe-evidence.partial.json", partial)
    result = {
        "schema_version": "tileops-scale-residency-probes/v1",
        "complete": True,
        "fixture_sha256": file_sha256(fixture),
        "probe_count": len(evidence),
        "probes": evidence,
    }
    result["evidence_set_digest"] = stable_json_digest(result)
    _write(arguments.output_dir / "probe-evidence.json", result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
