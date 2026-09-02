#!/usr/bin/env python3
"""Build or verify the Stage-A capability/result-consistency baseline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from tilesight_for_tilelang.contracts import byte_digest, content_digest
from tilesight_for_tilelang.coverage_contracts import stage0_baseline_from_payload
from tilesight_for_tilelang.coverage_stagea import (
    POINTWISE_DIAGNOSTIC,
    STAGEA_BASELINE_SCHEMA_VERSION,
    build_stagea_capability_baseline,
)

GENERATOR_SOURCES = (
    "src/tilesight_for_tilelang/lowering/capability.py",
    "src/tilesight_for_tilelang/lowering/codec.py",
    "src/tilesight_for_tilelang/lowering/results.py",
    "src/tilesight_for_tilelang/lowering/assembler.py",
    "src/tilesight_for_tilelang/coverage_stagea.py",
    "tools/build_tileops_latency_stagea_capability.py",
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage0-baseline", type=Path, required=True)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--repeat-capture", type=Path, required=True)
    parser.add_argument("--calibration-summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify", action="store_true")
    return parser


def _json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if type(value) is not dict:
        raise TypeError(f"{path} must contain one JSON object")
    return value


def _generator_sources(repo_root: Path) -> tuple[tuple[str, str], ...]:
    result = []
    for relative in GENERATOR_SOURCES:
        path = repo_root / relative
        result.append((relative, byte_digest(path.read_bytes())))
    return tuple(result)


def main() -> int:
    arguments = _parser().parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    stage0_envelope = _json(arguments.stage0_baseline)
    stage0_payload = stage0_envelope.get("payload")
    if type(stage0_payload) is not dict:
        raise TypeError("Stage-0 baseline envelope lacks its payload")
    stage0_digest = content_digest(stage0_payload)
    if stage0_envelope.get("payload_digest") != stage0_digest:
        raise ValueError("Stage-0 baseline payload digest is stale")
    stage0 = stage0_baseline_from_payload(stage0_payload)
    primary_bytes = arguments.capture.read_bytes()
    repeat_bytes = arguments.repeat_capture.read_bytes()
    calibration = _json(arguments.calibration_summary)
    conflict = calibration.get("cost_closed_result_contract_failure")
    if not isinstance(conflict, dict):
        raise TypeError("calibration summary lacks its result-conflict group")
    if conflict.get("retained_error_diagnostic") != POINTWISE_DIAGNOSTIC:
        raise ValueError("calibration summary changed the retained raw diagnostic")
    classes = conflict.get("kernel_classes")
    if not isinstance(classes, list) or any(type(item) is not str for item in classes):
        raise TypeError("calibration result-conflict class inventory is invalid")
    baseline = build_stagea_capability_baseline(
        stage0=stage0,
        stage0_payload_digest=stage0_digest,
        primary_capture=json.loads(primary_bytes),
        repeat_capture=json.loads(repeat_bytes),
        primary_capture_byte_digest=byte_digest(primary_bytes),
        repeat_capture_byte_digest=byte_digest(repeat_bytes),
        conflict_classes=tuple(classes),
        generator_source_digests=_generator_sources(repo_root),
    )
    payload = baseline.to_payload()
    envelope = {
        "schema_version": STAGEA_BASELINE_SCHEMA_VERSION,
        "payload": payload,
        "payload_digest": content_digest(payload),
        "source_artifacts": {
            "stage0_baseline": arguments.stage0_baseline.as_posix(),
            "primary_capture": "external://tileops-stage0/fresh-capture-primary.json",
            "repeat_capture": "external://tileops-stage0/fresh-capture-repeat.json",
            "calibration_summary": arguments.calibration_summary.as_posix(),
        },
    }
    if arguments.verify:
        observed = _json(arguments.output)
        canonical_envelope = json.loads(
            json.dumps(envelope, ensure_ascii=False, sort_keys=True)
        )
        if observed != canonical_envelope:
            raise ValueError(
                "Stage-A capability baseline differs from the frozen output: "
                f"observed_payload={observed.get('payload_digest')}, "
                f"expected_payload={canonical_envelope.get('payload_digest')}, "
                f"observed_generators={observed.get('payload', {}).get('generator_source_digests')}, "
                f"expected_generators={canonical_envelope.get('payload', {}).get('generator_source_digests')}"
            )
    else:
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(
            json.dumps(envelope, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    print(
        json.dumps(
            {
                "status": "complete",
                "payload_digest": envelope["payload_digest"],
                "counts": payload["counts"],
            },
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
