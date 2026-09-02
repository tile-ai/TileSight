"""Build or verify the frozen TileOps latency Stage-0 baseline manifest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tilesight_for_tilelang.contracts import byte_digest, content_digest
from tilesight_for_tilelang.coverage_contracts import stage0_baseline_from_payload
from tilesight_for_tilelang.coverage_stage0 import build_stage0_baseline


def _load(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"{path}: JSON root must be an object")
    return value


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument(
        "--capture-label",
        default="external://tileops-stage0/fresh-capture-primary.json",
        help="stable provenance label; never serialize a workstation path",
    )
    parser.add_argument("--repeat-capture", type=Path)
    parser.add_argument(
        "--repeat-capture-label",
        default="external://tileops-stage0/fresh-capture-repeat.json",
    )
    parser.add_argument("--numeric-summary", type=Path, required=True)
    parser.add_argument("--calibration-summary", type=Path, required=True)
    parser.add_argument("--launch-review", type=Path, required=True)
    parser.add_argument("--environment-manifest", type=Path, required=True)
    parser.add_argument("--generator-manifest", type=Path, required=True)
    parser.add_argument("--entry-provider-catalog", type=Path, required=True)
    parser.add_argument("--tileops-revision", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify", action="store_true")
    arguments = parser.parse_args()

    capture = _load(arguments.capture)
    numeric_summary = _load(arguments.numeric_summary)
    calibration_summary = _load(arguments.calibration_summary)
    launch_review = _load(arguments.launch_review)
    environment_manifest = _load(arguments.environment_manifest)
    generator_manifest = _load(arguments.generator_manifest)
    repo_root = Path(__file__).resolve().parents[1]
    for relative_path, expected_digest in environment_manifest.get(
        "source_file_digests", ()
    ):
        observed_digest = byte_digest((repo_root / relative_path).read_bytes())
        if observed_digest != expected_digest:
            raise ValueError(f"Stage-0 capture source drifted: {relative_path}")
    for relative_path, expected_digest in generator_manifest.get(
        "source_file_digests", ()
    ):
        observed_digest = byte_digest((repo_root / relative_path).read_bytes())
        if observed_digest != expected_digest:
            raise ValueError(f"Stage-0 generator source drifted: {relative_path}")
    entry_provider_catalog = _load(arguments.entry_provider_catalog)
    baseline = build_stage0_baseline(
        capture=capture,
        numeric_summary=numeric_summary,
        calibration_summary=calibration_summary,
        launch_review=launch_review,
        environment_manifest=environment_manifest,
        generator_manifest=generator_manifest,
        entry_provider_catalog=entry_provider_catalog,
        tileops_revision=arguments.tileops_revision,
    )
    payload = baseline.to_payload()
    repeat_artifact = None
    if arguments.repeat_capture is not None:
        repeat_capture = _load(arguments.repeat_capture)
        repeat_payload = build_stage0_baseline(
            capture=repeat_capture,
            numeric_summary=numeric_summary,
            calibration_summary=calibration_summary,
            launch_review=launch_review,
            environment_manifest=environment_manifest,
            generator_manifest=generator_manifest,
            entry_provider_catalog=entry_provider_catalog,
            tileops_revision=arguments.tileops_revision,
        ).to_payload()
        if repeat_payload != payload:
            raise ValueError(
                "fresh Stage-0 captures do not produce the same canonical baseline"
            )
        repeat_artifact = {
            "label": arguments.repeat_capture_label,
            "byte_digest": byte_digest(arguments.repeat_capture.read_bytes()),
            "identity_projection_digest": repeat_payload["source_manifest_digests"][0],
        }
    captures = [
        {
            "label": arguments.capture_label,
            "byte_digest": byte_digest(arguments.capture.read_bytes()),
            "identity_projection_digest": payload["source_manifest_digests"][0],
        }
    ]
    if repeat_artifact is not None:
        captures.append(repeat_artifact)
    envelope = {
        "schema_version": "tileops-latency-stage0-baseline-envelope/v2",
        "payload_digest": content_digest(payload),
        "source_artifacts": {"fresh_captures": captures},
        "payload": payload,
    }
    rendered = json.dumps(envelope, indent=2, sort_keys=True) + "\n"
    if arguments.verify:
        current = _load(arguments.output)
        if current != envelope:
            print(
                json.dumps(
                    {
                        "status": "failed",
                        "reason": "Stage-0 baseline drifted",
                        "expected_payload_digest": current.get("payload_digest"),
                        "observed_payload_digest": envelope["payload_digest"],
                    },
                    indent=2,
                )
            )
            return 1
    else:
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(rendered, encoding="utf-8")
    decoded = stage0_baseline_from_payload(payload)
    print(
        json.dumps(
            {
                "status": "complete",
                "payload_digest": decoded.payload_digest,
                "counts": payload["counts"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
