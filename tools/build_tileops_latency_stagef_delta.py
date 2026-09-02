#!/usr/bin/env python3
"""Build or verify the typed Stage-F universe delta manifest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tilesight_for_tilelang.contracts import byte_digest, content_digest
from tilesight_for_tilelang.coverage_contracts import stage0_baseline_from_payload
from tilesight_for_tilelang.coverage_stagef import (
    STAGEF_REQUIRED_PRODUCER_PATHS,
    build_stagef_delta,
    stagef_delta_from_payload,
)


def _load(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"{path}: JSON root must be an object")
    return value


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage0-baseline", type=Path, required=True)
    parser.add_argument("--entry-provider-observation", type=Path, required=True)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--repeat-capture", type=Path, required=True)
    parser.add_argument(
        "--capture-label",
        default="external://tileops-stagef/fresh-capture-primary.json",
    )
    parser.add_argument(
        "--repeat-capture-label",
        default="external://tileops-stagef/fresh-capture-repeat.json",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify", action="store_true")
    arguments = parser.parse_args()

    stage0_envelope = _load(arguments.stage0_baseline)
    stage0_payload = stage0_envelope.get("payload")
    if not isinstance(stage0_payload, dict) or stage0_envelope.get(
        "payload_digest"
    ) != content_digest(stage0_payload):
        raise ValueError("Stage-F input Stage-0 envelope is invalid")
    stage0 = stage0_baseline_from_payload(stage0_payload)
    captures = (_load(arguments.capture), _load(arguments.repeat_capture))
    entry_provider_observation = _load(arguments.entry_provider_observation)
    repo_root = Path(__file__).resolve().parents[1]
    source_digests = tuple(
        (relative_path, byte_digest((repo_root / relative_path).read_bytes()))
        for relative_path in sorted(STAGEF_REQUIRED_PRODUCER_PATHS)
    )
    delta = build_stagef_delta(
        stage0=stage0,
        captures=captures,
        entry_provider_observation=entry_provider_observation,
        source_file_digests=source_digests,
    )
    payload = delta.to_payload()
    envelope = {
        "schema_version": "tileops-latency-stagef-delta-envelope/v1",
        "payload_digest": content_digest(payload),
        "source_artifacts": {
            "stage0_baseline": {
                "label": "docs/manifests/tileops-latency-stage0-baseline.json",
                "payload_digest": stage0.payload_digest,
                "byte_digest": byte_digest(arguments.stage0_baseline.read_bytes()),
            },
            "entry_provider_observation": {
                "label": "docs/manifests/tileops-entry-provider-observation-r1.json",
                "content_digest": content_digest(entry_provider_observation),
                "byte_digest": byte_digest(
                    arguments.entry_provider_observation.read_bytes()
                ),
            },
            "fresh_captures": [
                {
                    "label": arguments.capture_label,
                    "byte_digest": byte_digest(arguments.capture.read_bytes()),
                    "identity_projection_digest": delta.capture_identity_projection_digest,
                },
                {
                    "label": arguments.repeat_capture_label,
                    "byte_digest": byte_digest(arguments.repeat_capture.read_bytes()),
                    "identity_projection_digest": delta.capture_identity_projection_digest,
                },
            ],
        },
        "payload": payload,
    }
    rendered = json.dumps(envelope, indent=2, sort_keys=True) + "\n"
    if arguments.verify:
        if _load(arguments.output) != envelope:
            print(
                json.dumps(
                    {
                        "status": "failed",
                        "reason": "Stage-F delta drifted",
                        "expected_payload_digest": _load(arguments.output).get(
                            "payload_digest"
                        ),
                        "observed_payload_digest": envelope["payload_digest"],
                    },
                    indent=2,
                    sort_keys=True,
                )
            )
            return 1
    else:
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(rendered, encoding="utf-8")
    decoded = stagef_delta_from_payload(payload, stage0)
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
