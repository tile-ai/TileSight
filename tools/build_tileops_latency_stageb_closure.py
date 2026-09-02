"""Build or verify the TileOps latency Stage-B semantic-closure manifest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tilesight_for_tilelang.contracts import byte_digest, content_digest
from tilesight_for_tilelang.coverage_contracts import stage0_baseline_from_payload
from tilesight_for_tilelang.coverage_stageb import (
    build_stageb_closure,
    required_stageb_producer_paths,
    stageb_closure_from_payload,
)
from tilesight_for_tilelang.coverage_stagef import stagef_delta_from_payload


def _load(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"{path}: JSON root must be an object")
    return value


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage0-baseline", type=Path, required=True)
    parser.add_argument("--stagef-delta", type=Path, required=True)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--repeat-capture", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify", action="store_true")
    arguments = parser.parse_args()
    stage0_envelope = _load(arguments.stage0_baseline)
    stagef_envelope = _load(arguments.stagef_delta)
    stage0_payload = stage0_envelope.get("payload")
    stagef_payload = stagef_envelope.get("payload")
    if not isinstance(stage0_payload, dict) or not isinstance(stagef_payload, dict):
        raise TypeError("upstream manifest has no payload")
    stage0_digest = content_digest(stage0_payload)
    stagef_digest = content_digest(stagef_payload)
    if stage0_envelope.get("payload_digest") != stage0_digest:
        raise ValueError("Stage-0 payload digest is stale")
    if stagef_envelope.get("payload_digest") != stagef_digest:
        raise ValueError("Stage-F payload digest is stale")
    stage0 = stage0_baseline_from_payload(stage0_payload)
    stagef = stagef_delta_from_payload(stagef_payload, stage0)
    root = Path(__file__).resolve().parents[1]
    producer_source_digests = tuple(
        sorted(
            (path, byte_digest((root / path).read_bytes()))
            for path in required_stageb_producer_paths(root)
        )
    )
    closure = build_stageb_closure(
        stage0=stage0,
        stage0_payload_digest=stage0_digest,
        stagef=stagef,
        stagef_payload_digest=stagef_digest,
        primary_capture=_load(arguments.capture),
        repeat_capture=_load(arguments.repeat_capture),
        producer_source_digests=producer_source_digests,
    )
    payload = closure.to_payload()
    envelope = {
        "schema_version": "tileops-latency-stageb-closure-envelope/v1",
        "payload_digest": content_digest(payload),
        "source_artifacts": {
            "primary_capture_byte_digest": byte_digest(arguments.capture.read_bytes()),
            "repeat_capture_byte_digest": byte_digest(
                arguments.repeat_capture.read_bytes()
            ),
            "contract_projection_digest": closure.capture_projection_digest,
        },
        "payload": payload,
    }
    stageb_closure_from_payload(
        payload,
        stage0=stage0,
        stagef=stagef,
        expected_payload_digest=content_digest(payload),
        expected_capture_projection_digest=envelope["source_artifacts"][
            "contract_projection_digest"
        ],
        producer_root=root,
    )
    rendered = json.dumps(envelope, indent=2, sort_keys=True) + "\n"
    if arguments.verify:
        current = _load(arguments.output)
        if current != envelope:
            print(
                json.dumps(
                    {
                        "status": "failed",
                        "reason": "Stage-B closure drifted",
                        "expected_payload_digest": current.get("payload_digest"),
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
    print(
        json.dumps(
            {
                "status": "complete",
                "payload_digest": envelope["payload_digest"],
                "counts": payload["counts"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
