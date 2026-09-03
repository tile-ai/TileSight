"""Refresh only frozen producer-source identities after reviewed code changes.

This utility deliberately does not recapture or rewrite semantic observations.
It is valid only when a change affects files frozen by the Stage-A/B/F source
closure but leaves their already-published semantic projections unchanged.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from tilesight_for_tilelang.contracts import content_digest
from tilesight_for_tilelang.coverage_contracts import stage0_baseline_from_payload
from tilesight_for_tilelang.coverage_stageb import (
    _build_stageb_from_projection,
    required_stageb_producer_paths,
)
from tilesight_for_tilelang.coverage_stagef import stagef_delta_from_payload


def _load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or not isinstance(value.get("payload"), dict):
        raise TypeError(f"{path}: invalid manifest envelope")
    return value


def _content_digest(value: object) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()


def _refresh_rows(root: Path, rows: list[list[str]]) -> list[list[str]]:
    result = []
    for row in rows:
        if not isinstance(row, list) or len(row) != 2:
            raise TypeError("source closure row is invalid")
        relative = row[0]
        path = root / relative
        if not path.is_file():
            raise ValueError(f"source closure path is missing: {relative}")
        result.append([relative, hashlib.sha256(path.read_bytes()).hexdigest()])
    return result


def _write(path: Path, envelope: dict[str, Any]) -> None:
    envelope["payload_digest"] = _content_digest(envelope["payload"])
    path.write_text(
        json.dumps(envelope, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--stagea", type=Path, required=True)
    parser.add_argument("--stage0", type=Path, required=True)
    parser.add_argument("--stagef", type=Path, required=True)
    parser.add_argument("--stageb", type=Path, required=True)
    arguments = parser.parse_args()
    root = arguments.repo_root.resolve()

    stagea = _load(arguments.stagea)
    stage0_envelope = _load(arguments.stage0)
    stagef = _load(arguments.stagef)
    stageb = _load(arguments.stageb)
    stagea["payload"]["generator_source_digests"] = _refresh_rows(
        root, stagea["payload"]["generator_source_digests"]
    )
    stagef["payload"]["source_file_digests"] = _refresh_rows(
        root, stagef["payload"]["source_file_digests"]
    )
    stagef["payload_digest"] = _content_digest(stagef["payload"])
    producer_source_digests = [
        [relative, hashlib.sha256((root / relative).read_bytes()).hexdigest()]
        for relative in sorted(required_stageb_producer_paths(root))
    ]
    stage0_payload = stage0_envelope["payload"]
    stage0_digest = content_digest(stage0_payload)
    if stage0_envelope.get("payload_digest") != stage0_digest:
        raise ValueError("Stage-0 baseline is stale")
    stage0 = stage0_baseline_from_payload(stage0_payload)
    stagef_model = stagef_delta_from_payload(stagef["payload"], stage0)
    projection = json.loads(stageb["payload"]["capture_projection_payload"])
    projection["source_stagef_payload_digest"] = stagef["payload_digest"]
    closure = _build_stageb_from_projection(
        stage0=stage0,
        stage0_payload_digest=stage0_digest,
        stagef=stagef_model,
        stagef_payload_digest=stagef["payload_digest"],
        projection=projection,
        producer_source_digests=tuple(tuple(item) for item in producer_source_digests),
    )
    stageb["payload"] = closure.to_payload()
    stageb["source_artifacts"]["contract_projection_digest"] = (
        closure.capture_projection_digest
    )

    _write(arguments.stagea, stagea)
    _write(arguments.stagef, stagef)
    _write(arguments.stageb, stageb)
    print(
        json.dumps(
            {
                "stagea_payload_digest": stagea["payload_digest"],
                "stagef_payload_digest": stagef["payload_digest"],
                "stageb_payload_digest": stageb["payload_digest"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
