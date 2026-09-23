"""Generate the frozen TileSight H200 capability ledger."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from tilesight_for_tilelang.backends.tilesight_h200 import (
    TILESIGHT_SOURCE_ROOT_ENV,
    build_capability_ledger,
    capability_envelope,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = REPO_ROOT / "tests/fixtures/historical-baselines/tilesight-h200-capability-ledger-v1.json"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--tilesight-source-root",
        default=os.environ.get(TILESIGHT_SOURCE_ROOT_ENV),
        help=f"absolute TileSight checkout (or set {TILESIGHT_SOURCE_ROOT_ENV})",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    payload = build_capability_ledger(args.tilesight_source_root)
    envelope = capability_envelope(payload)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(envelope, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
