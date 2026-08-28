"""Capture immutable Phase 0 GEMM audit inputs from TileLang semantic TIR."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT))

from tests.test_gemm_vertical import build_kernel
from tilesight_for_tilelang.api import analyze_primfunc
from tilesight_for_tilelang.serialization import to_jsonable


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    arguments = parser.parse_args()

    output_dir = arguments.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    kernel = build_kernel()
    specialization = {
        "block_M": 128,
        "block_N": 128,
        "block_K": 32,
        "num_stages": 3,
        "thread_num": 128,
    }
    prim_func = kernel.get_tir(**specialization)
    _snapshot, census, plan = analyze_primfunc(
        prim_func,
        kernel_id="phase0-official-gemm-m1024-n1024-k1024",
        target_arch="sm_90",
        specialization=specialization,
    )

    (output_dir / "gemm-semantic-tir.txt").write_text(
        prim_func.script(), encoding="utf-8"
    )
    for name, payload in (
        ("gemm-census.json", census),
        ("gemm-current-plan.json", plan),
    ):
        (output_dir / name).write_text(
            json.dumps(to_jsonable(payload), indent=2, sort_keys=True),
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
