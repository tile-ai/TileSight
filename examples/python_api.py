"""Minimal public Python API example for the TileLang GEMM specimen."""

from __future__ import annotations

from pathlib import Path

from tilesight_for_tilelang import profile


REPO_ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    report = profile(
        file=str(REPO_ROOT / "examples" / "kernels" / "gemm.py"),
        function="build_kernel",
        factory_args={"m": 128, "n": 16896, "k": 8192},
        specialization={
            "block_M": 128,
            "block_N": 128,
            "block_K": 32,
            "thread_num": 128,
            "num_stages": 3,
            "enable_rasteration": False,
        },
        gpu="h200",
        device=0,
    )
    print(f"status={report.overall_status}")
    if report.outcome is not None:
        for estimate in report.outcome.estimates:
            print(
                f"{estimate.scope}/{estimate.order_policy}="
                f"{estimate.value_s * 1e6:.3f} us"
            )
    return 0 if report.overall_status == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
