"""Run one of the four representative kernels through the public source API."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CASES = {
    "gemm": ("gemm-h200-8192-shape.json", "gemm-h200-8192-schedule.json"),
    "gqa": ("gqa-h200-8192.json", None),
    "sum": ("sum-h200-8192.json", None),
    "gelu": ("gelu-h200-8192.json", None),
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=CASES)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tilesight-source-root")
    args = parser.parse_args()
    from tilesight_for_tilelang.model.api import profile_source_file
    from tilesight_for_tilelang.report import render_report_bundle

    factory_name, schedule_name = CASES[args.case]
    factory = json.loads((ROOT / "configs" / factory_name).read_text(encoding="utf-8"))
    schedule = (json.loads((ROOT / "configs" / schedule_name).read_text(encoding="utf-8"))
                if schedule_name else {})
    result = profile_source_file(
        str(ROOT / "kernels" / f"{args.case}.py"), function="build_kernel",
        factory_args=factory, specialization=schedule,
        tilesight_source_root=args.tilesight_source_root,
        target={"kind": "cuda", "arch": "sm_90a"},
    )
    payload = result.payload()
    render_report_bundle(payload, args.output_dir)
    latency = payload["results"]["kernel_body_latency"].get("seconds")
    print(json.dumps({"case": args.case, "status": result.status,
                      "predicted_us": latency * 1e6 if latency is not None else None,
                      "output": str(args.output_dir.resolve())}))
    return 0 if result.status == "complete" else 3


if __name__ == "__main__":
    raise SystemExit(main())
