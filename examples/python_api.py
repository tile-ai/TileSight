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


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=CASES)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tilesight-source-root")
    parser.add_argument("--analysis-path", choices=("middle-ir", "high-ir", "auto"))
    args = parser.parse_args(argv)
    from tilesight_for_tilelang.model.api import profile_source_file
    from tilesight_for_tilelang.model.routing import AnalysisPathError
    from tilesight_for_tilelang.contracts.results.source import SOURCE_PROFILE_SCHEMA_VERSION
    from tilesight_for_tilelang.report import render_report_bundle

    factory_name, schedule_name = CASES[args.case]
    factory = json.loads((ROOT / "configs" / factory_name).read_text(encoding="utf-8"))
    schedule = (json.loads((ROOT / "configs" / schedule_name).read_text(encoding="utf-8"))
                if schedule_name else {})
    try:
        result = profile_source_file(
            str(ROOT / "kernels" / f"{args.case}.py"), function="build_kernel",
            factory_args=factory, specialization=schedule,
            tilesight_source_root=args.tilesight_source_root,
            target={"kind": "cuda", "arch": "sm_90a"},
            **({"analysis_path": args.analysis_path} if args.analysis_path is not None else {}),
        )
        payload = result.payload()
    except AnalysisPathError as error:
        payload = {'schema_version': SOURCE_PROFILE_SCHEMA_VERSION, 'status': 'failed',
                   'analysis_path': error.selection.payload(),
                   'error': {'code': error.code, 'boundary': 'source_profile',
                             'exception_type': type(error).__name__, 'message': str(error)}}
    render_report_bundle(payload, args.output_dir)
    latency = payload.get('results', {}).get('kernel_body_latency', {}).get('seconds')
    print(json.dumps({"case": args.case, "status": payload['status'],
                      "predicted_us": latency * 1e6 if latency is not None else None,
                      "output": str(args.output_dir.resolve())}))
    return 2 if payload['status'] == 'failed' else (0 if payload['status'] == 'complete' else 3)


if __name__ == "__main__":
    raise SystemExit(main())
