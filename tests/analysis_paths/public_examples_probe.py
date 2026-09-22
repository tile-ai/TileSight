"""Manual CPU integration probe; reuses the four public example configurations."""
import argparse
import json
from pathlib import Path
from time import perf_counter


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--path', choices=('middle-ir', 'high-ir', 'auto'), required=True)
    parser.add_argument('--official', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cases', nargs='+', default=['gemm', 'gqa', 'gelu', 'sum'])
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    from examples.run import entry_for, cases
    from tools.tileops_cases.model_guard import ModelOnlyGuard
    from tilesight_for_tilelang.model.api import profile_source_file
    from tilesight_for_tilelang.report import render_report_bundle
    from tilesight_for_tilelang.report.io import atomic_write_json
    rows = []
    for case in args.cases:
        if case not in cases():
            raise ValueError('not an existing public example: ' + case)
        started = perf_counter()
        steps = []
        def progress(stage):
            steps.append({'stage': stage, 'elapsed_s': perf_counter() - started})
            print(case, args.path, stage, flush=True)
        # Exit the sticky guard before publishing complete. The guard permits
        # IR-only lowering, but rejects codegen/device compilation/GPU launch.
        with ModelOnlyGuard():
            profile = profile_source_file(**entry_for(case, args.official),
                analysis_path=args.path, progress=progress)
        model_wall = perf_counter() - started
        payload = profile.payload()
        render_report_bundle(payload, args.output / case)
        selected = profile.selected_latency
        row = {'case': case, 'requested_path': args.path, 'status': profile.status,
            'kernel_body_s': None if selected is None else selected.kernel_body_s,
            'selection': profile.path_selection.payload(), 'model_wall_s': model_wall,
            'model_and_report_wall_s': perf_counter() - started, 'steps': steps,
            'backend_revision': profile.native.upstream_revision,
            'device_compilation': 'forbidden', 'gpu_execution': 'forbidden'}
        rows.append(row)
        atomic_write_json(args.output / 'summary.json', rows)
        print(json.dumps(row), flush=True)
        assert profile.status == 'complete', row
        assert row['kernel_body_s'] is not None and row['kernel_body_s'] > 0, row
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
