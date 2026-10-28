"""Four-example snapshots for per-pass WS regression review (no GPU/NCU).

Run from an activated native checkout. Optional --baseline compares model
results and source workload with a previous snapshot, retaining full reports.
"""
import argparse
import json
from pathlib import Path
from unittest.mock import patch
import importlib
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--baseline', type=Path)
    args = parser.parse_args()
    from examples.run import request
    from tilesight_for_tilelang.staged import profile_staged_request
    from tilesight_for_tilelang.semantics.structure_pass import structure_report
    from tilesight_for_tilelang.semantics.branch_selection import branch_selection_report
    from tilesight_for_tilelang.semantics.program_binding.reporting import write_staged_bundle
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summaries = {}
    for name in ('gemm', 'gqa', 'gelu', 'sum'):
        products = {}
        def capture(stage, original):
            def run(*a, **kw):
                value = original(*a, **kw)
                products[stage] = value
                return value
            return run
        structure = importlib.import_module('tilesight_for_tilelang.semantics.structure_pass')
        selection = importlib.import_module('tilesight_for_tilelang.semantics.branch_selection')
        start = time.monotonic()
        with patch.object(structure, 'normalize_structure', capture('structure', structure.normalize_structure)), \
             patch.object(selection, 'select_branches', capture('selection', selection.select_branches)):
            profile = profile_staged_request(request(name))
        output = args.output_dir / name
        payload = write_staged_bundle(profile, output)
        for stage, report in (('structure', structure_report), ('selection', branch_selection_report)):
            if stage in products:
                (output / (stage + '.json')).write_text(json.dumps(report(products[stage]), indent=2))
        summary = dict(status=payload['status'], failure=payload['failure'], estimate=payload['estimate'],
                       workload=profile.work_report, seconds=round(time.monotonic()-start, 3))
        if args.baseline:
            old = json.loads((args.baseline / 'summary.json').read_text())[name]
            # Pending WS at baseline must not turn into failed execution;
            # advancing pending to complete is permitted by later stages.
            assert summary['failure'] == old['failure'], (name, summary['failure'])
            if old['status'] == 'complete':
                assert summary['status'] == 'complete' and summary['estimate'] == old['estimate'], name
            assert summary['workload'] == old['workload'], (name, 'source work changed')
        summaries[name] = summary
        (args.output_dir / 'summary.json').write_text(json.dumps(summaries, indent=2))
        print(name, summary['status'], summary['estimate'], summary['seconds'], flush=True)


if __name__ == '__main__':
    main()
