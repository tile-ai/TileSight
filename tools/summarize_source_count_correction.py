"""Create a before/after table from count-correction evidence and frozen CUPTI."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--artifacts', type=Path, required=True)
    parser.add_argument('--baseline-table', type=Path, required=True)
    args = parser.parse_args()
    with args.baseline_table.open(encoding='utf-8', newline='') as handle:
        baseline = {row['case_id']: row for row in csv.DictReader(handle)}
    rows, phases = [], []
    controls = {'89fb6fdbc806d77f', 'af789b3a82ecc22f', '68c498f3aa727601', '5d6f01d7c8f3ce50'}
    for directory in ('replay-reviewed-r3', 'pool-reviewed-r3'):
        for path in sorted((args.artifacts / directory).glob('*.json')):
            if path.name == 'manifest.json':
                continue
            item = json.loads(path.read_text())
            case_id = item['case_id']
            old = baseline[case_id]
            native = item['tilesight_native_latency']
            assert native['status'] == 'complete', (case_id, native.get('reason'))
            new_us = native['periodic_best_order']['kernel_body_s'] * 1e6
            old_us = float(old['prediction_us'])
            measured = float(old['cupti_us']) if old['cupti_us'] else None
            if case_id in controls:
                assert abs(new_us - old_us) <= 1e-9 * old_us, case_id
            capture_dir = 'results' if directory == 'pool-reviewed-r3' else 'selected-r1'
            observed = json.loads((args.artifacts / capture_dir / case_id / 'observation.json').read_text())
            assert observed['primfunc_sha256'] == old['primfunc_sha256'], case_id
            rows.append(dict(case_id=case_id, kernel=old['kernel'], parameters=old['parameters'],
                             kernel_config=old['kernel_config'], primfunc_sha256=old['primfunc_sha256'],
                             before_us=old_us, after_us=new_us, cupti_us=measured,
                             before_error_percent=old['signed_error_percent'],
                             after_error_percent=None if measured is None else (new_us / measured - 1) * 100,
                             cupti_source='frozen 20260910 full-scan table; not recollected'))
            for phase in native['phase_timings']:
                phases.append(dict(case_id=case_id, **phase))
    for name, records in [('comparison.csv', rows), ('submitted-phase-timings.csv', phases)]:
        with (args.artifacts / name).open('w', encoding='utf-8', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(records[0]))
            writer.writeheader()
            for row in records:
                writer.writerow({k: json.dumps(v) if isinstance(v, (list, dict)) else v for k, v in row.items()})
    (args.artifacts / 'comparison.json').write_text(json.dumps(rows, indent=2), encoding='utf-8')
    print(json.dumps(rows, indent=2))


if __name__ == '__main__':
    main()
