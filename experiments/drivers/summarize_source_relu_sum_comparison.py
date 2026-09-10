"""Join unchanged model outputs with raw CUPTI Activity durations."""
import argparse
import hashlib
import json
from pathlib import Path
import sqlite3
from statistics import median


def percentile(values, q):
    ordered = sorted(values)
    position = (len(values) - 1) * q
    index = int(position)
    return ordered[index] + (ordered[min(index + 1, len(values) - 1)] - ordered[index]) * (position - index)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    hashes = {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted((root / 'src').rglob('*.py'))}
    rows = []
    for case in ('relu', 'sum'):
        for nrows in (8192, 16384):
            stem = f'{case}-{nrows}'
            model = json.loads((args.input / f'model-{stem}.json').read_text())
            if model['adapter_source_sha256'] != hashes:
                raise ValueError('model source differs from current source')
            sessions = []
            for session in range(1, 4):
                prefix = args.input / f'capture-{stem}-s{session}'
                metadata = json.loads(Path(str(prefix) + '.json').read_text())
                for field in ('primfunc_sha256', 'config', 'parameters', 'adapter_source_sha256'):
                    if metadata[field] != model[field]:
                        raise ValueError(f'model/capture identity mismatch: {field}')
                if not metadata['correctness']['passed']:
                    raise ValueError('correctness failure')
                with sqlite3.connect(str(prefix) + '.sqlite') as database:
                    database.row_factory = sqlite3.Row
                    records = [dict(row) for row in database.execute(
                        'SELECT end-start AS ns, s.value AS name, gridX,gridY,gridZ,'
                        'blockX,blockY,blockZ,staticSharedMemory,dynamicSharedMemory,streamId '
                        'FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.demangledName=s.id '
                        'ORDER BY start')]
                if len(records) != 20 or len({r['name'] for r in records}) != 1:
                    raise ValueError('capture must have exactly twenty launches of one kernel')
                if len({r['streamId'] for r in records}) != 1:
                    raise ValueError('capture must use one stream')
                durations = [r['ns'] / 1000 for r in records]
                monitor = json.loads(Path(str(prefix) + '.monitor.json').read_text())
                clocks = sorted({tuple(v['value'].split(', ')[1:3]) for v in monitor})
                sessions.append({'session': session, 'durations_us': durations,
                                 'median_us': median(durations),
                                 'p10_us': percentile(durations, .1),
                                 'p90_us': percentile(durations, .9),
                                 'spread_fraction': (percentile(durations, .9) - percentile(durations, .1)) / median(durations),
                                 'clock_pairs': clocks, 'identity': records[0],
                                 'correctness': metadata['correctness'],
                                 'device_before': metadata['device_before'],
                                 'device_after': metadata['device_after']})
            actual = median([s['median_us'] for s in sessions])
            timing = model['profile']['results']['kernel_body_latency']
            prediction = timing['seconds'] * 1e6
            stable = (all(s['spread_fraction'] <= .05 and s['clock_pairs'] == [('1500 MHz', '3201 MHz')] for s in sessions)
                      and (max(s['median_us'] for s in sessions) - min(s['median_us'] for s in sessions)) / actual <= .05)
            rows.append({'case': stem, 'rows': nrows, 'columns': 8192,
                         'dtype': 'float16', 'config': model['config'],
                         'kernel_class': model['kernel_class'],
                         'primfunc_sha256': model['primfunc_sha256'],
                         'model_status': timing['status'], 'model_us': prediction,
                         'cupti_us': actual, 'relative_error': prediction / actual - 1,
                         'stable': stable, 'sessions': sessions,
                         'within_10_percent': stable and abs(prediction / actual - 1) <= .1})
    payload = {'schema_version': 'source-relu-sum-comparison/v1',
               'error_definition': 'model / median(session medians) - 1',
               'cost_source': 'official TileSight H200; no local calibration/fitting',
               'adapter_source_sha256': hashes,
               'artifact_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                   for p in sorted(args.input.iterdir()) if p.is_file()},
               'cases': rows}
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + '\n')
    for row in rows:
        print({k: row[k] for k in ('case', 'model_us', 'cupti_us', 'relative_error', 'stable')})


if __name__ == '__main__':
    main()
