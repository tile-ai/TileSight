"""Preserve every CUPTI sample and distinguish measurement from wave probes."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sqlite3
from statistics import median


def percentile(values, q):
    a = sorted(values)
    x = (len(a) - 1) * q
    i = int(x)
    return a[i] + (a[min(i + 1, len(a) - 1)] - a[i]) * (x - i)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    root = Path(__file__).resolve().parents[2]
    baseline = json.loads((root / 'experiments/data/historical-baselines/source-relu-sum-cupti-20260909.json').read_text())
    hashes = {f.relative_to(root).as_posix(): hashlib.sha256(f.read_bytes()).hexdigest()
              for f in sorted((root / 'src').rglob('*.py'))}
    if hashes != baseline['adapter_source_sha256']:
        raise ValueError('production source differs from frozen baseline')
    records = []
    for case in ('sum', 'relu'):
        base = next(r for r in baseline['cases'] if r['case'] == f'{case}-16384')
        for policy in ('warm', 'rotate', 'scrub', 'sync'):
            directory = args.input / ('sum-relu-sync-control' if policy == 'sync' else 'sum-relu-cache-controls')
            sessions = []
            for session in (1, 2, 3):
                prefix = directory / f'{case}-{policy}-s{session}'
                meta = json.loads(Path(str(prefix) + '.json').read_text())
                if meta['primfunc_sha256'] != base['primfunc_sha256'] or meta['config'] != base['config']:
                    raise ValueError('captured kernel differs from frozen baseline')
                if not meta['correctness']['passed']:
                    raise ValueError('correctness failure')
                with sqlite3.connect(str(prefix) + '.sqlite') as db:
                    rows = db.execute(
                        'SELECT s.value,start,end,gridX,blockX,streamId FROM CUPTI_ACTIVITY_KIND_KERNEL k '
                        'JOIN StringIds s ON k.demangledName=s.id ORDER BY start').fetchall()
                target = [r for r in rows if r[0] == 'main_kernel']
                expected_grid, expected_block = (8192, 128) if case == 'sum' else (65536, 256)
                if len(target) != 20 or any(r[3:5] != (expected_grid, expected_block) for r in target):
                    raise ValueError('target kernel count/grid/block mismatch')
                if len({r[5] for r in target}) != 1:
                    raise ValueError('multiple target streams')
                if len(rows) != (40 if policy == 'scrub' else 20):
                    raise ValueError('unexpected extra GPU kernels')
                durations = [(r[2] - r[1]) / 1000 for r in target]
                monitor = json.loads(Path(str(prefix) + '.monitor.json').read_text())
                clocks = sorted({tuple(s['device'].split(', ')[1:3]) for s in monitor})
                spread = (percentile(durations, .9) - percentile(durations, .1)) / median(durations)
                sessions.append({'session': session, 'durations_us': durations,
                    'median_us': median(durations), 'spread_fraction': spread,
                    'target_gap_us': [(target[i][1] - target[i-1][2]) / 1000 for i in range(1, 20)],
                    'all_kernel_counts': dict(Counter(r[0] for r in rows)),
                    'clock_pairs': clocks, 'correctness': meta['correctness'],
                    'metadata': meta})
            means = [s['median_us'] for s in sessions]
            value = median(means)
            stable = (all(s['spread_fraction'] <= .05 and s['clock_pairs'] == [('1500 MHz', '3201 MHz')]
                          for s in sessions) and (max(means) - min(means)) / value <= .05)
            records.append({'case': case, 'policy': policy, 'cupti_us': value,
                            'stable': stable, 'sessions': sessions,
                            'original_cupti_us': base['cupti_us'],
                            'delta_from_original_fraction': value / base['cupti_us'] - 1})
    wave = [json.loads(f.read_text()) for f in sorted((args.input / 'wave-context-probe').glob('*.json'))]
    payload = {'schema_version': 'source-wave-cache-research/v1',
               'scope': 'diagnostic only; frozen official cost util=0.9; no production changes',
               'adapter_source_sha256': hashes, 'measurements': records, 'wave_probes': wave,
               'artifact_sha256': {f.relative_to(args.input).as_posix(): hashlib.sha256(f.read_bytes()).hexdigest()
                                   for f in sorted(args.input.rglob('*')) if f.is_file()}}
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + '\n')
    for r in records:
        print(r['case'], r['policy'], r['cupti_us'], r['stable'],
              [round(s['spread_fraction'] * 100, 3) for s in r['sessions']])


if __name__ == '__main__':
    main()
