"""Re-profile a selected frozen case list; reuse, never recollect, CUPTI results."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--case-id', action='append', required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    source_root = Path(__file__).resolve().parents[1]
    manifest = {
        'purpose': 'source count correction; no CUPTI recollection',
        'command': sys.argv,
        'source_sha256': {
            str(path.relative_to(source_root)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted((source_root / 'src').rglob('*.py'))
        },
        'environment': {key: os.environ.get(key) for key in
                        ('CUDA_VISIBLE_DEVICES', 'TILELANG_DISABLE_CACHE', 'TILESIGHT_SOURCE_ROOT', 'PYTHONPATH')},
        'cases': [],
    }
    for case_id in args.case_id:
        baseline = args.baseline_dir / f'{case_id}.json'
        target = args.output / case_id
        command = [sys.executable, str(Path(__file__).with_name('export_source_runtime_reference.py')),
                   '--baseline', str(baseline), '--output', str(target)]
        with (args.output / f'{case_id}.log').open('w', encoding='utf-8') as log:
            process = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
        before = json.loads(baseline.read_text())
        observation_path = target / 'observation.json'
        after = json.loads(observation_path.read_text()) if observation_path.exists() else {}
        manifest['cases'].append({
            'case_id': case_id, 'command': command, 'exit_code': process.returncode,
            'before_status': before.get('status'), 'after_status': after.get('status'),
            'before_latency': before.get('latency'), 'after_latency': after.get('latency'),
            'before_primfunc_sha256': before.get('primfunc_sha256'),
            'after_primfunc_sha256': after.get('primfunc_sha256'),
            'error': after.get('error'),
        })
        (args.output / 'progress.json').write_text(
            json.dumps(manifest, indent=2, allow_nan=False), encoding='utf-8')
        print(case_id, after.get('status'), after.get('latency'), flush=True)


if __name__ == '__main__':
    main()
