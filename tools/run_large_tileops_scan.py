"""Serial, per-case isolated large-only scan; never edits model sources."""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from tileops_fixture_source import resolve_fixture


def source_hash(root):
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob('*.py'))}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--inventory', type=Path, required=True)
    parser.add_argument('--tileops-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--timeout', type=int, default=300)
    parser.add_argument('--retry-collection-from', type=Path)
    parser.add_argument('--reuse-runs', type=Path, nargs='*', default=[])
    parser.add_argument('--case-id', action='append', default=[])
    parser.add_argument('--exclude-inventory', type=Path,
                        help='Run only cases not present in an already scheduled inventory')
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.tileops_root = args.tileops_root.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[1]
    child_env = dict(os.environ)
    child_env['PYTHONPATH'] = os.pathsep.join([str(root / 'src'), str(args.tileops_root / 'src')])
    if child_env.get('TILESIGHT_SOURCE_ROOT'):
        child_env['TILESIGHT_SOURCE_ROOT'] = str(Path(child_env['TILESIGHT_SOURCE_ROOT']).resolve())
    inventory = json.loads(args.inventory.read_text())
    if args.exclude_inventory:
        scheduled = json.loads(args.exclude_inventory.read_text())
        if scheduled['tileops_revision'] != inventory['tileops_revision']:
            raise ValueError('excluded inventory has a different TileOps revision')
        scheduled_ids = {r['case_id'] for r in scheduled['cases']}
        inventory['cases'] = [r for r in inventory['cases'] if r['case_id'] not in scheduled_ids]
    if args.case_id:
        selected_ids = set(args.case_id)
        known_ids = {r['case_id'] for r in inventory['cases']}
        if not selected_ids <= known_ids:
            raise ValueError('requested case ID is absent from the inventory')
        inventory['cases'] = [r for r in inventory['cases'] if r['case_id'] in selected_ids]
    if args.retry_collection_from:
        old = json.loads((args.retry_collection_from / 'progress.json').read_text())
        retry_ids = {r['case_id'] for r in old['rows'] if r['process_status'] == 4}
        inventory['cases'] = [r for r in inventory['cases'] if r['case_id'] in retry_ids]
    before = source_hash(root / 'src')
    test_sources = source_hash(args.tileops_root / 'tests')
    if inventory.get('selection_scope') == 'all_collected_entries' and inventory.get('tileops_test_sources_sha256') != test_sources:
        raise ValueError('collected test source set differs from current checkout')
    kernel_sources = source_hash(args.tileops_root / 'src')
    tool_sources = source_hash(root / 'tools')
    tileops_revision = subprocess.check_output(['git', '-C', str(args.tileops_root), 'rev-parse', 'HEAD'], text=True).strip()
    if tileops_revision != inventory['tileops_revision']:
        raise ValueError('TileOps checkout differs from fixture inventory')
    if subprocess.check_output(['git', '-C', str(args.tileops_root), 'status', '--porcelain', '--untracked-files=no'], text=True).strip():
        raise ValueError('TileOps checkout has tracked modifications')
    child_env['TILESIGHT_TILEOPS_SOURCE_ROOT'] = str(args.tileops_root / 'src')
    child_env['TILESIGHT_TILEOPS_REVISION'] = tileops_revision
    reusable = {}
    for prior in args.reuse_runs:
        freeze = json.loads((prior / 'freeze.json').read_text())
        if freeze['adapter_source_sha256'] != before:
            raise ValueError('cannot reuse observations from different model sources')
        if freeze.get('tileops_revision') != tileops_revision or freeze.get('tileops_test_sources_sha256') != test_sources:
            raise ValueError('cannot reuse observations from different test sources')
        if freeze.get('tileops_kernel_sources_sha256') != kernel_sources or freeze.get('tools_source_sha256') != tool_sources:
            raise ValueError('cannot reuse observations from different or unfrozen kernel/tools sources')
        previous = json.loads((prior / 'progress.json').read_text())
        for row in previous['rows']:
            observation = row['observation']
            # Pre-kernel failures are observations too; no reason to rerun the
            # same compilation merely because no kernel input recipe exists.
            if row['process_status'] != 4 and observation.get('bridge_contract') == 'existing-tileops-plugins/source-v1' and (observation.get('input_recipe') or not observation.get('kernel_class')):
                reusable[row['case_id']] = (prior, row)
    (args.output / 'freeze.json').write_text(json.dumps({'inventory': inventory,
        'adapter_source_sha256': before, 'tileops_revision': tileops_revision,
        'tileops_test_sources_sha256': test_sources,
        'tileops_kernel_sources_sha256': kernel_sources,
        'tools_source_sha256': tool_sources,
        'environment': {k: child_env.get(k) for k in
        ('CUDA_VISIBLE_DEVICES', 'TILESIGHT_SOURCE_ROOT', 'PYTHONPATH', 'TILELANG_DISABLE_CACHE',
         'TILESIGHT_TILEOPS_REVISION', 'TILESIGHT_TILEOPS_SOURCE_ROOT')},
        'measurement': 'model_only_first_pass; CUPTI is a separate pass',
        'time_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}, indent=2))
    rows = []
    for index, case in enumerate(inventory['cases'], 1):
        test_file = resolve_fixture(case['test_source'], tileops_root=args.tileops_root, adapter_root=root)
        output = args.output / (case['case_id'] + '.json')
        started = time.monotonic()
        if case['case_id'] in reusable and all(
            reusable[case['case_id']][1].get(key, {}) == case.get(key, {})
            for key in ('parameter_overrides', 'model_input_values', 'parameters')
        ):
            prior, row = reusable[case['case_id']]
            for suffix in ('.json', '.profile.json', '.tir.txt', '.log', '.dispatch.json'):
                previous_file = prior / (case['case_id'] + suffix)
                if previous_file.exists():
                    shutil.copy2(previous_file, args.output / previous_file.name)
            rows.append({**row, 'reused_from': str(prior)})
            (args.output / 'progress.json').write_text(json.dumps({'completed': len(rows), 'total': len(inventory['cases']), 'rows': rows}, indent=2))
            print(json.dumps({'index': index, 'total': len(inventory['cases']), 'reused': case['case_id']}), flush=True)
            continue
        with output.with_suffix('.log').open('w') as log:
            try:
                result = subprocess.run([sys.executable, str(root / 'tools/large_tileops_scan_worker.py'),
                                         '--output', str(output), '--overrides', json.dumps(case.get('parameter_overrides', {})),
                                         '--tileops-revision', tileops_revision,
                                         '--test-file', str(test_file),
                                         '--model-input-values', json.dumps(case.get('model_input_values', {})), case['nodeid']], cwd=args.tileops_root,
                                        env=child_env, stdout=log, stderr=subprocess.STDOUT, timeout=args.timeout)
                process_status = result.returncode
            except subprocess.TimeoutExpired:
                process_status = 'timeout'
        observation = json.loads(output.read_text()) if output.exists() else {'status': 'no_worker_report'}
        row = {**case, 'process_status': process_status, 'duration_s': time.monotonic()-started,
               'observation': observation}
        rows.append(row)
        (args.output / 'progress.json').write_text(json.dumps({'completed': len(rows), 'total': len(inventory['cases']), 'rows': rows}, indent=2))
        print(json.dumps({'index': index, 'total': len(inventory['cases']), 'kernel': observation.get('kernel_class'),
                          'status': observation['status'], 'process_status': process_status,
                          'latency_s': observation.get('latency', {}).get('seconds')}), flush=True)
    unchanged = {
        'adapter': before == source_hash(root / 'src'),
        'tools': tool_sources == source_hash(root / 'tools'),
        'tileops_kernels': kernel_sources == source_hash(args.tileops_root / 'src'),
        'tileops_tests': test_sources == source_hash(args.tileops_root / 'tests'),
    }
    (args.output / 'source_unchanged.json').write_text(json.dumps({'unchanged': all(unchanged.values()), 'sources': unchanged}))
    if not all(unchanged.values()):
        raise RuntimeError('source changed during scan')
