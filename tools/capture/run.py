"""CUPTI comparison pass for frozen source-model observations, no model edits."""
import argparse
import json
import math
import os
import sqlite3
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path


def clocks():
    return subprocess.check_output(['nvidia-smi', '-i', '1', '--query-gpu=uuid,clocks.sm,clocks.mem,utilization.gpu',
                                    '--format=csv,noheader,nounits'], text=True).strip()


def same_gpu(actual, expected):
    return isinstance(actual, str) and actual.removeprefix('GPU-').lower() == expected.removeprefix('GPU-').lower()


def validate_model_record(row, model):
    if row['nodeid'] != model.get('test_id') or row['observation'] != model:
        raise ValueError('model case file differs from progress observation')


def select_case_sessions(cases, sessions, plan=None):
    """Select explicit missing attempts without altering capture conditions."""
    if plan is None:
        return [(row, tuple(range(1, sessions + 1))) for row in cases]
    if plan.get('schema') != 'tileops-scan-session-plan/v1' or not isinstance(plan.get('sessions'), dict):
        raise ValueError('invalid session plan schema')
    selected = plan['sessions']
    if not selected or set(selected) - {row['case_id'] for row in cases}:
        raise ValueError('session plan contains no cases or unknown/ineligible cases')
    for ids in selected.values():
        if (not isinstance(ids, list) or not ids or
                any(type(s) is not int or not 1 <= s <= sessions for s in ids) or
                len(set(ids)) != len(ids)):
            raise ValueError('session plan requires unique session IDs within the configured range')
    return [(row, tuple(selected[row['case_id']])) for row in cases if row['case_id'] in selected]


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-dir', type=Path, required=True)
    parser.add_argument('--tileops-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--sessions', type=int, default=3)
    parser.add_argument('--timeout', type=int, default=300)
    parser.add_argument('--session-plan', type=Path, help='Explicit case/session IDs for a new, non-overwriting continuation run')
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.model_dir = args.model_dir.resolve()
    args.tileops_root = args.tileops_root.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    progress = json.loads((args.model_dir / 'progress.json').read_text())
    freeze = json.loads((args.model_dir / 'freeze.json').read_text())
    from tools.scan.run import source_hash
    actual_revision = subprocess.check_output(['git', '-C', str(args.tileops_root), 'rev-parse', 'HEAD'], text=True).strip()
    if actual_revision != freeze['tileops_revision']:
        raise ValueError('CUPTI checkout revision differs from model scan')
    if source_hash(args.tileops_root / 'src') != freeze.get('tileops_kernel_sources_sha256'):
        raise ValueError('CUPTI kernel sources differ from model scan')
    root = Path(__file__).resolve().parents[2]
    for path, key in ((args.tileops_root / 'tests', 'tileops_test_sources_sha256'),
                      (root / 'src', 'adapter_source_sha256'),
                      (root / 'tools', 'tools_source_sha256')):
        if source_hash(path) != freeze.get(key):
            raise ValueError(f'CUPTI sources differ from model freeze: {key}')
    cases = [row for row in progress['rows'] if row['observation'].get('primfunc_sha256') and row['process_status'] == 0]
    session_plan = json.loads(args.session_plan.read_text(encoding='utf-8')) if args.session_plan else None
    scheduled = select_case_sessions(cases, args.sessions, session_plan)
    results = []
    for row, session_ids in scheduled:
        validate_model_record(row, json.loads((args.model_dir / (row['case_id'] + '.json')).read_text()))
        for session in session_ids:
            active_pids = subprocess.check_output(['nvidia-smi', '-i', '1', '--query-compute-apps=pid',
                                                   '--format=csv,noheader,nounits'], text=True).strip()
            if active_pids:
                raise RuntimeError(f'GPU 1 is not idle before capture: {active_pids}; stop without touching other processes')
            initial = [v.strip() for v in clocks().split(',')]
            if initial[:3] != ['GPU-3a3112ff-837c-3b87-38d1-cb203d656589', '1500', '3201']:
                raise RuntimeError(f'GPU identity/frequency differs from frozen conditions: {initial}')
            prefix = args.output / f"{row['case_id']}-s{session}"
            entry = {'case_id': row['case_id'], 'nodeid': row['nodeid'], 'session': session,
                     'kernel_class': row['observation']['kernel_class'],
                     'prediction_s': row['observation'].get('latency', {}).get('seconds')}
            samples = []
            stop = threading.Event()
            def monitor():
                while not stop.is_set():
                    try:
                        samples.append({'time': time.time(), 'device': clocks()})
                    except Exception as error:
                        samples.append({'time': time.time(), 'error': str(error)})
                    stop.wait(.5)
            thread = threading.Thread(target=monitor)
            thread.start()
            try:
                command = ['nsys', 'profile', '--trace=cuda', '--sample=none', '--cpuctxsw=none',
                           '--capture-range=cudaProfilerApi', '--capture-range-end=stop', '--force-overwrite=false',
                           '--output', str(prefix), sys.executable,
                           str(Path(__file__).resolve().parents[2] / 'tools/large_tileops_cupti_worker.py'),
                           '--output', str(prefix)+'.json', '--model', str(args.model_dir / (row['case_id']+'.json')),
                           row['nodeid']]
                with Path(str(prefix)+'.log').open('w') as log:
                    child_env = dict(os.environ, CUDA_VISIBLE_DEVICES=initial[0])
                    child_env['PYTHONPATH'] = os.pathsep.join([str(Path(__file__).resolve().parents[2] / 'src'), str(args.tileops_root / 'src')])
                    child_env['TILESIGHT_TILEOPS_REVISION'] = actual_revision
                    child_env['TILESIGHT_TILEOPS_SOURCE_ROOT'] = str(args.tileops_root / 'src')
                    process = subprocess.run(command, cwd=args.tileops_root, env=child_env,
                                             stdout=log, stderr=subprocess.STDOUT, timeout=args.timeout)
                entry['process_exit'] = process.returncode
                metadata_path = Path(str(prefix)+'.test.json')
                metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
                actual_uuid = metadata.get('device', {}).get('uuid')
                entry['actual_device_uuid'] = actual_uuid
                entry['monitored_device_uuid'] = initial[0]
                entry['device_uuid_matches'] = same_gpu(actual_uuid, initial[0])
                entry['runtime_status'] = metadata.get('status', 'no_worker_report')
                entry['test_passed'] = any(r['when'] == 'call' and r['outcome'] == 'passed' for r in metadata.get('test_reports', [])) and process.returncode == 0
                if Path(str(prefix)+'.nsys-rep').exists():
                    with Path(str(prefix)+'.export.log').open('w') as log:
                        subprocess.run(['nsys', 'export', '--type=sqlite', '--output', str(prefix)+'.sqlite', str(prefix)+'.nsys-rep'],
                                       stdout=log, stderr=subprocess.STDOUT, timeout=60, check=True)
                    with sqlite3.connect(str(prefix)+'.sqlite') as db:
                        records = db.execute('SELECT s.value,k.start,k.end,k.gridX,k.gridY,k.gridZ,k.blockX,k.blockY,k.blockZ '
                                             'FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.demangledName=s.id ORDER BY k.start').fetchall()
                    entry['kernel_activities'] = records
                    # Range encloses only repeated single-JIT calls; reject any extra GPU work.
                    count_ok = len(records) == metadata.get('captures') and len({r[0] for r in records}) == 1
                    entry['single_kernel_activity_verified'] = count_ok
                    if count_ok:
                        durations = sorted((r[2]-r[1])*1e-9 for r in records)
                        median = statistics.median(durations)
                        entry.update(cupti_median_s=median, cupti_min_s=min(durations), cupti_max_s=max(durations),
                                     within_session_spread=(durations[int(.9*(len(durations)-1))]-durations[int(.1*(len(durations)-1))])/median)
                        prediction = entry['prediction_s']
                        if prediction is not None and math.isfinite(prediction):
                            entry['signed_error_percent'] = (prediction / median - 1)*100
                            entry['investigate_over_10_percent'] = abs(entry['signed_error_percent']) > 10
                entry['status'] = 'observed'
            except Exception as error:
                entry.update(status='measurement_error', error_type=type(error).__name__, error=str(error))
            finally:
                stop.set()
                thread.join()
                Path(str(prefix)+'.monitor.json').write_text(json.dumps(samples, indent=2))
            entry['clocks_locked'] = bool(samples) and all('device' in s and s['device'].split(',')[1].strip() == '1500'
                            and s['device'].split(',')[2].strip() == '3201' for s in samples)
            entry['comparison_valid'] = bool(entry.get('test_passed') and entry.get('single_kernel_activity_verified')
                                             and entry['device_uuid_matches'] and entry['clocks_locked'] and entry.get('within_session_spread', 1) <= .05)
            results.append(entry)
            (args.output / 'progress.json').write_text(json.dumps({'case_count': len(scheduled), 'session_plan': session_plan,
                                                                 'results': results}, indent=2))
            print(json.dumps({k: v for k, v in entry.items() if k not in ('kernel_activities', 'nodeid')}), flush=True)
            # Do not repeat a deterministic setup/dispatch/compilation failure three times.
            if not entry.get('single_kernel_activity_verified') or not entry.get('test_passed'):
                break
