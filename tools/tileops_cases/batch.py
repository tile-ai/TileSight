"""Sequential explicit-case source/NCU/joint/CUPTI scan, preserving each stage."""
import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from .core import ROOT, load_suite
from .inventory import build_inventory
from .run import write_json


STAGES = ('source', 'model', 'compile', 'ncu', 'joint', 'cupti')


def execute(command, directory, env, timeout):
    started = time.time()
    try:
        with directory.open('w', encoding='utf-8') as log:
            result = subprocess.run(command, env=env, cwd=ROOT.parents[1], stdout=log,
                                    stderr=subprocess.STDOUT, timeout=timeout)
        return {'status': 'complete' if result.returncode == 0 else 'failed',
                'returncode': result.returncode, 'seconds': time.time() - started,
                'log': str(directory), 'command': command}
    except (OSError, subprocess.TimeoutExpired) as error:
        return {'status': 'failed', 'error': str(error), 'seconds': time.time() - started,
                'error_type': type(error).__name__, 'log': str(directory), 'command': command}


def stop_condition(outcome, model):
    if outcome.get('error_type') in ('TimeoutExpired', 'FileNotFoundError', 'PermissionError'):
        raise RuntimeError('batch stopped after process failure: ' + outcome['error_type'])
    if (model / 'stop.json').is_file():
        raise RuntimeError('batch stopped: ' + json.loads((model / 'stop.json').read_text())['code'])


def ensure_idle(uuid):
    raw = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid',
                                   '--format=csv,noheader,nounits'], text=True)
    users = [line for line in raw.splitlines() if line.split(',')[0].strip() == uuid]
    if users:
        raise RuntimeError('GPU already has compute processes; no process will be killed: ' + '; '.join(users))


def run_case(case, args, directory, env):
    row = {'case_id': case['id'], 'op': case['op'], 'kernel': case['kernel'], 'case': case,
           'stages': {key: {'status': 'not_run', 'reason': 'preceding stage has not completed'} for key in STAGES}}
    model = directory / 'model'
    command = [sys.executable, '-m', 'tools.tileops_cases.ncu', 'prepare', '--case', case['id'],
               '--output', str(model), '--tilesight-source-root', args.tilesight_source_root]
    outcome = execute(command, directory / 'model.log', {**env, 'CUDA_VISIBLE_DEVICES': ''}, args.timeout)
    row['stages']['source'] = {'status': 'complete' if (model / 'manifest.json').is_file() else 'failed'}
    row['stages']['model'] = outcome
    write_json(directory / 'case-result.json', row)
    stop_condition(outcome, model)
    if outcome['status'] != 'complete':
        for stage in ('compile', 'ncu', 'joint', 'cupti'):
            row['stages'][stage] = {'status': 'not_run', 'reason': 'blocked_by_model'}
        return row
    row['model_seconds'] = json.loads((model / 'result.json').read_text())['latency']['seconds']
    if args.model_only:
        for stage in ('compile', 'ncu', 'joint', 'cupti'):
            row['stages'][stage] = {'status': 'not_run', 'reason': 'model_only_requested'}
        return row
    ensure_idle(args.expected_uuid)
    flags = ['--expected-uuid', args.expected_uuid, '--warmup', str(args.warmup)]
    for flag in ('expected_sm_clock', 'expected_mem_clock'):
        if getattr(args, flag) is not None:
            flags += ['--' + flag.replace('_', '-'), str(getattr(args, flag))]
    command = [sys.executable, '-m', 'tools.tileops_cases.ncu', 'probe', '--output', str(model), *flags]
    row['stages']['compile'] = execute(command, directory / 'probe.log', env, args.timeout)
    write_json(directory / 'case-result.json', row)
    stop_condition(row['stages']['compile'], model)
    if row['stages']['compile']['status'] == 'complete':
        command = [sys.executable, '-m', 'tools.tileops_cases.ncu', 'capture', '--output', str(model),
                   '--ncu', args.ncu, '--timeout', str(args.timeout), '--replay-mode', args.replay_mode,
                   '--cache-control', args.cache_control, *flags]
        result = execute(command, directory / 'ncu-joint.log', env, args.timeout)
        observation = model / 'capture' / 'observation.json'
        row['stages']['ncu'] = {**result, 'status': json.loads(observation.read_text())['status']
                              if observation.is_file() else 'failed'}
        joint_path = model / 'joint.json'
        if joint_path.is_file():
            joint = json.loads(joint_path.read_text())
            row['stages']['joint'] = {'status': joint['status'], 'file': str(joint_path)}
            row['joint_seconds'] = joint['joint']['kernel_body_latency_s']
            row['adopted_execution'] = joint['applied_execution']
            row['adopted_memory'] = joint['applied_memory']
            row['selection'] = joint['selection']
        else:
            row['stages']['joint'] = {'status': 'failed' if observation.is_file() and
                row['stages']['ncu']['status'] != 'failed' else 'not_run',
                'reason': 'see_ncu_joint_log' if row['stages']['ncu']['status'] != 'failed' else 'blocked_by_ncu'}
        write_json(directory / 'case-result.json', row)
        stop_condition(result, model)
        if row['stages']['ncu']['status'] == 'failed':
            # The product collector intentionally does not infer permission from logs.
            # Without a typed cause, stop conservatively; preserve independent CUPTI
            # as a separately runnable command instead of retrying a broken device.
            raise RuntimeError('NCU collection failed with no safe continuation classification')
    else:
        for key in ('ncu', 'joint'):
            row['stages'][key] = {'status': 'not_run', 'reason': 'blocked_by_compile'}
    # Missing/partial NCU counters or a joint-model failure do not block CUPTI.
    ensure_idle(args.expected_uuid)
    from .ncu import check_device
    check_device(args)
    cupti = directory / 'cupti'
    command = [sys.executable, '-m', 'tools.tileops_cases.run', 'cupti', '--case', case['id'],
               '--model', str(model), '--output', str(cupti), '--nsys', args.nsys,
               '--captures', str(args.captures), '--timeout', str(args.timeout), *flags]
    row['stages']['cupti'] = execute(command, directory / 'cupti.log', env, args.timeout)
    write_json(directory / 'case-result.json', row)
    stop_condition(row['stages']['cupti'], model)
    if (cupti / 'capture.json').is_file():
        capture_result = json.loads((cupti / 'capture.json').read_text())
        if capture_result.get('error', {}).get('boundary') == 'runtime.device_conditions':
            raise RuntimeError('CUPTI device conditions failed; batch stopped')
    if (cupti / 'process.json').is_file():
        process = json.loads((cupti / 'process.json').read_text())
        if process.get('error', {}).get('exception_type') in ('TimeoutExpired', 'PermissionError'):
            raise RuntimeError('CUPTI child process failed: ' + process['error']['exception_type'])
    if (cupti / 'comparison.json').is_file():
        comparison = json.loads((cupti / 'comparison.json').read_text())
        if comparison['status'] == 'compared':
            row['cupti_seconds'] = comparison['cupti']['median_s']
            row['model_error_percent'] = comparison['signed_error_percent']
            if row.get('joint_seconds') is not None:
                row['joint_error_percent'] = 100 * (row['joint_seconds'] / row['cupti_seconds'] - 1)
    return row


def save_summary(output, rows, inventory):
    write_json(output / 'results.json', rows)
    fields = ['case_id', 'op', *STAGES, 'model_seconds', 'joint_seconds', 'cupti_seconds',
              'model_error_percent', 'joint_error_percent']
    with (output / 'results.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            record = {key: row.get(key) for key in fields if key not in STAGES}
            record.update({key: row['stages'][key]['status'] for key in STAGES})
            writer.writerow(record)
    write_json(output / 'coverage.json', {**inventory['counts'], 'cases_attempted': len(rows),
        'cupti_compared': sum('cupti_seconds' in r for r in rows),
        'model_complete': sum(r['stages']['model']['status'] == 'complete' for r in rows),
        'scope': 'explicit cases only; unmapped inventory rows are not executed or successful'})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--tilesight-source-root', required=True)
    parser.add_argument('--case', action='append')
    parser.add_argument('--model-only', action='store_true')
    parser.add_argument('--expected-uuid')
    parser.add_argument('--expected-sm-clock', type=int)
    parser.add_argument('--expected-mem-clock', type=int)
    parser.add_argument('--ncu', default='ncu')
    parser.add_argument('--nsys', default='nsys')
    parser.add_argument('--captures', type=int, default=20)
    parser.add_argument('--warmup', type=int, default=5)
    parser.add_argument('--timeout', type=int, default=1800)
    parser.add_argument('--replay-mode', choices=('application', 'kernel'), default='application')
    parser.add_argument('--cache-control', choices=('none', 'all'), default='none')
    args = parser.parse_args()
    if not args.model_only and not args.expected_uuid:
        parser.error('runtime batch requires explicit --expected-uuid')
    args.output = args.output.resolve()
    if ROOT in args.output.parents or args.output == ROOT:
        parser.error('output must be outside the suite')
    suite, _ = load_suite()
    selected = [case for case in suite['cases'] if args.case is None or case['id'] in args.case]
    if args.case and set(args.case) != {case['id'] for case in selected}:
        parser.error('unknown case id')
    args.output.mkdir(parents=True, exist_ok=False)
    inventory = build_inventory()
    write_json(args.output / 'inventory.json', inventory)
    write_json(args.output / 'batch-request.json', {key: str(value) if isinstance(value, Path) else value
                                                 for key, value in vars(args).items()})
    temporary = args.output / 'tmp'
    temporary.mkdir()
    env = {**os.environ, 'PYTHONDONTWRITEBYTECODE': '1', 'TILELANG_DISABLE_CACHE': '1',
           'TMPDIR': str(temporary), 'CUDA_VISIBLE_DEVICES': args.expected_uuid or '',
           'PYTHONPATH': os.pathsep.join((str(ROOT.parents[1]), str(ROOT.parents[1] / 'src'),
                        str(ROOT.parents[1] / 'runtime' / 'src'), os.environ.get('PYTHONPATH', '')))}
    if args.expected_uuid:
        os.environ['CUDA_VISIBLE_DEVICES'] = args.expected_uuid
    rows = []
    for case in selected:
        directory = args.output / case['id']
        directory.mkdir()
        try:
            row = run_case(case, args, directory, env)
        except Exception as error:
            write_json(directory / 'batch-interrupted.json', {'error': str(error), 'type': type(error).__name__})
            if (directory / 'case-result.json').is_file():
                interrupted = json.loads((directory / 'case-result.json').read_text())
                interrupted['batch_stop'] = {'error': str(error), 'type': type(error).__name__}
                rows.append(interrupted)
                save_summary(args.output, rows, inventory)
            raise  # busy device or incidental failure is not silently skipped
        write_json(directory / 'case-result.json', row)
        rows.append(row)
        save_summary(args.output, rows, inventory)
        print(json.dumps({'case': case['id'], 'stages': {k: v['status'] for k, v in row['stages'].items()}}), flush=True)


if __name__ == '__main__':
    main()
