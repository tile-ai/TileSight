"""Run explicit source-pinned cases, never Op.forward or automatic dispatch.

Use `python -m tools.tileops_cases.run --help` from the repository root.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

from .core import ROOT, build_source, identity, load_suite, profile_case


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False,
                                    allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def error_payload(error, boundary):
    result = {'boundary': boundary, 'exception_type': type(error).__name__,
              'message': str(error), 'traceback': traceback.format_exc()}
    if callable(getattr(error, 'payload', None)):
        result['source_error'] = error.payload()
    return result


def find_case(case_id):
    suite, snapshot = load_suite()
    matches = [case for case in suite['cases'] if case['id'] == case_id]
    if len(matches) != 1:
        raise ValueError(f'unknown explicit case: {case_id}')
    return matches[0], snapshot


def model_worker(args):
    boundary = 'case.validate'
    result = {'status': 'failed', 'case_id': args.case, 'mode': 'model'}
    try:
        case, snapshot = find_case(args.case)
        boundary = 'source.get_tir'
        jit, prim = build_source(case)
        script = prim.script()
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / 'kernel.tir.txt').write_text(script, encoding='utf-8')
        result['identity'] = identity(case, snapshot, script)
        boundary = 'model.profile_source_primfunc'
        profile = profile_case(case, prim, args.tilesight_source_root, builder=jit,
                               analysis_path=getattr(args, 'analysis_path', None))
        write_json(args.output / 'profile.json', profile)
        result.update(status=profile['status'], latency=profile['results']['kernel_body_latency'],
                      profile_path='profile.json')
    except Exception as error:
        result['error'] = error_payload(error, boundary)
    write_json(args.output / 'result.json', result)
    return 0 if result['status'] == 'complete' else 1


def device_conditions(torch, args, case):
    props = torch.cuda.get_device_properties(args.device)
    uuid = str(props.uuid)
    if not uuid.startswith('GPU-'):
        uuid = 'GPU-' + uuid
    if uuid != args.expected_uuid:
        raise ValueError(f'GPU UUID differs: {uuid} != {args.expected_uuid}')
    if props.name != case['target']['device_class'] or props.multi_processor_count != case['target']['sm_count']:
        raise ValueError('GPU class/SM count differs from explicit case target')
    query = subprocess.check_output([
        'nvidia-smi', '--id=' + uuid,
        '--query-gpu=uuid,name,clocks.sm,clocks.mem,driver_version',
        '--format=csv,noheader,nounits'], text=True).strip()
    fields = [field.strip() for field in query.split(',')]
    if len(fields) != 5 or fields[0] != uuid:
        raise ValueError('unexpected device query response')
    if args.expected_sm_clock is not None and int(fields[2]) != args.expected_sm_clock:
        raise ValueError('observed SM clock differs from requested capture condition')
    if args.expected_mem_clock is not None and int(fields[3]) != args.expected_mem_clock:
        raise ValueError('observed memory clock differs from requested capture condition')
    return {'uuid': uuid, 'name': props.name, 'sm_count': props.multi_processor_count,
            'sm_clock_mhz': int(fields[2]), 'memory_clock_mhz': int(fields[3]),
            'driver_version': fields[4], 'torch_version': torch.__version__}


def capture_worker(args):
    boundary = 'case.validate'
    result = {'status': 'failed', 'case_id': args.case, 'mode': 'cupti'}
    try:
        import torch
        from .inputs import generate_inputs
        from .fixture_values import launch_arguments

        if args.captures < 5 or args.warmup < 1:
            raise ValueError('capture needs >=5 launches and >=1 warmup')
        case, snapshot = find_case(args.case)
        torch.cuda.set_device(args.device)
        boundary = 'runtime.device_conditions'
        result['environment_before'] = device_conditions(torch, args, case)
        boundary = 'source.get_tir'
        jit, prim = build_source(case)
        expected = json.loads((args.model / 'result.json').read_text(encoding='utf-8'))
        current = identity(case, snapshot, prim.script())
        if expected.get('status') != 'complete' or current != expected.get('identity'):
            raise ValueError('model/capture source request identity differs')
        result['identity'] = current
        boundary = 'runtime.compile'
        # TileLang JITKernel.compile consumes self.target, not factory kwargs.
        # Bind the explicit test target rather than inheriting an auto target.
        jit.target = {'kind': 'cuda', 'arch': case['target']['architecture']}
        result['compile_target'] = dict(jit.target)
        # This is the only compilation call; it is never reachable from model mode.
        compiled = jit.compile(**case['builder']['tir_arguments'])
        if hashlib.sha256(compiled.prim_func.script().encode()).hexdigest() != current['primfunc_sha256']:
            raise ValueError('compiled high-level PrimFunc differs from modeled source')
        boundary = 'runtime.inputs'
        base = generate_inputs(case, torch.device('cuda', args.device))
        bytes_per_call = sum(t.numel() * t.element_size() for t in base)
        if bytes_per_call * args.captures > args.input_budget_bytes:
            raise MemoryError('requested disjoint input copies exceed capture budget')
        for _ in range(args.warmup):
            compiled(*launch_arguments(case, prim, compiled.out_idx, (t.clone() for t in base)))
        calls = [launch_arguments(case, prim, compiled.out_idx, (t.clone() for t in base)) for _ in range(args.captures)]
        torch.cuda.synchronize()
        boundary = 'runtime.cupti_capture'
        torch.cuda.cudart().cudaProfilerStart()
        try:
            for call in calls:
                compiled(*call)
            torch.cuda.synchronize()
        finally:
            torch.cuda.cudart().cudaProfilerStop()
        boundary = 'runtime.device_conditions'
        result['environment_after'] = device_conditions(torch, args, case)
        result.update(status='captured_pending_activity_validation', captures=args.captures,
                      warmup=args.warmup, cuda_events_used=False,
                      input_address_policy='disjoint_copies_of_fixed_cpu_seed_recipe',
                      input_bytes_per_call=bytes_per_call)
    except Exception as error:
        result['error'] = error_payload(error, boundary)
    write_json(args.output / 'capture.json', result)
    return 0 if result['status'] == 'captured_pending_activity_validation' else 1


def fresh_process(args, mode):
    destination = args.output.resolve()
    if destination == ROOT.resolve() or ROOT.resolve() in destination.parents:
        raise ValueError('output must be outside the source suite')
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        raise FileExistsError('output directory must be empty; previous evidence is never overwritten')
    command = [sys.executable, '-m', 'tools.tileops_cases.run', '_' + mode,
               '--case', args.case, '--output', str(args.output.resolve())]
    env = os.environ.copy()
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    env['TILELANG_DISABLE_CACHE'] = '1'
    env['PYTHONPATH'] = str(ROOT.parents[1] / 'src') + os.pathsep + env.get('PYTHONPATH', '')
    if mode == 'model':
        env['CUDA_VISIBLE_DEVICES'] = ''
        if getattr(args, 'analysis_path', None) is not None:
            command += ['--analysis-path', args.analysis_path]
        if args.tilesight_source_root:
            command += ['--tilesight-source-root', args.tilesight_source_root]
    else:
        command += ['--model', str(args.model.resolve()), '--device', str(args.device),
                    '--expected-uuid', args.expected_uuid, '--captures', str(args.captures),
                    '--warmup', str(args.warmup), '--input-budget-bytes', str(args.input_budget_bytes)]
        for flag, value in [('expected-sm-clock', args.expected_sm_clock), ('expected-mem-clock', args.expected_mem_clock)]:
            if value is not None:
                command += ['--' + flag, str(value)]
        command = [args.nsys, 'profile', '--trace=cuda', '--sample=none', '--cpuctxsw=none',
                   '--capture-range=cudaProfilerApi', '--capture-range-end=stop',
                   '--force-overwrite=false', '-o', str(args.output.resolve() / 'activity'), *command]
    started = time.time()
    try:
        with (args.output / 'worker.log').open('w', encoding='utf-8') as log:
            completed = subprocess.run(command, cwd=ROOT.parents[1], env=env, stdout=log,
                                       stderr=subprocess.STDOUT, timeout=args.timeout)
    except (OSError, subprocess.TimeoutExpired) as error:
        write_json(args.output / 'process.json', {
            'status': 'failed', 'command': command,
            'elapsed_seconds': time.time() - started,
            'error': error_payload(error, 'worker.process')})
        return 1
    write_json(args.output / 'process.json', {'command': command, 'returncode': completed.returncode,
                                             'elapsed_seconds': time.time() - started})
    if mode == 'capture' and completed.returncode == 0:
        try:
            return finish_comparison(args)
        except Exception as error:
            write_json(args.output / 'comparison.json', {
                'status': 'failed', 'error': error_payload(error, 'runtime.activity_validation')})
            return 1
    return completed.returncode


def finish_comparison(args):
    sys.path.insert(0, str(ROOT.parents[1] / 'src'))
    from tools.compare.cupti import read_cupti_kernel_statistics

    capture = json.loads((args.output / 'capture.json').read_text(encoding='utf-8'))
    for report in ('cuda_gpu_kern_sum', 'cuda_gpu_trace'):
        with (args.output / (report + '.csv')).open('w', encoding='utf-8') as output:
            subprocess.run([args.nsys, 'stats', '--report', report, '--format', 'csv',
                            str(args.output / 'activity.nsys-rep')], stdout=output, check=True)
    # No name guess: exactly one CUDA summary identity and the expected number
    # of matching Activity launches must be present in this isolated range.
    statistics = read_cupti_kernel_statistics(
        args.output / 'cuda_gpu_kern_sum.csv', args.output / 'cuda_gpu_trace.csv',
        expected_instances=capture['captures'])
    model = json.loads((args.model / 'result.json').read_text(encoding='utf-8'))
    seconds = model['latency']['seconds']
    if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError('model does not contain a positive single-kernel latency')
    write_json(args.output / 'comparison.json', {
        'status': 'compared', 'identity': capture['identity'],
        'model_seconds': seconds, 'cupti': dataclasses.asdict(statistics),
        'signed_error_percent': (seconds / statistics.median_s - 1) * 100,
        'scope': 'one explicit case; not a repository-wide precision gate'})
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('list', 'check', 'model', 'cupti', '_model', '_capture'))
    parser.add_argument('--case')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--tilesight-source-root')
    parser.add_argument('--analysis-path', choices=('middle-ir', 'high-ir', 'auto'))
    parser.add_argument('--model', type=Path)
    parser.add_argument('--nsys', default='nsys')
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--expected-uuid')
    parser.add_argument('--expected-sm-clock', type=int)
    parser.add_argument('--expected-mem-clock', type=int)
    parser.add_argument('--captures', type=int, default=20)
    parser.add_argument('--warmup', type=int, default=5)
    parser.add_argument('--input-budget-bytes', type=int, default=16 << 30)
    parser.add_argument('--timeout', type=float, default=900)
    args = parser.parse_args(argv)
    if args.mode in ('list', 'check'):
        suite, snapshot = load_suite()
        print(json.dumps({'snapshot': snapshot['id'], 'files': len(snapshot['files']),
                          'cases': [{'id': c['id'], 'op': c['op'], 'kernel': c['kernel']}
                                    for c in suite['cases']]}, ensure_ascii=False, indent=2))
        return 0
    if not args.case or args.output is None:
        parser.error('model/cupti require --case and --output')
    if args.mode in ('cupti', '_capture') and (args.model is None or not args.expected_uuid):
        parser.error('cupti requires --model and explicit --expected-uuid')
    if args.mode == '_model':
        return model_worker(args)
    if args.mode == '_capture':
        return capture_worker(args)
    return fresh_process(args, 'model' if args.mode == 'model' else 'capture')


if __name__ == '__main__':
    raise SystemExit(main())
