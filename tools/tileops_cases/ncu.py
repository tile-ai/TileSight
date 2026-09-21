"""Explicit-case NCU bridge; existing model/runtime own analysis and reports."""
import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path


class DeviceConditionError(ValueError):
    """A collection condition changed; the batch must stop, not retry elsewhere."""


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def prepare(args):
    from tools.tileops_cases.run import find_case
    from tilesight_tilelang_runtime.joint import prepare_manifest
    from tilesight_for_tilelang.model.api import prepare_source_file, profile_prepared_source
    case, _ = find_case(args.case)
    directory = args.output.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    entry = {'file': str(Path(__file__).with_name('source_entry.py').resolve()), 'function': 'source_case',
             'factory_args': {'case_id': case['id'], **case['input_values']}, 'specialization': {},
             'kernel_id': case['id'], 'input_values': case['input_values'],
             'target': {'kind': 'cuda', 'arch': case['target']['architecture']},
             'tilesight_source_root': args.tilesight_source_root}
    write(directory / 'entry.json', entry)
    prepared = prepare_source_file(**entry)
    write(directory / 'manifest.json', prepare_manifest(entry, prepared=prepared))
    profile = profile_prepared_source(prepared, tilesight_source_root=args.tilesight_source_root)
    payload = profile.payload()
    write(directory / 'profile.json', payload)
    if payload['status'] != 'complete':
        write(directory / 'result.json', {'status': payload['status'], 'case_id': case['id']})
        raise ValueError('model incomplete; runtime stages blocked_by_model')
    actual = payload['results']['kernel_body_latency']['seconds']
    expected = None
    if not isinstance(actual, (int, float)) or not math.isfinite(actual) or actual <= 0:
        raise ValueError('model did not produce finite positive latency')
    if args.baseline:
        expected = read(args.baseline / 'profile.json')['results']['kernel_body_latency']['seconds']
        if actual != expected:
            raise ValueError(f'file-entry baseline differs: {actual} != {expected}')
    prim = prepared.capture.source_prim_func
    sha = hashlib.sha256(prim.script().encode()).hexdigest()
    (directory / 'kernel.tir.txt').write_text(prim.script(), encoding='utf-8')
    if args.baseline and sha != read(args.baseline / 'result.json')['identity']['primfunc_sha256']:
        raise ValueError('file-entry high-level TIR differs from original suite')
    write(directory / 'baseline-check.json', {'status': 'complete', 'original_seconds': expected,
          'file_entry_seconds': actual, 'primfunc_sha256': sha,
          'original_result': str((args.baseline / 'result.json').resolve()) if args.baseline else None})
    from tools.tileops_cases.core import identity, verify_snapshot
    write(directory / 'result.json', {'status': 'complete', 'case_id': case['id'],
          'latency': payload['results']['kernel_body_latency'],
          'identity': identity(case, verify_snapshot(), prim.script()), 'profile_path': 'profile.json'})


def configuration(jit, case):
    jit.target = {'kind': 'cuda', 'arch': case['target']['architecture']}
    values = {key: getattr(jit, key) for key in ('out_idx', 'execution_backend', 'target',
              'target_host', 'pass_configs', 'compile_flags')}
    # Stock JIT values are JSON primitives/StrEnums. Reject unsupported objects.
    return json.loads(json.dumps(values))


def runtime_state(directory, warmup, *, prepared=None, manifest=None):
    import torch
    from tilesight_for_tilelang.model.api import prepare_source_file
    from tilesight_tilelang_runtime.joint import prepare_manifest
    from tools.tileops_cases.run import find_case
    from tools.tileops_cases.inputs import generate_inputs
    from tools.tileops_cases.fixture_values import launch_arguments, launch_buffer_copy
    from tilesight_for_tilelang.model.work.source import resolve_source_dimension
    entry = read(directory / 'entry.json')
    case, _ = find_case(entry['factory_args']['case_id'])
    prepared = prepared if prepared is not None else prepare_source_file(**entry)
    current_manifest = prepare_manifest(entry, prepared=prepared)
    from tilesight_tilelang_runtime.source_identity import identity_view
    from tilesight_for_tilelang.contracts import canonical_json
    manifest = manifest if manifest is not None else read(directory / 'manifest.json')
    if canonical_json(identity_view(current_manifest)) != canonical_json(identity_view(manifest)):
        raise ValueError('runtime source manifest differs from prepared source')
    prim = prepared.capture.source_prim_func
    jit = getattr(prepared.builder, 'runtime_builder', prepared.builder)
    if hashlib.sha256(prim.script().encode()).hexdigest() != read(directory / 'baseline-check.json')['primfunc_sha256']:
        raise ValueError('runtime TIR changed after pure baseline check')
    from tilesight_for_tilelang.model.frontend.capture import compiler_identity
    from tilesight_tilelang_runtime.source_identity import compiled_driver_options
    from tools.capture.source_driver_contract import compile_captured_source
    options = compiled_driver_options(manifest)
    compiled = compile_captured_source(prim, manifest, out_idx=jit.out_idx,
                                       execution_backend=jit.execution_backend)
    resolved_options = {'target': str(compiled.target),
                        'execution_backend': compiled.execution_backend}
    functions = compiled.artifact.device_mod.functions
    symbols = sorted(str(fn.attrs['global_symbol']) for _, fn in functions.items()
                     if fn.attrs is not None and 'global_symbol' in fn.attrs)
    if len(symbols) != 1:
        raise ValueError(f'need exactly one exported device symbol, got {symbols}')
    buffers = generate_inputs(case, torch.device('cuda', 0))
    returned = None
    for _ in range(max(1, warmup)):
        inputs = launch_arguments(case, prim, compiled.out_idx, launch_buffer_copy(case, buffers))
        returned = compiled(*inputs)
    inputs = launch_arguments(case, prim, compiled.out_idx, launch_buffer_copy(case, buffers))
    torch.cuda.synchronize()
    outputs = list(returned) if isinstance(returned, (tuple, list)) else [returned]
    output_positions = list(compiled.out_idx)
    if len(outputs) != len(output_positions):
        raise ValueError('compiled output count differs from out_idx')
    by_position = dict(zip(output_positions, outputs))
    iterator = iter(inputs)
    bindings = prepared.parameters
    scalar_bindings = {row['identity'][1]: row['value'] for row in manifest['bound_inputs']['external_bindings']
                       if row['identity'][0] == 'parameter'}
    specs = []
    for index, parameter in enumerate(prim.params):
        if parameter not in prim.buffer_map:
            name = str(parameter.name)
            if index not in scalar_bindings:
                raise ValueError('unresolved scalar ABI parameter: ' + name)
            actual = next(iterator)
            if canonical_json(actual) != canonical_json(scalar_bindings[index]):
                raise ValueError('actual scalar differs from recorded binding: ' + name)
            specs.append({'parameter_index': index, 'name': name, 'kind': 'scalar',
                          'value': actual, 'origin': 'explicit runtime scalar'})
            continue
        buffer = prim.buffer_map[parameter]
        tensor = by_position[index] if index in by_position else next(iterator)
        shape = [resolve_source_dimension(str(dim), bindings) for dim in buffer.shape]
        if list(tensor.shape) != shape or str(tensor.dtype).removeprefix('torch.') != str(buffer.dtype):
            raise ValueError('actual runtime buffer differs from source: ' + str(buffer.name))
        specs.append({'parameter_index': index, 'name': str(buffer.name), 'kind': 'buffer',
                      'shape': list(tensor.shape), 'dtype': str(buffer.dtype),
                      'strides': list(tensor.stride()), 'offset': tensor.storage_offset(),
                      'role': 'output' if index in by_position else 'input'})
    if next(iterator, None) is not None:
        raise ValueError('unmapped actual input tensor')
    props = torch.cuda.get_device_properties(0)
    uuid = str(props.uuid)
    if not uuid.startswith('GPU-'):
        uuid = 'GPU-' + uuid
    environment = subprocess.check_output(['nvidia-smi', '--id=' + uuid,
        '--query-gpu=name,uuid,clocks.current.sm,clocks.current.memory,driver_version',
        '--format=csv,noheader,nounits'], text=True).strip()
    runtime = {'target_symbol': symbols[0], 'inputs': specs, 'compile_options': options,
               'compiler_identity': compiler_identity(),
               'resolved_compile_options': resolved_options,
        'case_input_recipe': case['inputs'], 'input_values': case['input_values'],
        'runtime_scalars': case.get('runtime_scalars', {}),
        'input_reset_policy': {'reset_each_launch': case.get('requires_reset_before_each_launch', False),
                               'mutated_inputs': case.get('mutated_inputs', []),
                               'capture_copies_prepared_before_profiler_start': True},
               'device_uuid': uuid, 'device_name': props.name, 'sm_count': props.multi_processor_count,
               'environment': environment}
    return compiled, inputs, runtime


def probe(args):
    check_device(args)
    _, _, state = runtime_state(args.output, args.warmup)
    write(args.output / 'runtime.json', state)
    write(args.output / 'compile-options.json', state['compile_options'])


def driver(args):
    check_device(args)
    import torch
    import tilelang
    from tilesight_tilelang_runtime.contracts import artifact, write_json
    from tilesight_tilelang_runtime.joint import prepare_manifest
    from tilesight_for_tilelang.model.api import prepare_source_file
    from tilesight_tilelang_runtime.source_identity import receipt_identity_fields, identity_view
    directory = args.output
    entry = read(directory / 'entry.json')
    prepared = prepare_source_file(**entry)
    manifest = prepare_manifest(entry, prepared=prepared)
    if identity_view(manifest) != identity_view(read(directory / 'manifest.json')):
        raise ValueError('driver source manifest differs from prepared source')
    compiled, inputs, state = runtime_state(directory, args.warmup, prepared=prepared, manifest=manifest)
    expected = read(directory / 'runtime.json')
    for field in ('target_symbol', 'inputs', 'compile_options', 'case_input_recipe',
                  'input_values', 'runtime_scalars', 'input_reset_policy', 'device_uuid', 'device_name', 'sm_count', 'resolved_compile_options'):
        if state[field] != expected[field]:
            raise ValueError('driver runtime identity changed: ' + field)
    write_json(args.receipt, {**receipt_identity_fields(manifest),
        'device_uuid': state['device_uuid'], 'device_name': state['device_name'],
        'sm_count': state['sm_count'], 'warmup': args.warmup, 'target_calls': 1,
        'tilelang_version': tilelang.__version__, 'environment': state['environment'],
        'runtime_inputs': state['inputs'], 'runtime_compile_options': state['compile_options'],
        'runtime_compiler_identity': state['compiler_identity'],
        'resolved_compile_options': state['resolved_compile_options'],
        'compile_options_artifact': artifact(directory / 'compile-options.json'),
        'case_input_recipe': state['case_input_recipe'], 'input_values': state['input_values'],
        'runtime_scalars': state['runtime_scalars'], 'input_reset_policy': state['input_reset_policy'],
        'correctness_validation': 'not_run; original deterministic fixture, not a numerical accuracy gate'})
    torch.cuda.cudart().cudaProfilerStart()
    try:
        compiled(*inputs)
        torch.cuda.synchronize()
    finally:
        torch.cuda.cudart().cudaProfilerStop()


def check_device(args):
    if not args.expected_uuid or os.environ.get('CUDA_VISIBLE_DEVICES') != args.expected_uuid:
        raise DeviceConditionError('runtime requires explicit UUID and matching CUDA_VISIBLE_DEVICES')
    try:
        raw = subprocess.check_output(['nvidia-smi', '--id=' + args.expected_uuid,
            '--query-gpu=uuid,clocks.current.sm,clocks.current.memory', '--format=csv,noheader,nounits'], text=True)
        uuid, sm, mem = [field.strip() for field in raw.strip().split(',')]
        sm, mem = int(sm), int(mem)
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        raise DeviceConditionError('device condition query failed') from error
    if uuid != args.expected_uuid:
        raise DeviceConditionError('device UUID differs')
    for observed, expected in ((sm, args.expected_sm_clock), (mem, args.expected_mem_clock)):
        if expected is not None and observed != expected:
            raise DeviceConditionError('device frequency differs from requested condition')


def capture(args):
    from tilesight_tilelang_runtime.collect import capture as collect
    from tilesight_tilelang_runtime.contracts import artifact
    from tilesight_tilelang_runtime.joint import run_joint
    from tilesight_tilelang_runtime.report import build_report, export_report
    state = read(args.output / 'runtime.json')
    if state.get('input_reset_policy', {}).get('reset_each_launch') and args.replay_mode != 'application':
        raise ValueError('in-place fixtures require application replay with pristine inputs each launch')
    if state['device_uuid'] != args.expected_uuid:
        raise ValueError('probe UUID differs from capture request')
    receipt = args.output.resolve() / 'receipt.json'
    command = [sys.executable, '-m', 'tools.tileops_cases.ncu', 'driver', '--output', str(args.output.resolve()),
               '--receipt', str(receipt), '--warmup', str(args.warmup), '--expected-uuid', args.expected_uuid]
    for name in ('expected_sm_clock', 'expected_mem_clock'):
        if getattr(args, name) is not None:
            command += ['--' + name.replace('_', '-'), str(getattr(args, name))]
    request = {'schema_version': 'tilesight-ncu-request/v2',
        'target': {'symbol': state['target_symbol'], 'name_base': 'function', 'launch_skip': 0},
        'device': {'uuid': args.expected_uuid},
        'capture': {'profile_from_start': 'off', 'replay_mode': args.replay_mode,
                    'cache_control': args.cache_control, 'clock_control': 'none', 'warmup': args.warmup},
        'source_manifest': read(args.output / 'manifest.json'), 'driver_receipt_path': str(receipt),
        'driver_runtime': {'inputs': state['inputs'], 'compile_options': state['compile_options'],
                          'compile_options_sha256': artifact(args.output / 'compile-options.json')['sha256']},
        'command': command}
    observation = collect(request, args.output / 'capture', ncu=args.ncu, timeout=args.timeout)
    export_report(build_report(observation), args.output / 'runtime-report')
    if observation['status'] == 'failed':
        raise ValueError('NCU capture failed; inspect retained observation/collector logs')
    joint = run_joint(observation, read(args.output / 'entry.json'))
    write(args.output / 'joint.json', joint)
    export_report(build_report(observation, joint), args.output / 'joint-report')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('prepare', 'probe', 'driver', 'capture'))
    parser.add_argument('--case')
    parser.add_argument('--baseline', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--tilesight-source-root')
    parser.add_argument('--receipt')
    parser.add_argument('--warmup', type=int, default=5)
    parser.add_argument('--expected-uuid')
    parser.add_argument('--expected-sm-clock', type=int)
    parser.add_argument('--expected-mem-clock', type=int)
    parser.add_argument('--ncu', default='ncu')
    parser.add_argument('--timeout', type=int, default=1800)
    parser.add_argument('--replay-mode', choices=('application', 'kernel'), default='application')
    parser.add_argument('--cache-control', choices=('none', 'all'), default='none')
    args = parser.parse_args()
    if args.warmup < 1:
        parser.error('warmup must be >=1')
    try:
        {'prepare': prepare, 'probe': probe, 'driver': driver, 'capture': capture}[args.mode](args)
    except DeviceConditionError as error:
        write(args.output / 'stop.json', {'code': 'DEVICE_CONDITION_FAILED',
              'stage': args.mode, 'message': str(error)})
        raise SystemExit(2) from error


if __name__ == '__main__':
    main()
