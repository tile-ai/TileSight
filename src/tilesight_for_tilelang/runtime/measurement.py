"""Build the same NCU driver request for API, examples, and catalog scans."""
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import sys


def measurement_request(prepared, directory, *, device_uuid, warmup=1,
                        metric_profile='joint', metric_chip=None, environment=None,
                        capture_options=None, gpu_wait_seconds=120, gpu_poll_seconds=2):
    from .. import ncu
    prepared.validate(prepared.request)
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    entry = asdict(prepared.request)
    def write(name, data):
        (directory / name).write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf-8')
    write('entry.json', entry)
    source = prepared.captured.kernel_source
    (directory / 'model-kernel.cu').write_text(source, encoding='utf-8', newline='')
    write('admission.json', dict(policy='single_capture_fixed_runtime_recipe/v2',
        request_sha256=hashlib.sha256(json.dumps(entry, sort_keys=True).encode()).hexdigest(),
        planned_sha256=prepared.captured.planned_sha256,
        kernel_source_sha256=hashlib.sha256(source.encode()).hexdigest(),
        prediction_scope=dict(prepared.captured.selection), execution_input=prepared.execution_input))
    capture = dict(cache_control='none', clock_control='none', replay_mode='application',
                   profile_from_start='off', warmup=warmup)
    capture.update(capture_options or {})
    if capture['warmup'] != warmup:
        raise ValueError('capture warmup must match driver warmup')
    receipt = directory / 'receipt.json'
    env = dict(PYTHONPATH=os.pathsep.join([str(Path(__file__).resolve().parents[2]),
                                         os.environ.get('PYTHONPATH', '')]))
    env.update(environment or {})
    request = dict(schema_version=ncu.REQUEST_SCHEMA,
        target=dict(symbol=prepared.captured.device.symbol, name_base='function', launch_skip=0),
        device=dict(uuid=device_uuid), capture=capture,
        command=[sys.executable, '-m', 'tilesight_for_tilelang.driver', '--entry', str(directory / 'entry.json'),
                 '--receipt', str(receipt), '--warmup', str(warmup),
                 '--admission-status', str(directory / 'gpu-admission.json')],
        environment=env, driver_receipt_path=str(receipt), metric_profile=metric_profile)
    request['gpu_admission'] = dict(wait_seconds=gpu_wait_seconds, poll_seconds=gpu_poll_seconds,
                                   status_path=str(directory / 'gpu-admission.json'))
    if metric_chip:
        request['device']['metric_chip'] = metric_chip
    return request
