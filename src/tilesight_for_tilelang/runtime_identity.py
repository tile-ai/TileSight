"""Detached runtime association facts; no source semantic parsing."""
import hashlib
import json

INPUT_POLICY = 'bindings-or-zero/v1'


def bindings_digest(bindings):
    return hashlib.sha256(json.dumps(dict(bindings), sort_keys=True,
        separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def capture_identity(kernel, captured, launch):
    issues = []
    try:
        input_digest = bindings_digest(kernel.bindings)
    except (TypeError, ValueError) as error:
        input_digest = None
        issues.append('runtime input identity unavailable: ' + str(error))
    return dict(kernel_symbol=captured.device.symbol, prediction_scope=dict(captured.selection),
        kernel_source_sha256=hashlib.sha256(captured.kernel_source.encode()).hexdigest(),
        planned_ir_sha256=captured.planned_sha256, target_arch=captured.target_arch,
        pass_configs=dict(captured.pass_configs), compiler=dict(captured.compiler),
        grid=[n for _, n in launch.grid], block=list(captured.device.threads),
        dynamic_shared_bytes=captured.device.dynamic_shared_bytes,
        bindings_digest=input_digest, input_policy=INPUT_POLICY, issues=issues)


def association_problems(identity, observation, sm_count):
    from .ncu import metric
    issues = []
    receipt = observation.get('provenance', {}).get('driver_receipt', {})
    if not identity:
        return ['staged capture identity unavailable']
    issues.extend(identity.get('issues', ()))
    if observation.get('launch', {}).get('Kernel Name') != identity['kernel_symbol']:
        issues.append('kernel symbol mismatch')
    for kind in ('grid', 'block'):
        actual = [metric(observation, kind + '_' + axis) for axis in 'xyz']
        if any(n is None for n in actual) or actual != identity[kind]:
            issues.append(kind + ' XYZ missing or mismatched')
    for key in ('kernel_source_sha256', 'target_arch', 'pass_configs', 'bindings_digest', 'input_policy'):
        if identity.get(key) is None or key not in receipt or receipt[key] != identity[key]:
            issues.append('driver ' + key + ' missing or mismatched')
    dynamic = metric(observation, 'smem_dynamic')
    if identity['dynamic_shared_bytes'] is None or dynamic != identity['dynamic_shared_bytes']:
        issues.append('dynamic shared memory missing or mismatched')
    if metric(observation, 'sm_count') != sm_count:
        issues.append('device SM count missing or mismatched')
    cluster = metric(observation, 'cluster_size')
    if cluster not in (None, 0, 1):
        issues.append('cluster launch unsupported')
    requested_uuid = observation.get('request', {}).get('device', {}).get('uuid')
    if not requested_uuid or receipt.get('device_uuid') != requested_uuid:
        issues.append('driver device UUID missing or mismatched')
    return issues
