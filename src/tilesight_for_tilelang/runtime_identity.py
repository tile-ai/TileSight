"""Detached runtime association facts; no source semantic parsing."""
import hashlib
import json

INPUT_POLICY = 'bindings-or-zero/v1'


def input_policy(request):
    return 'runtime-recipes/v1' if getattr(request, 'runtime_inputs', None) else INPUT_POLICY


def bindings_digest(bindings):
    return hashlib.sha256(json.dumps(dict(bindings), sort_keys=True,
        separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def capture_identity(kernel, captured, launch, *, compile_flags=None, execution_input=None):
    issues = []
    try:
        input_digest = bindings_digest(kernel.bindings)
    except (TypeError, ValueError) as error:
        input_digest = None
        issues.append('runtime input identity unavailable: ' + str(error))
    identity = dict(kernel_symbol=captured.device.symbol, prediction_scope=dict(captured.selection),
        kernel_source_sha256=hashlib.sha256(captured.kernel_source.encode()).hexdigest(),
        planned_ir_sha256=captured.planned_sha256, target_arch=captured.target_arch,
        pass_configs=dict(captured.pass_configs), compiler=dict(captured.compiler),
        grid=[n for _, n in launch.grid], block=list(captured.device.threads),
        dynamic_shared_bytes=captured.device.dynamic_shared_bytes,
        cluster_dims=getattr(captured.device, 'cluster', None),
        cluster_launch=getattr(captured.device, 'cluster_launch', None),
        bindings_digest=input_digest, input_policy=input_policy(kernel), issues=issues)
    if execution_input is not None:
        identity['execution_input'] = execution_input
    if compile_flags is not None:
        identity['compile_flags'] = list(compile_flags)
    return identity


def association_problems(identity, observation, sm_count, *, cluster_accounting=None):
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
    from .runtime.provenance import compilation_association
    issues.extend(compilation_association(identity, receipt)[0])
    for key in ('target_arch', 'pass_configs', 'bindings_digest', 'input_policy'):
        if identity.get(key) is None or key not in receipt or receipt[key] != identity[key]:
            issues.append('driver ' + key + ' missing or mismatched')
    if 'compile_flags' in identity and receipt.get('compile_flags') != identity['compile_flags']:
        issues.append('driver compile_flags missing or mismatched')
    dynamic = metric(observation, 'smem_dynamic')
    if identity['dynamic_shared_bytes'] is None or dynamic != identity['dynamic_shared_bytes']:
        issues.append('dynamic shared memory missing or mismatched')
    if metric(observation, 'sm_count') != sm_count:
        issues.append('device SM count missing or mismatched')
    cluster = metric(observation, 'cluster_size')
    if cluster_accounting:
        from .semantics.program_binding.cluster import POLICY
        if (cluster_accounting.get('policy') != POLICY or
                tuple(identity.get('cluster_dims') or ()) != tuple(cluster_accounting['cluster_dims']) or
                tuple(identity['grid']) != tuple(cluster_accounting['physical_grid']) or
                cluster != cluster_accounting['cluster_size']):
            issues.append('physical cluster launch missing or mismatched')
    elif cluster not in (None, 0, 1):
        issues.append('cluster launch unsupported')
    requested_uuid = observation.get('request', {}).get('device', {}).get('uuid')
    if not requested_uuid or receipt.get('device_uuid') != requested_uuid:
        issues.append('driver device UUID missing or mismatched')
    return issues
