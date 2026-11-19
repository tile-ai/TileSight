"""Resolve centrally maintained kernel declarations and explicit case parameters.

The expanded case is the existing executor contract. No defaults, dispatch or
autotuning are performed here. The legacy baseline stays readable as v1.
"""
from copy import deepcopy
from collections import Counter

V2 = 'tileops-explicit-cases/v2'


def catalog_files(root):
    from .core import load_yaml
    files = [root / 'cases.yaml', root / 'snapshot.json']
    if load_yaml(files[0]).get('schema_version') == V2:
        files += [root / 'kernels.yaml', root / 'environment.yaml']
    if (root / 'op_scenarios.yaml').is_file():
        files.append(root / 'op_scenarios.yaml')
    return files


def read_catalog(root, snapshot=None):
    from .core import inside, load_yaml, symbol_exists
    suite = load_yaml(root / 'cases.yaml')
    if suite.get('schema_version') != V2:
        return suite
    definitions = load_yaml(root / 'kernels.yaml')
    environment = load_yaml(root / 'environment.yaml')
    if definitions.get('schema_version') != 'tileops-kernels/v1':
        raise ValueError('unsupported kernel catalog schema')
    if environment.get('schema_version') != 'tileops-environment/v1':
        raise ValueError('unsupported environment schema')
    if not isinstance(environment.get('python'), str) or not environment['python']:
        raise ValueError('environment requires a Python constraint')
    packages = environment.get('packages')
    if not isinstance(packages, dict) or not packages or any(
            not isinstance(k, str) or not isinstance(v, str) or not v for k, v in packages.items()):
        raise ValueError('environment requires explicit package constraints')
    kernels = {}
    for definition in definitions['kernels']:
        key = definition['id']
        if not isinstance(key, str) or not key or key in kernels:
            raise ValueError('kernel id must be nonempty and unique')
        if set(definition) - {'id', 'op', 'kernel', 'builder', 'status', 'planning'}:
            raise ValueError('kernel declaration contains unsupported fields')
        status = definition.get('status', 'configured')
        if status not in ('configured', 'pending_configuration', 'reusable_base', 'torch_fallback'):
            raise ValueError('unknown kernel inventory status')
        if status != 'configured' and not definition.get('planning', {}).get('reason'):
            raise ValueError('unconfigured kernel requires a planning reason')
        builder = definition.get('builder', {})
        if set(builder) - {'path', 'symbol', 'form', 'shim', 'registration', 'result_path'}:
            raise ValueError('kernel builder cannot contain case parameters or defaults')
        registration = builder.get('registration')
        if (builder.get('shim') in ('registered_static_body', 'registered_source_body')) != (registration is not None):
            raise ValueError('static body registration must match its builder shim')
        if registration is not None and set(registration) != {'body', 'registry'}:
            raise ValueError('registration requires exactly body and registry references')
        if snapshot is not None:
            refs = [definition['kernel'], *([builder] if builder else []), *(registration or {}).values()]
            for ref in refs:
                path = inside(root / snapshot['source_root'], ref['path'])
                if ref['path'] not in snapshot['files'] or not symbol_exists(path, ref['symbol']):
                    raise ValueError(f'unknown kernel catalog source symbol: {ref}')
        kernels[key] = definition
    expanded = []
    for case in suite['cases']:
        if any(k in case for k in ('kernel', 'builder', 'op')):
            raise ValueError('case must reference kernel_id, not override its declaration')
        if set(case) - {'id', 'kernel_id', 'factory_arguments', 'tir_arguments',
                        'record_arguments', 'selection', 'target', 'applicability', 'device_kernel',
                        'inputs', 'outputs', 'input_values', 'input_value_sources', 'runtime_scalars',
                        'requires_reset_before_each_launch', 'mutated_inputs', 'out_idx', 'notes', 'skip'}:
            raise ValueError('unsupported case configuration field')
        if 'device_kernel' in case and (not isinstance(case['device_kernel'], str) or not case['device_kernel'].strip()):
            raise ValueError('device_kernel requires an explicit nonempty lowered symbol')
        key = case.get('kernel_id')
        if key not in kernels:
            raise ValueError(f'unknown kernel_id: {key}')
        if not isinstance(case.get('factory_arguments'), dict) or not isinstance(case.get('tir_arguments'), dict):
            raise ValueError('case requires explicit factory_arguments and tir_arguments')
        if 'skip' in case and (not isinstance(case['skip'], dict) or
                set(case['skip']) != {'reason', 'issue'} or
                any(not isinstance(v, str) or not v.strip() for v in case['skip'].values())):
            raise ValueError('skip requires a nonempty reason and issue reference')
        row = deepcopy(case)
        definition = kernels[key]
        if definition.get('status', 'configured') != 'configured' or not definition.get('builder'):
            raise ValueError(f'case references an unconfigured kernel: {key}')
        row.update(op=definition['op'], kernel=deepcopy(definition['kernel']))
        builder = deepcopy(definition['builder'])
        arguments = row.pop('factory_arguments')
        registration = builder.pop('registration', None)
        if registration is not None:
            if builder.get('shim') == 'registered_source_body':
                if set(arguments) != {'arguments', 'body_configuration'}:
                    raise ValueError('source body case cannot override factory or registration identity')
                arguments = dict(factory={k: builder[k] for k in ('path', 'symbol')},
                                 **registration, **arguments)
            else:
                arguments = dict(factory={k: builder[k] for k in ('path', 'symbol')},
                                 **registration, arguments=arguments)
        builder.update(arguments=arguments, tir_arguments=row.pop('tir_arguments'))
        if 'record_arguments' in row:
            builder['record_arguments'] = row.pop('record_arguments')
        row['builder'] = builder
        expanded.append(row)
    return {**suite, 'schema_version': 'tileops-explicit-cases/v1',
            'catalog_schema_version': V2, 'environment': environment, 'cases': expanded,
            'inventory_summary': dict(declarations=len(kernels),
                                      status=dict(Counter(d.get('status', 'configured') for d in kernels.values())))}
