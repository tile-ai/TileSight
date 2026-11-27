"""Small explicit-case loader and direct source builder, independent of Op dispatch."""
from __future__ import annotations

import ast
import hashlib
import importlib
import inspect
import json
import math
import subprocess
import sys
from pathlib import Path

import yaml

from .fixture_values import finite, original_record, recipe_values, static_recipe, validate_fixture

ROOT = Path(__file__).resolve().parent


def digest(value):
    data = json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(',', ':'), allow_nan=False).encode()
    return hashlib.sha256(data).hexdigest()


def inside(root, relative):
    if not isinstance(relative, str) or Path(relative).is_absolute():
        raise ValueError('a relative source path is required')
    path = (root / relative).resolve()
    if root.resolve() not in path.parents:
        raise ValueError('path escaped source root')
    return path


def load_yaml(path):
    class UniqueLoader(yaml.SafeLoader):
        pass

    def mapping(loader, node, deep=False):
        value = {}
        for key_node, value_node in node.value:
            key = loader.construct_object(key_node, deep=deep)
            if key in value:
                raise ValueError(f'duplicate YAML key: {key}')
            value[key] = loader.construct_object(value_node, deep=deep)
        return value

    UniqueLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, mapping)
    return yaml.load(path.read_text(encoding='utf-8'), Loader=UniqueLoader)


def verify_snapshot(root=ROOT):
    metadata = json.loads((root / 'snapshot.json').read_text(encoding='utf-8'))
    if metadata.get('schema_version') != 'tileops-source-snapshot/v1':
        raise ValueError('unsupported snapshot schema')
    source = inside(root, metadata['source_root'])
    expected = metadata['files']
    actual = {p.relative_to(source).as_posix() for p in source.rglob('*')
              if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc'}
    if actual != set(expected):
        raise ValueError(f'snapshot file set changed: {sorted(actual ^ set(expected))}')
    for relative, sha in expected.items():
        if hashlib.sha256(inside(source, relative).read_bytes()).hexdigest() != sha:
            raise ValueError(f'snapshot bytes changed: {relative}')
    return metadata


def symbol_exists(path, symbol):
    nodes = ast.parse(path.read_text(encoding='utf-8')).body
    for name in symbol.split('.'):
        matches = [n for n in nodes if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == name]
        if len(matches) != 1:
            return False
        nodes = matches[0].body
    return True


def contiguous_strides(shape):
    result, stride = [], 1
    for size in reversed(shape):
        result.append(stride)
        stride *= size
    return list(reversed(result))


def case_coverage(case):
    return [{'op_id': case['op'], 'kernel': case['kernel']}, *case.get('coverage', ())]


def validate_case(case, snapshot, root=ROOT):
    if not isinstance(case.get('id'), str) or not case['id'] or '/' in case['id'] or '\\' in case['id']:
        raise ValueError('case requires a nonempty stable id without separators')
    for field in ('op', 'selection', 'target', 'applicability'):
        if not case.get(field):
            raise ValueError(f'missing case field: {field}')
    for spec in (case['kernel'], case['builder']):
        path = inside(root / snapshot['source_root'], spec['path'])
        if spec['path'] not in snapshot['files'] or not symbol_exists(path, spec['symbol']):
            raise ValueError(f'unknown source symbol: {spec}')
    for association in case.get('coverage', ()):
        spec = association['kernel']
        path = inside(root / snapshot['source_root'], spec['path'])
        if not association.get('op_id') or spec['path'] not in snapshot['files'] or not symbol_exists(path, spec['symbol']):
            raise ValueError('case coverage must reference an original kernel declaration')
    builder = case['builder']
    if builder['form'] not in ('jit', 'factory_to_jit'):
        raise ValueError('unsupported source form')
    if not isinstance(builder['arguments'], dict) or not isinstance(builder['tir_arguments'], dict):
        raise ValueError('builder arguments must be mappings')
    if builder['form'] == 'jit' and builder['arguments']:
        raise ValueError('direct JIT uses tir_arguments only')
    if builder.get('shim') not in (None, 'gelu_regcopy', 'registered_unary_regcopy', 'registered_body_factory', 'registered_static_body', 'registered_source_body'):
        raise ValueError('unknown fixture shim')
    if builder.get('shim') in ('registered_static_body', 'registered_source_body'):
        args = builder['arguments']
        if 'source_root' in args:
            raise ValueError('fixture cannot override selected source root')
        for ref in (args['factory'], args['body'], args['registry']):
            path = inside(root / snapshot['source_root'], ref['path'])
            if ref['path'] not in snapshot['files'] or not symbol_exists(path, ref['symbol']):
                raise ValueError('static body fixture must reference original snapshot symbols')
        if builder.get('shim') == 'registered_source_body':
            config = args.get('body_configuration', {})
            if not isinstance(config, dict) or set(config) - {'method', 'attributes', 'result_index', 'transforms'} or config.get('method') not in (
                    None, '_make_op_func', '_get_effective_op_func', '_alpha_op_func'):
                raise ValueError('unsupported original body-construction method')
            if not isinstance(config.get('attributes', {}), dict):
                raise ValueError('body attributes must be explicit')
            if config.get('method') is None and any(k in config for k in ('attributes', 'result_index')):
                raise ValueError('static body cannot have instance attributes or a result index')
            if 'result_index' in config and (type(config['result_index']) is not int or config['result_index'] < 0):
                raise ValueError('body result index must be a nonnegative integer')
            for ref in config.get('transforms', ()):
                path = inside(root / snapshot['source_root'], ref['path'])
                if ref['path'] not in snapshot['files'] or not symbol_exists(path, ref['symbol']):
                    raise ValueError('body transform must be an original source symbol')
            for value in config.get('attributes', {}).values():
                if isinstance(value, dict) and ('record' in value or 'enum' in value):
                    ref = value.get('record', value.get('enum'))
                    path = inside(root / snapshot['source_root'], ref['path'])
                    if ref['path'] not in snapshot['files'] or not symbol_exists(path, ref['symbol']):
                        raise ValueError('body attributes must reference the selected snapshot')
    elif builder.get('shim') and root.resolve() != ROOT.resolve():
        raise ValueError('legacy fixture shims require the baseline snapshot')
    if builder.get('shim') == 'registered_unary_regcopy':
        body = builder['arguments']
        body_path = inside(root / snapshot['source_root'], body['body_path'])
        if body['body_path'] not in snapshot['files'] or not symbol_exists(body_path, body['body_symbol']):
            raise ValueError('registered fixture body must be an original frozen source symbol')
    if builder.get('shim') == 'registered_body_factory':
        args = builder['arguments']
        refs = [args['factory'], args['body']['source'], *args['body'].get('transforms', ())]
        if args.get('broadcast_plan') is not None:
            refs.append(args['broadcast_plan'])
        for reference in refs:
            path = inside(root / snapshot['source_root'], reference['path'])
            if reference['path'] not in snapshot['files'] or not symbol_exists(path, reference['symbol']):
                raise ValueError('fixture body/factory must be an original frozen source symbol')
    for key, record in builder.get('record_arguments', {}).items():
        if key in builder['arguments']:
            raise ValueError('record argument must not overwrite a plain argument')
        path = inside(root / snapshot['source_root'], record['path'])
        if record['path'] not in snapshot['files'] or not symbol_exists(path, record['symbol']):
            raise ValueError('record type must be from original frozen source')
    names = set()
    for item in case['inputs']:
        if item['name'] in names:
            raise ValueError('duplicate input name')
        names.add(item['name'])
        shape = item['shape']
        if not shape or not all(type(n) is int and n > 0 for n in shape):
            raise ValueError('input shape must contain positive integers')
        if len(item['strides']) != len(shape) or not all(type(n) is int and n >= 0 for n in item['strides']):
            raise ValueError('invalid input strides')
        if type(item['offset']) is not int or item['offset'] < 0:
            raise ValueError('invalid storage offset')
        if type(item['seed']) is not int:
            raise ValueError('unsupported deterministic input recipe')
        if item['recipe'] == 'uniform' and (type(item.get('value')) not in (int, float, bool) or not finite(item['value']) or type(item['value']) is bool and item['dtype'] != 'bool'):
            raise ValueError('uniform recipe requires a finite numeric value')
        validate_fixture(item)
    scalars = case.get('runtime_scalars', {})
    reset = case.get('requires_reset_before_each_launch', False)
    mutated = case.get('mutated_inputs', [])
    if type(reset) is not bool or not isinstance(mutated, list) or any(name not in names for name in mutated):
        raise ValueError('input reset policy must name explicit input buffers')
    if reset != bool(mutated) or len(set(mutated)) != len(mutated):
        raise ValueError('in-place fixtures need an explicit nonempty unique mutated-input list')
    if reset and any(item.get('alias_of') for item in case['inputs']):
        raise ValueError('reset fixture cannot preserve an alias contract by independent copies')
    if any(type(index) is not int or index < 0 for index in builder.get('result_path', [])):
        raise ValueError('factory result path must contain nonnegative indices')
    if not isinstance(scalars, dict) or any(not finite(v) for v in scalars.values()):
        raise ValueError('runtime_scalars must contain finite explicit values')
    values = case.get('input_values', {})
    sources = case.get('input_value_sources', {})
    if set(values) != set(sources):
        raise ValueError('every explicit model value needs a matching runtime fixture source')
    by_name = {i['name']: i for i in case['inputs']}
    for name, value in values.items():
        origin = sources[name]
        if origin.get('kind') == 'shape':
            actual = by_name[origin['input']]['shape'][origin['axis']]
            agrees = type(value) is int and actual == value
        elif origin.get('kind') == 'scalar':
            declared = value.get('value') if isinstance(value, dict) and value.get('kind') == 'scalar' else value
            agrees = name in scalars and scalars[name] == declared
        elif origin.get('kind') == 'tensor_recipe':
            item = by_name[origin['input']]
            agrees = isinstance(value, dict) and value.get('shape') == item['shape']
            if agrees and value.get('kind') == 'uniform_tensor':
                agrees = item['recipe'] in ('uniform', 'ones', 'zeros') and next(recipe_values(item)) == value.get('value')
            elif agrees and value.get('kind') == 'recipe_tensor':
                static_recipe(case, name, value)
            elif agrees and value.get('kind') == 'tensor':
                supplied = value.get('values', [])
                agrees = isinstance(supplied, list) and len(supplied) == math.prod(item['shape']) and all(a == b for a, b in zip(supplied, recipe_values(item), strict=True))
            else:
                agrees = False
        else:
            raise ValueError('unsupported explicit input value source')
        if not agrees:
            raise ValueError(f'input_values and runtime recipe disagree: {name}')
    digest(case)  # Reject non-JSON/non-finite parameters before importing source.
    if 'outputs' in case:
        from .invocations.contracts import validate_outputs
        validate_outputs(case)


def load_suite(root=ROOT):
    from .catalog import read_catalog
    snapshot = verify_snapshot(root)
    suite = read_catalog(root, snapshot)
    if suite.get('schema_version') != 'tileops-explicit-cases/v1' or suite['snapshot'] != snapshot['id']:
        raise ValueError('case/snapshot schema or identity mismatch')
    resolution_keys = set()
    for resolution in suite.get('manifest_resolutions', ()):
        key = (resolution['op_id'], resolution['registration_key'])
        definition = resolution['definition']
        if key in resolution_keys or not resolution.get('evidence'):
            raise ValueError('source resolution needs unique identity and evidence')
        resolution_keys.add(key)
        path = inside(root / snapshot['source_root'], definition['path'])
        if definition['path'] not in snapshot['files'] or not symbol_exists(path, definition['symbol']):
            raise ValueError('source resolution must name an original source definition')
    ids = set()
    for case in suite['cases']:
        if case['id'] in ids:
            raise ValueError('duplicate case id')
        ids.add(case['id'])
        validate_case(case, snapshot, root)
    covered = {(ref['kernel']['path'], ref['kernel']['symbol'])
               for case in suite['cases'] for ref in case_coverage(case)}
    exclusions = set()
    for exclusion in suite.get('declaration_exclusions', ()):
        key = (exclusion['path'], exclusion['symbol'])
        if key in exclusions or key in covered:
            raise ValueError('excluded declaration is duplicated or has a case')
        exclusions.add(key)
        if exclusion.get('kind') not in ('abstract_abc', 'incomplete_protocol_base') or not exclusion.get('reason') or not exclusion.get('evidence'):
            raise ValueError('non-independent declaration requires audited classification and evidence')
        path = inside(root / snapshot['source_root'], exclusion['path'])
        if exclusion['path'] not in snapshot['files'] or not symbol_exists(path, exclusion['symbol']):
            raise ValueError('excluded declaration must name an original source definition')
    return suite, snapshot


def prepare_imports(root=ROOT):
    source = (root / 'sources' / 'src').resolve()
    for name, module in list(sys.modules.items()):
        if name == 'tileops' or name.startswith('tileops.'):
            filename = getattr(module, '__file__', None)
            if filename is None or source not in Path(filename).resolve().parents:
                raise RuntimeError(f'another TileOps is already loaded: {name}')
    sys.path.insert(0, str(source))
    return source


def resolve_symbol(spec, root=ROOT):
    source = prepare_imports(root)
    path = inside(root / 'sources', spec['path'])
    module_name = '.'.join(path.relative_to(source).with_suffix('').parts)
    module = importlib.import_module(module_name)
    if Path(module.__file__).resolve() != path:
        raise RuntimeError('imported module is not the frozen source file')
    obj = module
    for name in spec['symbol'].split('.'):
        if not name.isidentifier():
            raise ValueError('invalid source symbol')
        obj = getattr(obj, name)
    return obj


def find_jit(obj):
    seen = set()
    while id(obj) not in seen:
        seen.add(id(obj))
        if callable(getattr(obj, 'get_tir', None)):
            return obj
        if not hasattr(obj, '__wrapped__'):
            break
        obj = obj.__wrapped__
    raise TypeError('source builder did not expose a JIT get_tir object')


def build_source(case, root=ROOT):
    spec = case['builder']
    source = resolve_symbol(spec, root)
    if spec.get('shim'):
        from . import builders
        source = getattr(builders, spec['shim'])
        if spec['shim'] in ('registered_static_body', 'registered_source_body'):
            from functools import partial
            source = partial(source, source_root=root)
    if spec['form'] == 'factory_to_jit':
        try:
            find_jit(source)
        except TypeError:
            pass
        else:
            raise TypeError('factory_to_jit must not call a JIT as an ordinary factory')
        arguments = dict(spec['arguments'])
        arguments.update({name: original_record(record, root=root) for name, record in spec.get('record_arguments', {}).items()})
        inspect.signature(source).bind(**arguments)
        source = source(**arguments)
        from .fixture_values import select_factory_result
        source = select_factory_result(source, spec.get('result_path', ()))
    jit = find_jit(source)
    signature = getattr(jit, 'signature', None)
    if signature is None:
        signature = inspect.signature(jit.func)
    signature.bind(**spec['tir_arguments'])
    prim = jit.get_tir(**spec['tir_arguments'])
    return jit, prim


def adapter_revision(root=ROOT):
    result = subprocess.run(['git', '-C', str(root.parents[1]), 'rev-parse', 'HEAD'],
                            capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else None


def identity(case, snapshot, script, root=ROOT):
    from .catalog import catalog_files
    # A dirty tools worktree is identified by content as well as the base commit.
    tools_files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in sorted(ROOT.glob('*.py'))}
    payload = {'case': case, 'snapshot_id': snapshot['id'],
               'catalog_files': {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                 for p in catalog_files(root)},
               'snapshot_digest': digest(snapshot), 'tileops_revision': snapshot['commit'],
               'adapter_revision': adapter_revision(root), 'tools_files': tools_files,
               'primfunc_sha256': hashlib.sha256(script.encode()).hexdigest()}
    return {'digest': digest(payload), **payload}


def bindings(case, prim):
    """Values of symbolic shape variables and scalar parameters, from the case's explicit inputs."""
    values = {}
    for name, value in case.get('input_values', {}).items():
        if isinstance(value, int) and not isinstance(value, bool):
            values[name] = value
        elif isinstance(value, dict) and value.get('kind') == 'scalar' and type(value.get('value')) in (int, float):
            values[name] = value['value']
        elif isinstance(value, dict) and value.get('kind') == 'tensor' and 'values' in value:
            values[name] = list(value['values'])          # declared contents (offsets, block tables)
        elif isinstance(value, dict) and value.get('kind') == 'uniform_tensor' and 'value' in value:
            values[name] = {'fill': value['value']}
        elif isinstance(value, dict) and value.get('kind') == 'recipe_tensor':
            values[name] = list(recipe_values(static_recipe(case, name, value)))
        if (isinstance(value, dict) and value.get('kind') == 'scalar'
                and type(value.get('value')) in (int, float)
                and isinstance(value.get('parameter_index'), int)):
            index = value['parameter_index']
            if index < 0 or index >= len(prim.params):
                raise ValueError('scalar parameter_index is outside the PrimFunc ABI')
            parameter = prim.params[index]
            if prim.buffer_map.get(parameter) is not None:
                raise ValueError('scalar parameter_index names a buffer parameter')
            parameter_name = str(parameter.name)
            if values.setdefault(parameter_name, value['value']) != value['value']:
                raise ValueError('explicit scalar inputs disagree for ' + parameter_name)
            # Integer aliases also bind symbolic shapes. Floating scalars belong
            # only to their ABI parameter, not to an extra buffer-content entry.
            if type(value['value']) is float and parameter_name != name:
                values.pop(name)
    shapes = {spec['name']: spec['shape'] for spec in case.get('inputs', ())}
    for param in prim.params:
        buffer = prim.buffer_map.get(param)
        shape = None if buffer is None else shapes.get(str(buffer.name), shapes.get(str(param.name)))
        if shape is None or len(shape) != len(buffer.shape):
            continue
        for extent, value in zip(buffer.shape, shape):
            if not hasattr(extent, 'value') and type(extent).__name__ in ('Var', 'SizeVar'):
                if values.setdefault(str(extent.name), value) != value:
                    raise ValueError('inputs bind %s to %s and %s' % (extent.name, values[str(extent.name)], value))
    return values


def profile_case(case, jit, prim, tilesight_source_root=None, *, stop_after=None, pipeline_inner_loop_mode=None):
    from tilesight_for_tilelang import profile_primfunc
    return profile_primfunc(prim, target_arch=case['target']['architecture'],
                            pass_configs=dict(getattr(jit, 'pass_configs', None) or {}),
                            bindings=bindings(case, prim), name=case['id'], device_kernel=case.get('device_kernel'),
                            tilesight_source_root=tilesight_source_root, stop_after=stop_after, pipeline_inner_loop_mode=pipeline_inner_loop_mode)


def profile_staged_case(case, jit, prim, tilesight_source_root=None, *, pipeline_inner_loop_mode=None,
                        table_only=False):
    from tilesight_for_tilelang.staged import profile_staged_primfunc
    return profile_staged_primfunc(
        prim, target_arch=case['target']['architecture'],
        pass_configs=dict(getattr(jit, 'pass_configs', None) or {}),
        bindings=bindings(case, prim), name=case['id'], device_kernel=case.get('device_kernel'),
        tilesight_source_root=tilesight_source_root,
        inner_loop_mode=pipeline_inner_loop_mode or 'cap16', table_only=table_only)
