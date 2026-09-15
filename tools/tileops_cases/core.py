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
    builder = case['builder']
    if builder['form'] not in ('jit', 'factory_to_jit'):
        raise ValueError('unsupported source form')
    if not isinstance(builder['arguments'], dict) or not isinstance(builder['tir_arguments'], dict):
        raise ValueError('builder arguments must be mappings')
    if builder['form'] == 'jit' and builder['arguments']:
        raise ValueError('direct JIT uses tir_arguments only')
    if builder.get('shim') not in (None, 'gelu_regcopy', 'registered_unary_regcopy'):
        raise ValueError('unknown fixture shim')
    if builder.get('shim') == 'registered_unary_regcopy':
        body = builder['arguments']
        body_path = inside(root / snapshot['source_root'], body['body_path'])
        if body['body_path'] not in snapshot['files'] or not symbol_exists(body_path, body['body_symbol']):
            raise ValueError('registered fixture body must be an original frozen source symbol')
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
        if item['recipe'] not in ('normal', 'ones', 'zeros', 'uniform') or type(item['seed']) is not int:
            raise ValueError('unsupported deterministic input recipe')
        if item['recipe'] == 'uniform' and (type(item.get('value')) not in (int, float) or not math.isfinite(item['value'])):
            raise ValueError('uniform recipe requires a finite numeric value')
        if item['dtype'] not in ('float16', 'bfloat16', 'float32'):
            raise ValueError('unsupported fixture dtype')
    values = case.get('input_values', {})
    sources = case.get('input_value_sources', {})
    if set(values) != set(sources):
        raise ValueError('every explicit model value needs a matching runtime fixture source')
    by_name = {i['name']: i for i in case['inputs']}
    for name, value in values.items():
        origin = sources[name]
        if origin.get('kind') != 'shape':
            raise ValueError('this suite currently binds explicit shape values only')
        actual = by_name[origin['input']]['shape'][origin['axis']]
        if type(value) is not int or actual != value:
            raise ValueError(f'input_values and runtime recipe disagree: {name}')
    digest(case)  # Reject non-JSON/non-finite parameters before importing source.


def load_suite(root=ROOT):
    snapshot = verify_snapshot(root)
    suite = load_yaml(root / 'cases.yaml')
    if suite.get('schema_version') != 'tileops-explicit-cases/v1' or suite['snapshot'] != snapshot['id']:
        raise ValueError('case/snapshot schema or identity mismatch')
    ids = set()
    for case in suite['cases']:
        if case['id'] in ids:
            raise ValueError('duplicate case id')
        ids.add(case['id'])
        validate_case(case, snapshot, root)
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
    if spec['form'] == 'factory_to_jit':
        try:
            find_jit(source)
        except TypeError:
            pass
        else:
            raise TypeError('factory_to_jit must not call a JIT as an ordinary factory')
        inspect.signature(source).bind(**spec['arguments'])
        source = source(**spec['arguments'])
    jit = find_jit(source)
    signature = getattr(jit, 'signature', None)
    if signature is None:
        signature = inspect.signature(jit.func)
    signature.bind(**spec['tir_arguments'])
    prim = jit.get_tir(**spec['tir_arguments'])
    return jit, prim


def adapter_revision(root=ROOT):
    return subprocess.check_output(['git', '-C', str(root.parents[1]), 'rev-parse', 'HEAD'], text=True).strip()


def identity(case, snapshot, script, root=ROOT):
    # A dirty tools worktree is identified by content as well as the base commit.
    tools_files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in sorted(root.glob('*.py'))}
    payload = {'case': case, 'snapshot_id': snapshot['id'],
               'snapshot_digest': digest(snapshot), 'tileops_revision': snapshot['commit'],
               'adapter_revision': adapter_revision(root), 'tools_files': tools_files,
               'primfunc_sha256': hashlib.sha256(script.encode()).hexdigest()}
    return {'digest': digest(payload), **payload}


def profile_case(case, prim, tilesight_source_root=None):
    from tilesight_for_tilelang.model.api import profile_source_primfunc
    return profile_source_primfunc(
        prim, kernel_id=case['id'], model_parameters={}, specialization={},
        source_ref=case['builder']['path'] + ':' + case['builder']['symbol'],
        input_values=case.get('input_values', {}),
        tilesight_source_root=tilesight_source_root).payload()
