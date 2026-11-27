"""Explicit fixture literals, original record construction, and launch arguments."""
from __future__ import annotations

import dataclasses
import enum
import inspect
import math

DTYPES = frozenset(('bool', 'uint8', 'uint32', 'int8', 'int16', 'int32', 'int64',
                    'float16', 'bfloat16', 'float32', 'float64',
                    'float8_e4m3fn', 'float8_e5m2'))


def bind_broadcast_plan(arguments, spec, op_parameter='op_name'):
    """Use the upstream BroadcastPlan registry, without reproducing its indexing."""
    if spec is None:
        return dict(arguments)
    if 'plan_name' in arguments or op_parameter == 'plan_name':
        raise ValueError('broadcast registration must not overwrite plan_name')
    from .core import resolve_symbol
    source = 'src/tileops/kernels/elementwise/_broadcast.py'
    record_type = resolve_symbol({'path': source, 'symbol': 'BroadcastPlan'})
    plan = original_record(spec)
    if type(plan) is not record_type:
        raise TypeError('broadcast fixture must construct the original BroadcastPlan')
    register = resolve_symbol({'path': source, 'symbol': 'register_broadcast_plan'})
    return {**arguments, 'plan_name': register(plan)}


def finite(value):
    return type(value) in (int, bool) or type(value) is float and math.isfinite(value)


def recipe_values(spec):
    """Iterate recorded values without allocating a large arange fixture."""
    n = math.prod(spec['shape'])
    recipe = spec['recipe']
    if recipe in ('uniform', 'ones', 'zeros'):
        value = spec.get('value') if recipe == 'uniform' else int(recipe == 'ones')
        yield from (value for _ in range(n))
    elif recipe == 'values':
        yield from spec['values']
    elif recipe == 'arange':
        start, step, modulo = spec.get('start', 0), spec.get('step', 1), spec.get('modulo')
        for i in range(n):
            value = start + i * step
            yield value % modulo if modulo is not None else value
    else:
        raise ValueError('random input cannot be supplied as an exact model tensor')


def static_recipe(case, name, value):
    """Resolve an explicitly requested exact tensor from its runtime recipe."""
    origin = case.get('input_value_sources', {}).get(name, {})
    if origin.get('kind') != 'tensor_recipe' or set(value) != {'kind', 'shape'}:
        raise ValueError('recipe_tensor requires an explicit tensor_recipe source and shape')
    matches = [s for s in case.get('inputs', ()) if s['name'] == origin.get('input')]
    if len(matches) != 1 or matches[0]['shape'] != value['shape']:
        raise ValueError('recipe_tensor source or shape mismatch')
    spec = matches[0]
    validate_fixture(spec)
    if spec['recipe'] == 'normal':
        raise ValueError('random input cannot be supplied as an exact model tensor')
    return spec


def validate_fixture(spec):
    dtype, recipe = spec['dtype'], spec['recipe']
    if dtype not in DTYPES:
        raise ValueError('unsupported fixture dtype')
    if recipe not in ('normal', 'ones', 'zeros', 'uniform', 'values', 'arange'):
        raise ValueError('unsupported deterministic input recipe')
    if recipe == 'normal':
        if not dtype.startswith(('float', 'bfloat')):
            raise ValueError('integer/boolean indices require an explicit deterministic recipe')
        return
    n = math.prod(spec['shape'])
    if recipe == 'values':
        values = spec.get('values')
        if not isinstance(values, list) or len(values) != n:
            raise ValueError('fixture values must match the full tensor shape')
    elif recipe == 'arange':
        start, step, modulo = spec.get('start', 0), spec.get('step', 1), spec.get('modulo')
        if type(start) is not int or type(step) is not int or (modulo is not None and (type(modulo) is not int or modulo <= 0)):
            raise ValueError('arange requires integer start/step and positive modulo')
        values = [0, modulo - 1] if modulo is not None else [start, start + (n - 1) * step]
    else:
        values = [spec.get('value') if recipe == 'uniform' else int(recipe == 'ones')]
    if any(not finite(v) for v in values):
        raise ValueError('fixture requires finite numeric values')
    if dtype == 'bool':
        low, high = 0, 1
    elif dtype.startswith(('int', 'uint')):
        bits = int(dtype.removeprefix('uint').removeprefix('int'))
        low, high = (0, 2**bits - 1) if dtype.startswith('uint') else (-2**(bits - 1), 2**(bits - 1) - 1)
    else:
        return
    if any(type(v) not in (int, bool) or not low <= v <= high for v in values):
        raise ValueError('fixture integer values exceed dtype range')


def original_record(spec, *, root=None):
    """Construct only the explicitly named upstream dataclass or NamedTuple."""
    from .core import ROOT, resolve_symbol
    root = ROOT if root is None else root
    record_type = resolve_symbol(spec, root)
    if not inspect.isclass(record_type) or not (dataclasses.is_dataclass(record_type) or
            issubclass(record_type, tuple) and hasattr(record_type, '_fields')):
        raise TypeError('fixture record must be an original dataclass or NamedTuple')
    fields = {name: fixture_literal(value, root=root) for name, value in spec['fields'].items()}
    for key in spec.get('tuple_fields', ()):
        if key not in fields or not isinstance(fields[key], list):
            raise ValueError('tuple field must name a recorded list')
        fields[key] = tuple(fields[key])
    inspect.signature(record_type).bind(**fields)
    return record_type(**fields)


def fixture_literal(value, *, root=None):
    if isinstance(value, dict) and set(value) == {'enum'}:
        from .core import ROOT, resolve_symbol
        spec = value['enum']
        enum_type = resolve_symbol(spec, ROOT if root is None else root)
        if not inspect.isclass(enum_type) or not issubclass(enum_type, enum.Enum):
            raise TypeError('fixture enum must name an original Enum class')
        return enum_type[spec['member']]
    if isinstance(value, dict) and set(value) == {'torch_dtype'}:
        if value['torch_dtype'] not in DTYPES:
            raise ValueError('unsupported explicit torch dtype')
        import torch
        return getattr(torch, value['torch_dtype'])
    if isinstance(value, dict) and set(value) == {'record'}:
        return original_record(value['record'], root=root)
    return value


def select_factory_result(value, indices):
    """Select an explicitly listed leaf from an original tuple/list factory."""
    for index in indices:
        if type(index) is not int or index < 0 or not isinstance(value, (tuple, list)):
            raise ValueError('factory result path requires nonnegative tuple/list indices')
        if index >= len(value):
            raise ValueError('factory result path is out of range')
        value = value[index]
    return value
