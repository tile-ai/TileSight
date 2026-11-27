"""Deterministic runtime recipes. No source analysis or GPU work at import time.

Bindings remain the model's explicit facts. A recipe initializes a runtime buffer;
when both describe that buffer they must agree. Random tensors are never injected
into the static value resolver merely because they are generated for measurement.
"""
import math


def recipe_value(spec, index):
    kind = spec['recipe']
    if kind in ('zeros', 'ones', 'uniform'):
        return spec.get('value') if kind == 'uniform' else int(kind == 'ones')
    if kind == 'values':
        return spec['values'][index]
    if kind == 'arange':
        value = spec.get('start', 0) + index * spec.get('step', 1)
        return value % spec['modulo'] if spec.get('modulo') is not None else value
    raise ValueError('normal recipe cannot certify explicit static contents')


def validate_recipe(spec, shape, dtype, content=None):
    from ..driver import contiguous_layout, validate_content
    if not isinstance(spec, dict):
        raise ValueError('runtime recipe must be a mapping')
    allowed = {'shape', 'dtype', 'strides', 'offset', 'recipe', 'seed',
               'value', 'values', 'start', 'step', 'modulo'}
    if set(spec) - allowed:
        raise ValueError('unknown runtime recipe fields')
    if spec.get('shape') != list(shape) or spec.get('dtype') != dtype:
        raise ValueError('runtime recipe shape/dtype does not match kernel buffer')
    if any(type(x) is not int or x < 0 for x in shape):
        raise ValueError('runtime recipe requires nonnegative integer dimensions')
    if not contiguous_layout(shape, spec.get('strides', []), spec.get('offset', 0)):
        raise ValueError('runtime recipe requires contiguous zero-offset layout')
    n = math.prod(shape)
    kind = spec.get('recipe')
    if kind == 'normal':
        if not dtype.startswith(('float', 'bfloat')):
            raise ValueError('normal recipe requires a floating buffer')
        seed = spec.get('seed')
        if type(seed) is not int or not 0 <= seed < 2**63:
            raise ValueError('normal recipe requires an explicit nonnegative seed')
        values = ()
    elif kind in ('zeros', 'ones', 'uniform'):
        values = (recipe_value(spec, 0),)
    elif kind == 'values':
        validate_content(spec.get('values'), n)
        values = spec['values']
    elif kind == 'arange':
        if (type(spec.get('start', 0)) is not int or type(spec.get('step', 1)) is not int
                or (spec.get('modulo') is not None and
                    (type(spec['modulo']) is not int or spec['modulo'] <= 0))):
            raise ValueError('arange requires integer start/step and positive modulo')
        values = ((0, spec['modulo'] - 1) if spec.get('modulo') is not None else
                  (recipe_value(spec, 0), recipe_value(spec, max(0, n - 1))))
        # Runtime generation uses int64 before conversion to the destination.
        raw = (spec.get('start', 0), spec.get('start', 0) + max(0, n - 1) * spec.get('step', 1))
        if any(not -2**63 <= v < 2**63 for v in raw):
            raise ValueError('arange intermediate exceeds int64')
    else:
        raise ValueError('unsupported runtime recipe: ' + str(kind))
    if any(type(v) not in (int, float, bool) or not math.isfinite(v) for v in values):
        raise ValueError('runtime recipe requires finite numeric values')
    if dtype == 'bool' or dtype.startswith(('int', 'uint')):
        bits = 1 if dtype == 'bool' else int(dtype.removeprefix('uint').removeprefix('int'))
        low, high = ((0, 2**bits - 1) if dtype == 'bool' or dtype.startswith('uint') else
                     (-2**(bits - 1), 2**(bits - 1) - 1))
        if any(type(v) not in (int, bool) or not low <= v <= high for v in values):
            raise ValueError('runtime recipe integer outside buffer dtype')
    if content is not None:
        validate_content(content, n)
        if kind == 'normal':
            raise ValueError('random recipe conflicts with explicit static contents')
        if isinstance(content, dict) and kind in ('zeros', 'ones', 'uniform'):
            agrees = content['fill'] == recipe_value(spec, 0)
        else:
            agrees = all((content['fill'] if isinstance(content, dict) else content[i])
                         == recipe_value(spec, i) for i in range(n))
        if not agrees:
            raise ValueError('runtime recipe conflicts with explicit static contents')
    return spec


def reset_buffer(tensor, spec=None, content=None):
    """Restore inputs outside the profiling range, including after warmup.

    Re-seed a private generator on each reset: neither application replay nor
    other tensors can change the selected tensor's random values.
    """
    import torch
    if spec is None:
        if content is None:
            tensor.zero_()
        elif isinstance(content, dict):
            tensor.fill_(content['fill'])
        else:
            tensor.copy_(torch.tensor(content, dtype=tensor.dtype, device=tensor.device).reshape(tensor.shape))
        return
    kind = spec['recipe']
    if kind in ('zeros', 'ones', 'uniform'):
        tensor.fill_(recipe_value(spec, 0))
    elif kind == 'values':
        tensor.copy_(torch.tensor(spec['values'], dtype=tensor.dtype, device=tensor.device).reshape(tensor.shape))
    elif kind == 'arange':
        values = torch.arange(tensor.numel(), dtype=torch.int64, device=tensor.device)
        values.mul_(spec.get('step', 1)).add_(spec.get('start', 0))
        if spec.get('modulo') is not None:
            values.remainder_(spec['modulo'])
        tensor.copy_(values.reshape(tensor.shape))
    elif kind == 'normal':
        generator = torch.Generator(device=tensor.device).manual_seed(spec['seed'])
        # float32 generation also supports fp8/bf16 destinations consistently.
        values = torch.randn(tensor.shape, dtype=torch.float32, device=tensor.device, generator=generator)
        tensor.copy_(values)
    else:
        raise ValueError('unsupported runtime recipe: ' + str(kind))


def buffer_recipe(recipes, buffer_name, parameter_name, shape, dtype, content=None):
    """Match original ABI identities, never guess by order, shape, or fuzzy name."""
    names = [n for n in dict.fromkeys((buffer_name, parameter_name)) if n in recipes]
    if not names:
        return None, ()
    if len(names) > 1 and recipes[names[0]] != recipes[names[1]]:
        raise ValueError('conflicting runtime recipes for buffer and parameter aliases')
    return validate_recipe(recipes[names[0]], shape, dtype, content), tuple(names)
