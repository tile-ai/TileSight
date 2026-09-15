"""Shared deterministic fixtures for the explicit kernel ABI, not Op inputs."""
from __future__ import annotations

from .core import contiguous_strides


def generate_inputs(case, device):
    import torch

    result = []
    for spec in case['inputs']:
        if spec['offset'] != 0 or spec['strides'] != contiguous_strides(spec['shape']):
            raise ValueError('runtime fixture currently requires contiguous, offset-zero inputs')
        if 'alias_of' in spec:
            raise ValueError('runtime fixture does not support aliased inputs yet')
        dtype = getattr(torch, spec['dtype'])
        if spec['recipe'] == 'normal':
            generator = torch.Generator(device='cpu').manual_seed(spec['seed'])
            # Generate on CPU so the recorded seed is not tied to the CUDA RNG implementation.
            value = torch.randn(spec['shape'], generator=generator, dtype=torch.float32).to(dtype)
        elif spec['recipe'] == 'ones':
            value = torch.ones(spec['shape'], dtype=dtype)
        elif spec['recipe'] == 'zeros':
            value = torch.zeros(spec['shape'], dtype=dtype)
        elif spec['recipe'] == 'uniform':
            value = torch.full(spec['shape'], spec['value'], dtype=dtype)
        elif spec['recipe'] == 'values':
            value = torch.tensor(spec['values'], dtype=dtype).reshape(spec['shape'])
        elif spec['recipe'] == 'arange':
            import math
            value = torch.arange(math.prod(spec['shape']), dtype=torch.int64)
            value = value * spec.get('step', 1) + spec.get('start', 0)
            if spec.get('modulo') is not None:
                value = value.remainder(spec['modulo'])
            value = value.reshape(spec['shape']).to(dtype)
        else:
            raise ValueError('unsupported input recipe')
        value = value.to(device)
        if list(value.stride()) != spec['strides'] or value.storage_offset() != spec['offset']:
            raise ValueError('generated tensor layout differs from case')
        result.append(value)
    return tuple(result)
