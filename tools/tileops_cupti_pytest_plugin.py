"""Observation-only CUPTI driver for one reconciled TileOps kernel call.

The plugin is loaded for exactly one official pytest node.  It intercepts the
first TileOps ``Kernel.__call__``, warms that concrete object outside the
capture range, prepares disjoint tensor arguments, and repeats only that kernel
inside ``cudaProfilerStart/Stop``.  Nsight Systems supplies CUPTI Activity
timestamps; this module never creates CUDA events.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping
from math import isfinite
from pathlib import Path
from typing import Any

import pytest

_CURRENT_TEST: str | None = None
_ORIGINAL_KERNEL_CALL = None
_CAPTURED = False


class _CaptureComplete(Exception):
    pass


def _type_id(value: Any) -> str:
    return f'{type(value).__module__}.{type(value).__qualname__}'


def _json_value(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not isfinite(value):
            return {'kind': 'nonfinite_float', 'repr': repr(value)}
        return value
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    shape = getattr(value, 'shape', None)
    dtype = getattr(value, 'dtype', None)
    device = getattr(value, 'device', None)
    if shape is not None and dtype is not None:
        stride = value.stride() if callable(getattr(value, 'stride', None)) else ()
        element_size = (
            int(value.element_size())
            if callable(getattr(value, 'element_size', None))
            else None
        )
        numel = int(value.numel()) if callable(getattr(value, 'numel', None)) else None
        return {
            'kind': 'tensor',
            'shape': [int(item) for item in shape],
            'strides': [int(item) for item in stride],
            'dtype': str(dtype),
            'device': str(device),
            'element_size_bytes': element_size,
            'logical_bytes': None if element_size is None or numel is None else element_size * numel,
        }
    return {'kind': 'opaque', 'type': _type_id(value), 'repr': repr(value)[:240]}


def _tensor_bytes(value: Any, seen: set[int] | None = None) -> int:
    seen = set() if seen is None else seen
    identity = id(value)
    shape = getattr(value, 'shape', None)
    if shape is not None and callable(getattr(value, 'numel', None)):
        if identity in seen:
            return 0
        seen.add(identity)
        return int(value.numel()) * int(value.element_size())
    if isinstance(value, Mapping):
        return sum(_tensor_bytes(item, seen) for item in value.values())
    if isinstance(value, (tuple, list)):
        return sum(_tensor_bytes(item, seen) for item in value)
    return 0


def _capture_count(*, requested: int, bytes_per_call: int, budget_bytes: int) -> int:
    if requested < 5:
        raise ValueError('requested capture count must be at least 5')
    if budget_bytes <= 0 or bytes_per_call < 0:
        raise ValueError('capture memory values must be non-negative')
    if bytes_per_call == 0:
        return requested
    possible = budget_bytes // bytes_per_call
    if possible < 5:
        raise MemoryError(
            f'five disjoint calls need {5 * bytes_per_call} bytes, budget is {budget_bytes}'
        )
    return min(requested, possible)


def _clone_value(value: Any, memo: dict[int, Any]) -> Any:
    try:
        import torch
    except (ImportError, OSError):
        torch = None
    if torch is not None and isinstance(value, torch.Tensor):
        identity = id(value)
        if identity not in memo:
            memo[identity] = value.detach().clone(memory_format=torch.preserve_format)
        return memo[identity]
    if isinstance(value, tuple):
        return tuple(_clone_value(item, memo) for item in value)
    if isinstance(value, list):
        return [_clone_value(item, memo) for item in value]
    if isinstance(value, Mapping):
        return type(value)((key, _clone_value(item, memo)) for key, item in value.items())
    return value


def _write_metadata(value: Mapping[str, Any]) -> None:
    output = os.environ.get('TILESIGHT_TILEOPS_CUPTI_METADATA')
    if not output:
        raise RuntimeError('TILESIGHT_TILEOPS_CUPTI_METADATA is not set')
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    body = dict(value)
    body['metadata_digest'] = hashlib.sha256(
        json.dumps(
            body,
            ensure_ascii=False,
            sort_keys=True,
            separators=(',', ':'),
            allow_nan=False,
        ).encode('utf-8')
    ).hexdigest()
    temporary = path.with_name(f'.{path.name}.tmp')
    temporary.write_text(
        json.dumps(body, indent=2, sort_keys=True) + '\n', encoding='utf-8'
    )
    temporary.replace(path)


def pytest_configure(config: pytest.Config) -> None:
    global _ORIGINAL_KERNEL_CALL

    from tileops.kernels.kernel_base import Kernel

    _ORIGINAL_KERNEL_CALL = Kernel.__call__

    def capture_kernel_call(self, *args, **kwargs):
        global _CAPTURED
        if _CAPTURED:
            return _ORIGINAL_KERNEL_CALL(self, *args, **kwargs)
        _CAPTURED = True
        kernel_class = _type_id(self)
        expected = os.environ.get('TILESIGHT_TILEOPS_CUPTI_EXPECTED_KERNEL')
        if not expected or kernel_class != expected:
            raise RuntimeError(
                f'captured kernel {kernel_class!r} does not match expected {expected!r}'
            )

        import torch

        requested = int(os.environ.get('TILESIGHT_TILEOPS_CUPTI_CAPTURES', '20'))
        warmup = int(os.environ.get('TILESIGHT_TILEOPS_CUPTI_WARMUP', '5'))
        budget = int(
            os.environ.get('TILESIGHT_TILEOPS_CUPTI_INPUT_BUDGET_BYTES', str(16 << 30))
        )
        if warmup <= 0:
            raise ValueError('warmup must be positive')
        bytes_per_call = _tensor_bytes((args, kwargs))
        captures = _capture_count(
            requested=requested,
            bytes_per_call=bytes_per_call,
            budget_bytes=budget,
        )

        result = None
        for _ in range(warmup):
            result = _ORIGINAL_KERNEL_CALL(self, *args, **kwargs)
        torch.cuda.synchronize()
        captured_calls = []
        for _ in range(captures):
            memo: dict[int, Any] = {}
            captured_calls.append(
                (
                    _clone_value(args, memo),
                    _clone_value(kwargs, memo),
                )
            )
        torch.cuda.synchronize()

        torch.cuda.cudart().cudaProfilerStart()
        for call_args, call_kwargs in captured_calls:
            result = _ORIGINAL_KERNEL_CALL(self, *call_args, **call_kwargs)
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
        assert result is not None

        device = torch.cuda.current_device()
        properties = torch.cuda.get_device_properties(device)
        _write_metadata(
            {
                'schema_version': 'tileops-model-cupti-capture/v1',
                'test_id': _CURRENT_TEST,
                'kernel_class': kernel_class,
                'kernel_config': _json_value(dict(getattr(self, 'config', {}) or {})),
                'call_arguments': {
                    'positional': _json_value(args),
                    'keyword': _json_value(kwargs),
                },
                'measurement': {
                    'timing_source': 'CUPTI Activity via Nsight Systems',
                    'cuda_events_used': False,
                    'warmup_launches': warmup,
                    'requested_captured_launches': requested,
                    'captured_launches': captures,
                    'input_address_policy': 'disjoint_clone_per_captured_launch',
                    'logical_tensor_argument_bytes_per_launch': bytes_per_call,
                    'capture_input_budget_bytes': budget,
                },
                'device': {
                    'logical_index': device,
                    'name': properties.name,
                    'sm_count': properties.multi_processor_count,
                    'compute_capability': [properties.major, properties.minor],
                },
            }
        )
        raise _CaptureComplete()

    Kernel.__call__ = capture_kernel_call


def pytest_unconfigure(config: pytest.Config) -> None:
    from tileops.kernels.kernel_base import Kernel

    if _ORIGINAL_KERNEL_CALL is not None:
        Kernel.__call__ = _ORIGINAL_KERNEL_CALL


def pytest_runtest_setup(item: pytest.Item) -> None:
    global _CURRENT_TEST
    _CURRENT_TEST = item.nodeid


@pytest.hookimpl(hookwrapper=True, tryfirst=True)
def pytest_runtest_call(item: pytest.Item):
    outcome = yield
    excinfo = outcome.excinfo
    error = (
        None
        if excinfo is None
        else (excinfo.value if hasattr(excinfo, 'value') else excinfo[1])
    )
    if isinstance(error, _CaptureComplete):
        outcome.force_result(None)
