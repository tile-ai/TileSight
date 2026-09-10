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
import re
from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from typing import Any

import pytest

if __package__:
    from tools.tileops_cupti_validation import (
        build_stable_workload_identity,
        validate_stable_workload_identity,
    )
else:
    from tileops_cupti_validation import (
        build_stable_workload_identity,
        validate_stable_workload_identity,
    )

_CURRENT_TEST: str | None = None
_ORIGINAL_KERNEL_CALL = None
_ORIGINAL_JIT_KERNEL_CALL = None
_CAPTURED = False
_RECORD_JIT_IDENTITIES = False
_CURRENT_JIT_IDENTITIES: list[dict[str, Any]] = []
_JIT_IDENTITY_CACHE: dict[int, tuple[Any, dict[str, Any]]] = {}


@dataclass(frozen=True)
class SourceCaptureContract:
    """Current source model identity; reuses the existing CUPTI capture engine.

    JIT identity uses its PrimFunc, not generated CUDA or binary metadata.
    Returning to the test preserves official numerical assertions.
    """

    stable_workload_identity: Mapping[str, Any]
    primfunc_sha256: str


_SOURCE_CONTRACT: SourceCaptureContract | None = None


def configure_source_capture(contract: SourceCaptureContract) -> None:
    """Configure before pytest starts; never replace an installed capture."""
    global _SOURCE_CONTRACT
    if _ORIGINAL_KERNEL_CALL is not None:
        raise RuntimeError('source capture must be configured before pytest')
    validate_stable_workload_identity(contract.stable_workload_identity)
    if len(contract.primfunc_sha256) != 64:
        raise ValueError('source capture requires a PrimFunc SHA-256')
    _SOURCE_CONTRACT = contract


class _CaptureComplete(Exception):
    pass


_CUDA_KERNEL_SYMBOL = re.compile(
    r'__global__\s+void\s+(?:__launch_bounds__\([^)]*\)\s+)?'
    r'([A-Za-z_][A-Za-z0-9_]*)\s*\('
)


def _stable_digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(',', ':'),
            allow_nan=False,
        ).encode('utf-8')
    ).hexdigest()


def _cuda_kernel_symbols(source: str) -> tuple[str, ...]:
    return tuple(sorted(set(_CUDA_KERNEL_SYMBOL.findall(source))))


def _jit_kernel_identity(kernel: Any) -> dict[str, Any]:
    cached = _JIT_IDENTITY_CACHE.get(id(kernel))
    if cached is not None and cached[0] is kernel:
        return cached[1]
    if _SOURCE_CONTRACT is not None:
        prim_func = kernel.prim_func
        payload = {
            'identity_scope': 'jit_primfunc_not_compiled_symbol',
            'primfunc_sha256': hashlib.sha256(prim_func.script().encode('utf-8')).hexdigest(),
            'target': str(kernel.target),
        }
        if payload['primfunc_sha256'] != _SOURCE_CONTRACT.primfunc_sha256:
            raise RuntimeError('executed JIT PrimFunc differs from source model')
        _JIT_IDENTITY_CACHE[id(kernel)] = (kernel, payload)
        return payload
    source = str(kernel.get_kernel_source(kernel_only=False))
    symbols = _cuda_kernel_symbols(source)
    if len(symbols) != 1:
        raise RuntimeError(
            f'compiled TileLang artifact must expose exactly one CUDA symbol; got {symbols!r}'
        )
    try:
        host_source = str(kernel.get_host_source())
    except Exception:  # noqa: BLE001 - optional TileLang evidence
        host_source = ''
    prim_func = getattr(kernel, 'prim_func', None)
    primfunc_symbol = None
    primfunc_digest = None
    if prim_func is not None:
        attrs = getattr(prim_func, 'attrs', None)
        if attrs is not None:
            primfunc_symbol = str(attrs.get('global_symbol', '')) or None
        script = str(prim_func.script())
        primfunc_digest = hashlib.sha256(script.encode('utf-8')).hexdigest()
        try:
            import tvm

            structural_value = int(tvm.ir.structural_hash(prim_func)) & (
                (1 << 64) - 1
            )
            tir_structural_hash = f'{structural_value:016x}'
        except Exception:  # noqa: BLE001 - optional cross-surface evidence
            tir_structural_hash = primfunc_digest
    else:
        tir_structural_hash = None
    payload = {
        'schema_version': 'compiled-tilelang-kernel-identity/v1',
        'exact_lowered_symbol': symbols[0],
        'primfunc_symbol': primfunc_symbol,
        'primfunc_sha256': primfunc_digest,
        'tir_structural_hash': tir_structural_hash,
        'device_source_sha256': hashlib.sha256(source.encode('utf-8')).hexdigest(),
        'host_source_sha256': hashlib.sha256(host_source.encode('utf-8')).hexdigest(),
        'execution_backend': str(getattr(kernel, 'execution_backend', 'unknown')),
        'target': str(getattr(kernel, 'target', 'unknown')),
    }
    payload['compiled_artifact_digest'] = _stable_digest(payload)
    _JIT_IDENTITY_CACHE[id(kernel)] = (kernel, payload)
    return payload


def _call_with_compiled_identity(callable_, *args, **kwargs):
    global _RECORD_JIT_IDENTITIES, _CURRENT_JIT_IDENTITIES
    _CURRENT_JIT_IDENTITIES = []
    _RECORD_JIT_IDENTITIES = True
    try:
        result = callable_(*args, **kwargs)
    finally:
        _RECORD_JIT_IDENTITIES = False
    identities = _CURRENT_JIT_IDENTITIES
    if len(identities) != 1:
        raise RuntimeError(
            'one modeled kernel call must invoke exactly one compiled TileLang kernel; '
            f'found {len(identities)}'
        )
    return result, identities[0]


def _semantic_entry_identity(
    kernel: Any,
    call_args: tuple[Any, ...],
    call_kwargs: Mapping[str, Any],
) -> dict[str, str]:
    """Rebuild the same pre-compilation semantic TIR identity as model scan."""

    from tilesight_for_tilelang._tileops.entry_provider import (
        SUPPORTED_TILEOPS_REVISION,
        TileOpsEntryProviderV1,
    )
    resolution = TileOpsEntryProviderV1(
        tileops_revision=SUPPORTED_TILEOPS_REVISION
    ).resolve(kernel, call_args=call_args, call_kwargs=call_kwargs)
    if resolution.status != 'single' or len(resolution.candidates) != 1:
        raise RuntimeError(
            'runtime semantic entry did not resolve to exactly one PrimFunc'
        )
    prim_func = resolution.candidates[0].prim_func
    if prim_func is None:
        raise RuntimeError('runtime semantic entry has no materialized PrimFunc')
    if _SOURCE_CONTRACT is not None:
        digest = hashlib.sha256(prim_func.script().encode('utf-8')).hexdigest()
        if digest != _SOURCE_CONTRACT.primfunc_sha256:
            raise RuntimeError('runtime PrimFunc differs from source model')
    candidate = resolution.candidates[0]
    if not candidate.entry_id or not candidate.concrete_specialization_id:
        raise RuntimeError('runtime semantic entry has no stable provider identity')
    return {
        'provider_status': 'single',
        'concrete_specialization_status': 'complete',
        'entry_id': candidate.entry_id,
        'concrete_specialization_id': candidate.concrete_specialization_id,
    }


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
    global _ORIGINAL_JIT_KERNEL_CALL, _ORIGINAL_KERNEL_CALL

    from tilelang.jit import JITKernel
    from tileops.kernels.kernel_base import Kernel

    _ORIGINAL_KERNEL_CALL = Kernel.__call__
    _ORIGINAL_JIT_KERNEL_CALL = JITKernel.__call__

    def observe_jit_kernel_call(self, *args, **kwargs):
        if _RECORD_JIT_IDENTITIES:
            _CURRENT_JIT_IDENTITIES.append(_jit_kernel_identity(self))
        return _ORIGINAL_JIT_KERNEL_CALL(self, *args, **kwargs)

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
        semantic_entry_identity = _semantic_entry_identity(self, args, kwargs)

        snapshot = None
        if _SOURCE_CONTRACT is not None:
            snapshot = _clone_value((args, kwargs), {})

        result = None
        compiled_identity = None
        for _ in range(warmup):
            warm_args, warm_kwargs = (
                (args, kwargs) if snapshot is None else _clone_value(snapshot, {})
            )
            result, identity = _call_with_compiled_identity(
                _ORIGINAL_KERNEL_CALL, self, *warm_args, **warm_kwargs
            )
            if compiled_identity is None:
                compiled_identity = identity
            elif identity != compiled_identity:
                raise RuntimeError('compiled TileLang identity changed during warmup')
        torch.cuda.synchronize()
        device = torch.cuda.current_device()
        properties = torch.cuda.get_device_properties(device)
        expected_stable_raw = os.environ.get(
            'TILESIGHT_TILEOPS_CUPTI_STABLE_WORKLOAD_IDENTITY'
        )
        if _SOURCE_CONTRACT is not None:
            expected_stable_raw = json.dumps(dict(_SOURCE_CONTRACT.stable_workload_identity))
        if not expected_stable_raw:
            raise RuntimeError('stable workload identity is not configured')
        expected_stable = json.loads(expected_stable_raw)
        validate_stable_workload_identity(expected_stable)
        target = expected_stable['gpu_target']
        if properties.name != target['device_class']:
            raise RuntimeError('runtime GPU class differs from workload identity')
        compiled_target = str(compiled_identity.get('target', ''))
        if target['architecture'] not in compiled_target:
            raise RuntimeError('compiled GPU target differs from workload identity')
        runtime_stable = build_stable_workload_identity(
            kernel_class=kernel_class,
            test_id=str(_CURRENT_TEST),
            resolved_specialization=expected_stable['resolved_specialization'],
            kernel_config=_json_value(dict(getattr(self, 'config', {}) or {})),
            call_arguments={
                'positional': _json_value(args),
                'keyword': _json_value(kwargs),
            },
            semantic_entry_identity=semantic_entry_identity,
            gpu_architecture=target['architecture'],
            gpu_device_class=properties.name,
        )
        if runtime_stable != expected_stable:
            mismatches = sorted(
                key
                for key in set(runtime_stable) | set(expected_stable)
                if runtime_stable.get(key) != expected_stable.get(key)
            )
            _write_metadata(
                {
                    'status': 'stable_workload_identity_mismatch',
                    'mismatched_fields': mismatches,
                    'expected_stable_workload_identity': expected_stable,
                    'observed_stable_workload_identity': runtime_stable,
                    'observed_semantic_entry_identity': semantic_entry_identity,
                    'compiled_kernel_identity': compiled_identity,
                }
            )
            raise RuntimeError(
                'runtime workload facts differ from frozen identity: '
                + ', '.join(mismatches)
            )
        captured_calls = []
        for _ in range(captures):
            memo: dict[int, Any] = {}
            source_args, source_kwargs = (args, kwargs) if snapshot is None else snapshot
            captured_calls.append(
                (
                    _clone_value(source_args, memo),
                    _clone_value(source_kwargs, memo),
                )
            )
        torch.cuda.synchronize()

        torch.cuda.cudart().cudaProfilerStart()
        try:
            for call_args, call_kwargs in captured_calls:
                result, identity = _call_with_compiled_identity(
                    _ORIGINAL_KERNEL_CALL, self, *call_args, **call_kwargs
                )
                if identity != compiled_identity:
                    raise RuntimeError('TileLang identity changed during capture')
            torch.cuda.synchronize()
        finally:
            torch.cuda.cudart().cudaProfilerStop()
        assert result is not None

        _write_metadata(
            {
                'schema_version': 'tileops-model-cupti-capture/v1',
                'test_id': _CURRENT_TEST,
                'kernel_class': kernel_class,
                'kernel_config': _json_value(dict(getattr(self, 'config', {}) or {})),
                'compiled_kernel_identity': compiled_identity,
                'stable_workload_identity': runtime_stable,
                'call_arguments': {
                    'positional': _json_value(args),
                    'keyword': _json_value(kwargs),
                },
                'measurement': {
                    'timing_source': 'CUPTI Activity via Nsight Systems',
                    'torch_initial_seed': torch.initial_seed(),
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
                    'uuid': str(properties.uuid) if hasattr(properties, 'uuid') else None,
                },
            }
        )
        if _SOURCE_CONTRACT is not None:
            return _ORIGINAL_KERNEL_CALL(self, *args, **kwargs)
        raise _CaptureComplete()

    Kernel.__call__ = capture_kernel_call
    JITKernel.__call__ = observe_jit_kernel_call


def pytest_unconfigure(config: pytest.Config) -> None:
    from tilelang.jit import JITKernel
    from tileops.kernels.kernel_base import Kernel

    if _ORIGINAL_KERNEL_CALL is not None:
        Kernel.__call__ = _ORIGINAL_KERNEL_CALL
    if _ORIGINAL_JIT_KERNEL_CALL is not None:
        JITKernel.__call__ = _ORIGINAL_JIT_KERNEL_CALL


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
