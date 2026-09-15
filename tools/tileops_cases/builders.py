"""Source-only fixture preparation; never substitutes an algorithm.

The upstream unary constructor registers its operation and then compiles.
This shim only performs that registration using the original static body and
returns the original JIT factory. It does not instantiate a Kernel or run Op.
"""
from __future__ import annotations

import hashlib
import json


def gelu_regcopy(*, N, dtype, output_dtype, threads, num_per_thread):
    from tileops.kernels.elementwise._builders import _make_unary_regcopy
    from tileops.kernels.elementwise._op_body import register_op_func
    from tileops.kernels.elementwise.activations import GeluFwdKernel

    if dtype != 'bfloat16' or output_dtype != 'bfloat16':
        raise ValueError('this explicit GELU fixture supports bfloat16 only')
    config = dict(N=N, dtype=dtype, output_dtype=output_dtype, threads=threads,
                  num_per_thread=num_per_thread, body='GeluFwdKernel.op_func')
    name = 'tilesight_explicit_gelu:' + hashlib.sha256(
        json.dumps(config, sort_keys=True).encode()).hexdigest()
    register_op_func(name, GeluFwdKernel.op_func)
    return _make_unary_regcopy(N, dtype, name, output_dtype, threads, num_per_thread)


def registered_unary_regcopy(*, N, dtype, output_dtype, threads, num_per_thread,
                             body_path, body_symbol):
    """Register an explicitly listed original scalar body; no Op construction."""
    import inspect
    from .core import resolve_symbol
    from tileops.kernels.elementwise._builders import _make_unary_regcopy
    from tileops.kernels.elementwise._op_body import register_op_func

    body = resolve_symbol({'path': body_path, 'symbol': body_symbol})
    inspect.signature(body).bind(object())
    config = dict(N=N, dtype=dtype, output_dtype=output_dtype, threads=threads,
                  num_per_thread=num_per_thread, body_path=body_path, body_symbol=body_symbol)
    key = 'tilesight_explicit_unary:' + hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    register_op_func(key, body)
    return _make_unary_regcopy(N, dtype, key, output_dtype, threads, num_per_thread)
