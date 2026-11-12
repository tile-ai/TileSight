"""Source-only fixture preparation; never substitutes an algorithm.

The upstream unary constructor registers its operation and then compiles.
This shim only performs that registration using the original static body and
returns the original JIT factory. It does not instantiate a Kernel or run Op.
"""
from __future__ import annotations

import hashlib
import json


def registered_static_body(*, factory, body, registry, arguments,
                           source_root, op_parameter='op_name'):
    """Register an original static body in the selected snapshot's registry."""
    import inspect
    from .core import digest, resolve_symbol

    if op_parameter in arguments:
        raise ValueError('registration must not overwrite an explicit argument')
    operation = resolve_symbol(body, source_root)
    if not callable(operation):
        raise TypeError('original body must be callable')
    register = resolve_symbol(registry, source_root)
    constructor = resolve_symbol(factory, source_root)
    key = 'tilesight_explicit_static:' + digest(dict(factory=factory, body=body, arguments=arguments))
    register(key, operation)
    kwargs = {**arguments, op_parameter: key}
    inspect.signature(constructor).bind(**kwargs)
    return constructor(**kwargs)


def registered_source_body(*, factory, body, registry, arguments,
                           body_configuration, source_root):
    """Bind a reviewed original closure without constructing an Op or compiling a Kernel.

    Kernel constructor state is explicit case data. This calls only the source
    closure builder and original JIT factory; it never substitutes a tile body.
    """
    import inspect
    from .core import digest, resolve_symbol
    from .fixture_values import fixture_literal

    owner = resolve_symbol(body, source_root)
    method = body_configuration.get('method')
    if method not in (None, '_make_op_func', '_get_effective_op_func', '_alpha_op_func'):
        raise ValueError('unsupported original body-construction method')
    operation = owner
    if method is not None:
        if not inspect.isclass(owner):
            raise TypeError('closure owner must be an original source class')
        instance = object.__new__(owner)
        for name, value in body_configuration.get('attributes', {}).items():
            setattr(instance, name, fixture_literal(value, root=source_root))
        operation = getattr(instance, method)()
        if 'result_index' in body_configuration:
            operation = operation[body_configuration['result_index']]
    for transform in body_configuration.get('transforms', ()):
        operation = resolve_symbol(transform, source_root)(operation)
    if not callable(operation):
        raise TypeError('original body construction did not return a callable')
    key = 'tilesight_explicit_closure:' + digest(dict(factory=factory, body=body,
        body_configuration=body_configuration, arguments=arguments))
    resolve_symbol(registry, source_root)(key, operation)
    kwargs = dict(arguments)
    if 'op_name' in kwargs:
        raise ValueError('registration must not overwrite an explicit argument')
    constructor = resolve_symbol(factory, source_root)
    kwargs['op_name'] = key
    inspect.signature(constructor).bind(**kwargs)
    return constructor(**kwargs)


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


def registered_body_factory(*, factory, arguments, body, op_parameter='op_name', broadcast_plan=None):
    """Bind an original body/closure to an explicitly chosen original factory."""
    import inspect
    from .core import digest, resolve_symbol
    from .fixture_values import bind_broadcast_plan, fixture_literal
    from tileops.kernels.elementwise._op_body import register_op_func
    from tileops.kernels.kernel_base import Kernel

    if body['kind'] == 'static':
        operation = resolve_symbol(body['source'])
    elif body['kind'] == 'method':
        original_class = resolve_symbol(body['source'])
        if not inspect.isclass(original_class) or not issubclass(original_class, Kernel):
            raise TypeError('closure owner must be an original Kernel class')
        method = body['method']
        if method not in ('_make_op_func', '_get_effective_op_func', '_alpha_op_func'):
            raise ValueError('only audited original body-construction methods are supported')
        instance = object.__new__(original_class)
        for name, value in body.get('attributes', {}).items():
            setattr(instance, name, fixture_literal(value))
        operation = getattr(instance, method)()
        if 'result_index' in body:
            operation = operation[body['result_index']]
    else:
        raise ValueError('unsupported original body source')
    if not callable(operation):
        raise TypeError('original body builder did not return a callable')
    for transform in body.get('transforms', ()):
        operation = resolve_symbol(transform)(operation)
    key = 'tilesight_explicit_body:' + digest({'body': body, 'factory': factory, 'arguments': arguments})
    register_op_func(key, operation)
    constructor = resolve_symbol(factory)
    kwargs = {**bind_broadcast_plan(arguments, broadcast_plan, op_parameter), op_parameter: key}
    if op_parameter in arguments:
        raise ValueError('registration name must not overwrite an explicit argument')
    inspect.signature(constructor).bind(**kwargs)
    return constructor(**kwargs)
