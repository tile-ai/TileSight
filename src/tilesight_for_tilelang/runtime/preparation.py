"""Own one native capture per analysis session; never serialize planned Layouts."""
from dataclasses import dataclass, fields, replace
from collections.abc import Mapping
import hashlib
import json

from ..entry import normalize_compile_flags, normalize_pass_configs


def _detach(value):
    if isinstance(value, Mapping):
        return {k: _detach(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return tuple(_detach(v) for v in value) if isinstance(value, tuple) else [_detach(v) for v in value]
    # Opaque native facts belong to this process; do not serialize or clone them.
    return value


def request_digest(request):
    values = {f.name: getattr(request, f.name) for f in fields(request)}
    values['pass_configs'] = (None if request.pass_configs is None
                              else normalize_pass_configs(request.pass_configs))
    # This is an in-process reuse check, not runtime admission. Missing JSON
    # provenance must not block pure model analysis of an otherwise valid input.
    text = json.dumps(values, sort_keys=True,
        default=lambda value: {'native_object_identity': id(value), 'type': type(value).__qualname__})
    return hashlib.sha256(text.encode()).hexdigest()


@dataclass(frozen=True)
class PreparedKernel:
    request: object
    prim_func: object
    captured: object
    original_request_digest: str
    resolved_request_digest: str
    pass_configs_source: str = 'request'
    execution_input: object = None

    def validate(self, request):
        if request_digest(self.request) != self.resolved_request_digest:
            raise ValueError('prepared kernel request was mutated')
        if request_digest(request) not in (self.original_request_digest, self.resolved_request_digest):
            raise ValueError('prepared kernel belongs to a different request')


def prepare_kernel(request, *, prim_func=None, _run=None):
    """Resolve compiler options and capture once, without requiring a GPU.

    Existing profile entries call this automatically. Callers combining model and
    measurement may retain this object and pass it back as ``prepared=...``.
    Native objects remain in process; runtime replay still uses the fixed recipe
    and must match the recorded execution inputs and physical launch facts.
    """
    from ..entry import resolve
    from ..capture import capture, compiler_identity
    from .provenance import execution_input
    run = _run or (lambda name, fn: fn())
    original = request_digest(request)
    request = replace(request, **{f.name: _detach(getattr(request, f.name)) for f in fields(request)})
    if prim_func is None:
        resolved = run('entry', lambda: resolve(request))
        prim_func = resolved.prim_func
        configs, flags = dict(resolved.pass_configs), resolved.compile_flags
        config_source = getattr(resolved, 'pass_configs_source', 'request')
    else:
        configs, flags = request.pass_configs, request.compile_flags
        config_source = 'provided PrimFunc request'
    request = replace(request, pass_configs=normalize_pass_configs(configs),
                      compile_flags=normalize_compile_flags(flags))
    provenance = execution_input(request, prim_func, compiler_identity())
    captured = run('capture', lambda: capture(prim_func, target_arch=request.target_arch,
        pass_configs=request.pass_configs, device_kernel=request.device_kernel))
    return PreparedKernel(request, prim_func, captured, original, request_digest(request), config_source, provenance)


def obtain_prepared(request, *, prepared=None, prim_func=None, run=None):
    if prepared is None:
        return prepare_kernel(request, prim_func=prim_func, _run=run)
    if prim_func is not None:
        raise ValueError('provide prepared or prim_func, not both')
    prepared.validate(request)
    return prepared
