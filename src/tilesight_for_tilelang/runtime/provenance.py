"""Match compilation inputs; generated CUDA is an independently recorded output."""
import hashlib
import json
from pathlib import Path

SCHEMA = 'kernel-execution-input/v1'


def execution_input(request, prim_func, compiler):
    """Record before lowering mutates compiler objects. Never gate pure analysis."""
    try:
        source = Path(request.file)
        facts = dict(
            source_sha256=hashlib.sha256(source.read_bytes()).hexdigest() if source.is_file() else None,
            source_ir_sha256=hashlib.sha256(prim_func.script(show_meta=True).encode()).hexdigest(),
            function=request.function, factory_args=dict(request.factory_args),
            specialization=dict(request.specialization), prim_func_name=request.prim_func_name,
            device_kernel=request.device_kernel, target_arch=request.target_arch,
            pass_configs=dict(request.pass_configs or {}),
            compile_flags=list(request.compile_flags) if request.compile_flags is not None else None,
            bindings_digest=hashlib.sha256(json.dumps(dict(request.bindings), sort_keys=True,
                separators=(',', ':'), allow_nan=False).encode()).hexdigest(), compiler=dict(compiler))
        if getattr(request, 'runtime_inputs', None):
            facts['runtime_inputs'] = dict(request.runtime_inputs)
        encoded = json.dumps(facts, sort_keys=True, separators=(',', ':'), allow_nan=False)
        return dict(schema=SCHEMA, status='complete', sha256=hashlib.sha256(encoded.encode()).hexdigest(), facts=facts)
    except (AttributeError, OSError, TypeError, ValueError) as error:
        return dict(schema=SCHEMA, status='unavailable', reason=str(error))


def _valid(record):
    if not record or record.get('schema') != SCHEMA or record.get('status') != 'complete':
        return False
    facts = record.get('facts', {})
    if not facts.get('source_ir_sha256') or not facts.get('compiler'):
        return False
    try:
        text = json.dumps(facts, sort_keys=True, separators=(',', ':'), allow_nan=False)
        return hashlib.sha256(text.encode()).hexdigest() == record.get('sha256')
    except (TypeError, ValueError):
        return False


def compilation_association(identity, receipt):
    """Return problems and diagnostics, with strict compatibility for old receipts."""
    left, right = identity.get('execution_input'), receipt.get('execution_input')
    a, b = identity.get('kernel_source_sha256'), receipt.get('kernel_source_sha256')
    if _valid(left) and _valid(right):
        if left['sha256'] != right['sha256']:
            keys = sorted(k for k in set(left['facts']) | set(right['facts'])
                          if left['facts'].get(k) != right['facts'].get(k))
            return ['execution inputs mismatched: ' + ', '.join(keys)], []
        if not a or not b:
            return ['generated CUDA provenance missing'], []
        diagnostics = [] if a == b else [dict(code='generated_cuda_differs',
            message='Execution inputs match; generated CUDA differs. Inspect compiler-output/model differences separately.',
            model_sha256=a, runtime_sha256=b)]
        return [], diagnostics
    # An invalid new complete record cannot silently downgrade to the old policy.
    if any(r and r.get('status') == 'complete' and not _valid(r) for r in (left, right)):
        return ['execution input provenance invalid'], []
    if not a or not b or a != b:
        return ['driver kernel_source_sha256 missing or mismatched'], []
    return [], []
