"""TileLang 0.1.12 public operation completion, independent of workload.

Sources: language/copy_op.py (copy retains synchronous semantics even with
TMA preference); language/gemm_op.py (ordinary GEMM inserts its wait).
Explicit async/TMA/WGMMA interfaces retain their protocol obligations.
"""


def classify(op):
    semantic = op.semantics
    name = semantic['opcode']
    annotations = semantic.get('annotations')
    if not isinstance(annotations, dict):
        return semantic['completion']
    async_flags = ('no_implicit_async_commit_wait', 'is_async_copy', 'is_tma_copy',
                   'is_wgmma', 'is_tcgen05')
    for flag in async_flags:
        value = annotations.get(flag)
        if value is not None and (type(value).__name__ not in ('IntImm', 'int', 'bool') or int(value) != 0):
            return semantic['completion']
    if name == 'tl.tileop.gemm':
        wait = next((p.resolved_value for p in op.operands if p.operand_id.endswith('/arg:15')), None)
        if wait is None or wait.state != 'known' or type(wait.value).__name__ not in ('IntImm', 'int') or int(wait.value) != 0:
            return semantic['completion']
    if name in ('tl.tileop.copy', 'tl.tileop.gemm', 'tl.tileop.fill', 'tl.tileop.reduce'):
        return 'synchronous'
    return semantic['completion']
