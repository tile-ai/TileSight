"""Attach compiler-proved read implementation to frozen semantic work."""


def global_read_engine(op, module):
    if op.semantics['opcode'] != 'buffer_load':
        return None
    from tilelang import tvm
    expr = module.expressions[module.source_operations[op.source_id]['expr_ref']].raw
    if not isinstance(expr, tvm.tirx.BufferLoad) or expr.buffer.scope() != 'global':
        return None
    facts = [f for f in module.global_read_engines if f.storage.same_as(expr.buffer.data)]
    if facts and all(f.engine == 'cp_async' for f in facts):
        return 'cp_async'
    return None
