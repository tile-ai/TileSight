"""Expand exact Boolean aliases before factoring; never select a path."""


def condition_terms(q, ref, ctx, polarity=True, seen=frozenset()):
    if ref in seen or len(seen) >= 64:
        return ((ref, polarity),)
    seen = seen | {ref}
    e = q.m.expressions[ref]
    children = dict(e.children)
    if e.opcode == 'Not':
        return condition_terms(q, children['value'], ctx, not polarity, seen)
    if (e.opcode == 'And' and polarity) or (e.opcode == 'Or' and not polarity):
        return tuple(term for _, c in e.children for term in condition_terms(q, c, ctx, polarity, seen))
    origin = q.m.contexts.get(q.expression_contexts.get(ref), ctx)
    did = origin.lexical_env.get(e.symbol_ref) if e.symbol_ref else (
        origin.memory_env.get(e.storage_ref) if e.opcode == 'BufferLoad' else None)
    if did and e.dtype == 'bool':
        source = q.sources.node(did, ref if e.opcode == 'BufferLoad' else None, ctx)
        if source.kind == 'bind' or (source.kind == 'store' and source.coverage == 'exact'
                                    and source.visibility == 'ordered_actor'):
            edge = source.edges[0]
            return condition_terms(q, edge.ref, ctx, polarity, seen)
    return ((ref, polarity),)
