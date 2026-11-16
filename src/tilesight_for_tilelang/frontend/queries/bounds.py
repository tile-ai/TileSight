"""Private expressions for range proofs, never substituted into program values."""


def bound_expression(q, ref, ctx, *, budget=128):
    """Follow only proved value sources; opaque leaves become independent symbols.

    Exact store matching and visibility come from the common source graph. A
    missing writer, recurrence or unknown effect stays opaque. This projection
    may expose an explicit cap without claiming the capped value is known.
    """
    cache, active = {}, set()

    def project(r, c):
        token = (r, c.context_id)
        if token in cache:
            return cache[token]
        e = q.m.expressions[r]
        if not e.dtype or q.tvm.DataType(e.dtype).lanes != 1:
            return e.raw
        opaque = q.t.Var('bound_leaf_' + str(len(cache)), e.dtype)
        cache[token] = opaque
        if len(cache) > budget or token in active:
            return opaque
        active.add(token)
        try:
            fact = q.resolve(r, c, 'structure')
            if fact.state == 'known' and hasattr(fact.value, 'dtype'):
                result = fact.value
            elif e.opcode == 'BufferLoad':
                origin = q.m.contexts[q.expression_contexts.get(r, c.context_id)]
                did = origin.memory_env.get(e.storage_ref)
                result = memory(did, r, c, set()) if did else opaque
                if result is None:
                    result = opaque
            elif e.symbol_ref:
                origin = q.m.contexts[q.expression_contexts.get(r, c.context_id)]
                d = q.m.definitions.get(origin.lexical_env.get(e.symbol_ref))
                result = project(d.rhs_ref, q.session.writer_context(d.context_ref, c,
                    inherit_facts=True)) if d and d.kind == 'bind' else opaque
            elif e.opcode in ('Add', 'Sub', 'Mul', 'FloorDiv', 'FloorMod', 'Min', 'Max', 'Cast'):
                result = q.rewrite(e.raw, [(q.m.expressions[ch].raw, project(ch, c))
                                          for _, ch in e.children])
            else:
                result = opaque
            cache[token] = result
            return result
        finally:
            active.remove(token)

    def memory(did, read, c, seen):
        token = (did, read, c.context_id)
        if token in seen or len(seen) >= budget:
            return None
        node = q.sources.node(did, read, c)
        if node.kind == 'store' and node.coverage == 'exact' and node.visibility == 'ordered_actor':
            edge = node.edges[0]
            return project(edge.ref, q.session.writer_context(edge.context_ref, c,
                           edge.bindings, inherit_facts=True))
        if node.kind in ('forward', 'last_write') or (node.kind == 'store' and node.coverage == 'disjoint'):
            edge = node.edges[0]
            return memory(edge.ref, read, q.session.bound_context(c, edge.bindings), seen | {token})
        return None

    return project(ref, ctx)
