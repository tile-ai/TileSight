"""Element-local source projection, without publication or payload evaluation.

The read stays in its original context. Each candidate uses its own writer
context; branch proofs are audit records, never combined as arithmetic facts.
"""
from .contracts import SourceEdge, SourceNode


def project_sources(q, did, read, ctx, *, target=None):
    from .access import match
    from .loops import loop_source
    active, completed, visited = set(), {}, set()
    proofs = []

    def walk(ref, state):
        token = (ref, q.session.identity(state))
        if token in active:
            return None, 'recursive_definition'
        if token in completed:
            return completed[token]
        if not ref:
            return None, 'missing_definition'
        visited.add(token)
        if len(visited) > min(q.session.budget.definitions, 256):
            return None, 'query_definition_budget'
        active.add(token)
        try:
            result = step(ref, state)
        finally:
            active.remove(token)
        if not result[1]:
            completed[token] = result
        return result

    def step(ref, state):
        d = q.m.definitions[ref]
        if ref == target:
            return (ref, state), None
        shared = q.m.storages.get(d.symbol_ref, {}).get('scope', '').startswith('shared')
        writer = q.session.writer_context(d.context_ref, state,
            relation='independent' if shared else 'same_instance')
        if d.kind == 'store':
            if match(q, read, state, d.address_ref, writer, independent_threads=shared) is False:
                proofs.append((ref, 'disjoint', d.context_ref))
                return walk(q.m.contexts[d.context_ref].memory_env.get(d.symbol_ref), state)
        elif d.kind == 'guarded_merge':
            if not d.alternatives:
                return None, 'missing_definition'
            paths = []
            for guards, alternate in d.alternatives:
                value, error = walk(alternate, state)
                if error:
                    return None, error
                paths.append(value)
                proofs.append((ref, 'alternative', alternate, guards))
            first = paths[0]
            if all(p[0] == first[0] and q.session.identity(p[1]) == q.session.identity(first[1]) for p in paths):
                return first, None
        elif d.kind in ('loop_header', 'loop_exit'):
            node = loop_source(q, d, read, state)
            if node.kind in ('forward', 'last_write') and node.coverage == 'exact' and len(node.edges) == 1:
                edge = node.edges[0]
                proofs.append((ref, edge.kind, edge.ref))
                return walk(edge.ref, q.session.bound_context(state, edge.bindings))
            if node.reason == 'loop_backedge_pending':
                return None, node.reason
        elif d.kind == 'publication' and target is not None:
            # A newer completed snapshot delegates only untouched elements.
            proofs.append((ref, 'publication_base', d.input_refs))
            return walk(d.input_refs[0] if d.input_refs else None, state)
        elif d.kind == 'effect':
            # This branch only inspects registered effect targets. Restricted
            # resolution prevents address evaluation from opening publications.
            effect = q.sources._node(ref, read, state, False)
            if effect.kind == 'forward' and effect.coverage == 'disjoint':
                proofs.append((ref, 'disjoint_effect', d.context_ref))
                return walk(effect.edges[0].ref, state)
        return (ref, state), None

    with q.session.structural():
        result, error = walk(did, ctx)
    if error:
        q.session.note_transient(error)
        d = q.m.definitions.get(did)
        edges = (() if d is None else tuple(SourceEdge('alternative', r, guards=g)
                 for g, r in d.alternatives) + tuple(SourceEdge('prior', r) for r in d.input_refs))
        return SourceNode(did, 'unknown', edges, reason=error, path_proofs=tuple(proofs))
    ref, state = result
    if ref != did or target == did:
        bindings = tuple((s, v) for s, v in state.coordinate_bindings.items()
                         if ctx.coordinate_bindings.get(s) != v)
        return SourceNode(did, 'forward', (SourceEdge('prior', ref, bindings=bindings),),
                          coverage='exact', path_proofs=tuple(proofs))
    return SourceNode(did, q.m.definitions[did].kind, path_proofs=tuple(proofs))


def publication_reaches(q, target, read, ctx):
    storage = q.m.definitions[target].symbol_ref
    # Inside a thread arm, memory_env alone omits concurrent sibling writes.
    # Only closed joins are refined in this implementation.
    if any(storage in storages for _, storages in ctx.interference_scopes):
        return False
    origin = ctx.memory_env.get(storage)
    if origin == target and storage in ctx.unpublished_shared:
        return False
    projected = project_sources(q, origin, read, ctx, target=target)
    return bool(projected.kind == 'forward' and len(projected.edges) == 1
                and projected.edges[0].ref == target)
