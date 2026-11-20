"""Value projection over shared source nodes; no pass-specific fallback."""
from ..contracts import Fact


def memory_value(q, did, read, ctx, purpose, seen=None):
    seen = set() if seen is None else seen
    token = (did, read, ctx.context_id)
    if token in seen:
        return Fact.unresolved('symbolic_recurrence', ctx.context_id)
    if len(seen) >= min(q.session.budget.definitions, 256):
        return Fact.unresolved('query_definition_budget', ctx.context_id)
    if token in q.session.values:
        return q.session.values[token]
    value = _memory_value(q, did, read, ctx, purpose, seen | {token})
    if value.reason not in ('loop_backedge_pending', 'recursive_definition', 'query_expression_budget', 'query_definition_budget'):
        q.session.values[token] = value
    return value


def _memory_value(q, did, read, ctx, purpose, seen):
    node = q.sources.node(did, read, ctx)
    if node.visibility == 'unproved':
        from .protocol_publication import project
        published = project(q, did, read, ctx, purpose)
        if published is not None:
            return published
    if node.kind == 'store' and node.coverage == 'exact' and node.visibility == 'ordered_actor':
        edge = node.edges[0]
        value = q.resolve(edge.ref, q.session.writer_context(edge.context_ref, ctx, edge.bindings, inherit_facts=True), purpose)
        return Fact(value.state, value.value, value.certainty, ctx.context_id, value.reason,
                    tuple(dict.fromkeys((did,) + value.origins)), value.value_range)
    if node.kind in ('forward', 'last_write') or (node.kind == 'store' and node.coverage == 'disjoint'):
        edge = node.edges[0]
        return memory_value(q, edge.ref, read, q.session.bound_context(ctx, edge.bindings), purpose, seen)
    if node.kind == 'guarded_merge':
        if node.visibility == 'unproved':
            return Fact.unresolved('cross_actor_visibility_unproved', ctx.context_id)
        # All alternatives remain in the graph. A unique proved path may be
        # projected; equal local values can be folded without choosing a path.
        values = [memory_value(q, e.ref, read, ctx, purpose, seen) for e in node.edges]
        if values and all(v.state == 'known' for v in values):
            first = values[0]
            if all(q.tvm.ir.structural_equal(first.value, v.value) for v in values):
                return Fact('known', first.value,
                    'assumed' if any(v.certainty == 'assumed' for v in values) else 'exact',
                    ctx.context_id, origins=tuple(dict.fromkeys(r for v in values for r in v.origins)))
        return Fact.unresolved('guarded_definition_unselected', ctx.context_id)
    if node.kind == 'publication' and node.visibility == 'published':
        values = [q.resolve(e.ref, q.session.writer_context(e.context_ref, ctx, e.bindings), purpose)
                  for e in node.edges]
        if values and all(v.state == 'known' and type(v.value).__name__ in ('IntImm', 'FloatImm') for v in values):
            if all(q.tvm.ir.structural_equal(values[0].value, v.value) for v in values):
                return Fact.known(values[0].value, ctx.context_id, (did,))
    if node.kind in ('loop_header', 'loop_exit'):
        d = q.m.definitions[did]
        storage = q.m.storages[q.m.expressions[read].storage_ref]
        from .access import same_actor_visible
        if same_actor_visible(q, storage, q.m.contexts[d.context_ref], did, read):
            from .loops import previous_overwrite
            result = previous_overwrite(q, d, q.m.expressions[read], ctx, purpose)
            if result is None:
                from .loops import guarded_previous_overwrite
                result = guarded_previous_overwrite(q, d, q.m.expressions[read], ctx, purpose)
            if result is None:
                from .loops import elementwise_overwrite
                result = elementwise_overwrite(q, d, q.m.expressions[read], ctx, purpose)
            if result is None:
                result = q.affine_recurrence(d, q.m.expressions[read], ctx, purpose)
            if result is None:
                from .loops import minmax_reduction
                result = minmax_reduction(q, d, q.m.expressions[read], ctx, purpose)
            if result is not None:
                return result
    reason = 'memory_visibility_unproved' if node.kind == 'store' and node.visibility == 'unproved' else node.reason
    return Fact.unresolved(reason or ('memory_version_' + node.kind), ctx.context_id)
