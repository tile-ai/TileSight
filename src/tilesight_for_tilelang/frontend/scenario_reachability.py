"""S4 execution reachability over the selected, fact-enriched structure.

Keep source nodes/identities and definition graphs intact. This publishes the
empty-domain flags and operation activity consumed by S5 and S6; it neither
chooses branches nor evaluates task bodies.
"""
from contextlib import ExitStack


def refresh_execution_reachability(module, query, *, root_active=True):
    """Return whether execution flags changed, using authoritative axis facts.

    Header expressions execute on entry even when the loop body is empty.
    Model extents (including explicit approximations) take precedence over the
    original source expression. Unknown extents never imply an empty body.
    """
    axes = {a['axis_id']: a for ctx in module.contexts.values() for a in ctx.axes}
    changed = False

    def visit(ref, reachable):
        nonlocal changed
        node = module.nodes[ref]
        empty = bool(node.attributes.get('empty_iteration_domain')) if node.kind == 'while' else False
        if reachable and node.kind == 'loop':
            axis = axes.get(node.attributes['axis_id'])
            extent = axis['extent'] if axis is not None else None
            ctx = module.contexts.get(node.entry_context_ref)
            if extent is None and ctx is not None:
                extent = query.resolve(node.expr_refs['extent'], ctx, 'structure')
            if extent is not None and extent.state == 'known':
                value = query.simplify(extent.value, ctx)
                empty = type(value).__name__ in ('IntImm', 'int') and int(value) == 0
                if not empty and ctx is not None and hasattr(value, 'dtype'):
                    # Prove emptiness over the enclosing domain, not at a
                    # representative task and not from an averaged count.
                    analyzer = query.analyzer(ctx)
                    with ExitStack() as guards:
                        for condition in ctx.condition_facts:
                            guards.enter_context(analyzer.constraint_scope(condition))
                        empty = analyzer.can_prove(query.t.EQ(value, 0))
            changed |= bool(node.attributes.get('empty_iteration_domain')) != empty
            node.attributes['empty_iteration_domain'] = empty
        for oid in node.operation_refs:
            operation = module.operations[oid]
            changed |= operation.active != reachable
            operation.active = reachable
        for edge, child in node.children:
            selected = node.kind != 'branch' or not node.selected_edge or edge == node.selected_edge
            visit(child, reachable and not empty and selected)

    visit(module.root_ref, root_active)
    if changed:
        query.invalidate(sealed=True)
    return changed
