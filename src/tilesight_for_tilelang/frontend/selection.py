"""S2 only selects literal conditions. No variable solver, representative or replay."""
def select(module):
    def inactive(ref):
        node = module.nodes[ref]
        for op in node.operation_refs:
            module.operations[op].active = False
        for _, child in node.children:
            inactive(child)

    def visit(ref, attachments=()):
        node = module.nodes[ref]
        node.entry_attachments = tuple(dict.fromkeys(attachments))
        if node.kind == 'branch':
            predicate = module.expressions[node.expr_refs['predicate']].raw
            if not node.ws_scope and type(predicate).__name__ in ('IntImm', 'bool'):
                edge = 'then' if bool(int(predicate)) else 'else'
                node.selected_edge, node.selection = edge, 'literal'
                for label, child in node.children:
                    if label == edge:
                        visit(child, attachments + ((node.expr_refs['predicate'], edge == 'then'),))
                    else:
                        inactive(child)
                return
            node.selection = 'retained_ws' if node.ws_scope else 'retained_pending_context'
        for _, child in node.children:
            visit(child)
    visit(module.root_ref)
    return module
