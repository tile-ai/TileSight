"""Independent IR inventory checks for this experimental entry."""
from .extraction import key


def audit_source(prim, module):
    from tilelang import tvm
    inventory = {'For': set(), 'While': set(), 'BufferStore': set(), 'Call': set()}
    def visit(obj):
        name = type(obj).__name__
        if name in inventory:
            inventory[name].add(key(obj))
    tvm.tirx.stmt_functor.post_order_visit(prim.body, visit)
    mapped = {'For': {key(n.raw) for n in module.nodes.values() if n.kind == 'loop'},
              'While': {key(n.raw) for n in module.nodes.values() if n.kind == 'while'},
              'BufferStore': {key(n.raw) for n in module.nodes.values() if n.kind == 'store'},
              'Call': {key(e.raw) for e in module.expressions.values() if e.opcode == 'Call'}}
    mapped['Call'].update(key(e) for e in module.expression_origins.values() if type(e).__name__ == 'Call')
    errors = []
    for kind in inventory:
        if inventory[kind] - mapped[kind]:
            errors.append(dict(code='source_inventory_missing', kind=kind,
                               count=len(inventory[kind] - mapped[kind])))
    checked = 0
    for op in module.operations.values():
        if not op.active:
            continue
        checked += 1
        ctx = module.contexts[op.execution_context_ref]
        ancestor = module.nodes[op.owner_node_ref]
        edge = None
        while ancestor.parent_ref:
            parent = module.nodes[ancestor.parent_ref]
            edge = next(label for label, child in parent.children if child == ancestor.node_id)
            if parent.kind == 'branch':
                expected = (parent.expr_refs['predicate'], edge == 'then')
                if expected not in ctx.source_reachability:
                    errors.append(dict(code='ancestor_condition_lost', operation=op.instance_id,
                                       branch=parent.node_id))
            if parent.kind == 'while' and (parent.expr_refs['condition'], True) not in ctx.source_reachability:
                errors.append(dict(code='ancestor_condition_lost', operation=op.instance_id, loop=parent.node_id))
            if parent.kind in ('loop', 'while') and parent.attributes['axis_id'] not in {a['axis_id'] for a in ctx.axes}:
                errors.append(dict(code='ancestor_axis_lost', operation=op.instance_id, loop=parent.node_id))
            ancestor = parent
    return dict(native_unique_nodes={k: len(v) for k, v in inventory.items()},
                active_operations_checked=checked, errors=errors)
