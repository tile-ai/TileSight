"""Structure-owned containment rewrites over stable source/query identities."""
from dataclasses import replace

from .contracts import StatementNode


def participant_loops(structure):
    """Hoist fixed ordinary loops above invariant pure-thread guards.

    The raw source/query inventory is untouched. A one-time condition owner
    precedes the loop; the inner branch is only a participation mask.
    """
    from tilelang import tvm
    from .structure_pass import walk_structure
    t = tvm.tirx
    nodes = tuple(walk_structure(structure.normalized_root))
    ws = tuple(n.source.path for n in nodes if n.ws is not None)
    by_source = {}
    for n in nodes:
        by_source.setdefault(n.source, []).append(n)
    records = []

    def under_or_above_ws(source):
        path = source.path
        return any(path[:len(w)] == w or w[:len(path)] == path for w in ws)

    def candidate(node):
        if node.kind != 'branch' or under_or_above_ws(node.source):
            return None
        # Do not duplicate sibling branches or one-time prefix/suffix effects.
        if tuple(r for r, _ in node.children) != ('then',):
            return None
        loop = node.child('then')
        if loop.kind != 'loop' or loop.attribute('thread_binding') is not None:
            return None
        if loop.attribute('kind') not in (t.ForKind.SERIAL, t.ForKind.UNROLLED):
            return None
        contexts = tuple(n for n in by_source.get(node.source, ()) if n.branch is not None)
        for n in contexts:
            condition = n.branch.condition.value if n.branch is not None else None
            if condition is None:
                return None
            variables, effects = [], []
            t.stmt_functor.post_order_visit(condition, lambda e:
                variables.append(e) if isinstance(e, t.Var) else
                effects.append(e) if isinstance(e, (t.BufferLoad, t.Call)) else None)
            threads = [a.variable for a in n.context.axes if a.execution == 'thread']
            if effects or not variables or any(not any(v.same_as(a) for a in threads) for v in variables):
                return None
        loop_nodes = by_source.get(loop.source, ())
        domains = {(n.loop.numeric_minimum, n.loop.numeric_extent) for n in loop_nodes if n.loop is not None}
        if not contexts or not loop_nodes or len(domains) != 1:
            return None
        minimum, extent = next(iter(domains))
        if type(minimum) is not int or type(extent) is not int or extent < 0:
            return None
        # A narrowed thread box must not disguise a thread-dependent header.
        for operand in ('minimum', 'extent'):
            uses = [u for u in structure.queries.index.uses if u.source == loop.source and u.operand == operand]
            results = [r for r in structure.queries.results if r.request.use_id in {u.use_id for u in uses}]
            thread_ids = {c.symbol_id for c in structure.queries.index.coordinates if c.kind == 'thread'}
            if any(not r.value_attribution_complete or thread_ids.intersection(r.value_coordinate_ids) for r in results):
                return None
            # Header expressions in the original syntax must not directly use
            # physical thread coordinates. Resolved domains above supply values.
            expr = loop.attribute('min' if operand == 'minimum' else 'extent')
            variables = []
            t.stmt_functor.post_order_visit(expr, lambda e: variables.append(e) if isinstance(e,t.Var) else None)
            threads = [a.variable for n in contexts for a in n.context.axes if a.execution == 'thread']
            if any(any(v.same_as(a) for a in threads) for v in variables):
                return None
        return loop

    def visit(node):
        loop = candidate(node)
        if loop is not None:
            body = visit(loop.child('body'))
            mask = replace(node, attributes=node.attributes + (('participant_mask_only', True),),
                           children=(('then', body),))
            moved = replace(loop, children=(('body', mask),))
            evaluation = replace(node, kind='condition_evaluation', children=())
            records.append((node.source.node_id, loop.source.node_id,
                            'participant_guard_inside_fixed_loop', 'condition_owner_before_loop'))
            return StatementNode('sequence', node.source, node.statement,
                                 (('topology_rewrite', 'participant_loop'),),
                                 (('condition', evaluation), ('loop', moved)))
        return replace(node, children=tuple((r, visit(c)) for r, c in node.children))
    root = visit(structure.raw_root)
    return root, tuple(records)
