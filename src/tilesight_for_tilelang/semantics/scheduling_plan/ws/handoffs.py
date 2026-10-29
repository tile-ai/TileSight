"""Locate recurrent handoff scopes from captured WS associations, not loop names.

The complete tree is retained by prepare.py. These are structural candidates,
not a claim that equal loop ordinals identify the same barrier generation.
"""
from dataclasses import replace
from .contracts import HandoffEndpoint, HandoffGroup
from ...ws_structure.associations import connected_components
from ..loop_instances import integer_header


def within(path, parent):
    return path[:len(parent)] == parent


def _selector(loop, barrier, by_ref, candidates):
    """A then-path equality binds this selector to an outer coordinate."""
    from tilelang import tvm
    t = tvm.tirx
    outer = {by_ref[p].loop.variable for p in candidates
             if p != loop.occurrence and within(loop.occurrence, p)}
    if not outer:
        return False

    def atoms(expr):
        if isinstance(expr, t.And):
            yield from atoms(expr.a)
            yield from atoms(expr.b)
        else:
            yield expr

    for node in by_ref.values():
        fact = node.execution_condition or node.participation or node.branch
        if fact is None or not within(node.occurrence, loop.occurrence):
            continue
        if not any(label == 'then' and within(barrier.occurrence, child.occurrence)
                   for label, child in node.children):
            continue
        for expr in atoms(fact.condition.value):
            if not isinstance(expr, t.EQ):
                continue
            for a, b in ((expr.a, expr.b), (expr.b, expr.a)):
                if not isinstance(a, t.Var) or not a.same_as(loop.loop.variable):
                    continue
                variables = set()
                t.stmt_functor.post_order_visit(b, lambda n: variables.add(n) if isinstance(n, t.Var) else None)
                if loop.loop.variable not in variables and variables and variables <= outer:
                    return True
    return False


def locate_handoffs(scope, by_ref, bindings):
    endpoints, findings = [], []
    roles = {r.role_id: r for r in scope.roles}
    owners = {ref: r.role_id for r in scope.roles for ref in r.operation_refs}
    associated = {ref for a in scope.role_associations for ref in (a.contribution_ref, a.wait_ref)}
    for barrier in scope.barrier_references:
        role = roles.get(owners.get(barrier.operation_ref))
        if barrier.operation_ref not in associated or role is None:
            continue
        candidates = tuple(p for p in role.loop_refs if p in by_ref and
                           within(barrier.occurrence, p) and by_ref[p].loop.execution == 'temporal')
        selectors = tuple(p for p in candidates if _selector(by_ref[p], barrier, by_ref, candidates))
        eligible = tuple(p for p in candidates if p not in selectors)
        carrier = max(eligible, key=len) if eligible else None
        endpoints.append(HandoffEndpoint(barrier.operation_ref, role.role_id, carrier,
            candidates, selectors, 'selector_equality' if selectors else
            'nearest_recurring_scope_candidate' if carrier is not None else 'outside_role_loop'))

    # A one-trip enclosing scope is not a second recurrent core. Its own
    # contribution/wait is retained as a boundary endpoint, never deleted.
    for i, endpoint in enumerate(endpoints):
        p = endpoint.carrier
        if p is not None and integer_header(by_ref[p].loop.extent, bindings) == 1 and any(
                e.source_role_ref == endpoint.source_role_ref and e.carrier is not None
                and e.carrier != p and within(e.carrier, p) for e in endpoints):
            endpoints[i] = replace(endpoint, carrier=None, basis='single_trip_enclosing_boundary')

    carriers = tuple(dict.fromkeys(e.carrier for e in endpoints if e.carrier is not None))
    for p in carriers:
        if any(q != p and within(q, p) for q in carriers):
            findings.append((p, 'ws_nested_handoff_carriers',
                'Nested recurring handoff candidates retained; generation alignment belongs to P2.'))
    return tuple(endpoints), carriers, tuple(findings)


def group_handoffs(prefix, endpoints, loops, associations):
    from tilelang import tvm
    from ...participant_domains import integer
    by_endpoint = {e.operation_ref: e for e in endpoints}
    by_path = {l.occurrence: l for l in loops}
    edges, links = [], []
    for i, a in enumerate(associations):
        left, right = by_endpoint.get(a.contribution_ref), by_endpoint.get(a.wait_ref)
        if left is None or right is None or left.carrier is None or right.carrier is None:
            continue
        edges.append((left.carrier, right.carrier))
        links.append((i, left.carrier, right.carrier))
    groups, findings = [], []
    for i, members in enumerate(connected_components(tuple(by_path), edges)):
        selected = [by_path[p] for p in members]
        extents = [l.effective_extent for l in selected]
        counts = [integer(e) for e in extents]
        if any(e is None for e in extents):
            relation = 'unresolved'
        elif all(n is not None for n in counts):
            relation = 'equal' if len(set(counts)) <= 1 else 'different'
        else:
            relation = ('same_symbolic_expression' if all(tvm.ir.structural_equal(extents[0], e)
                        for e in extents[1:]) else 'parameterized')
        groups.append(HandoffGroup(prefix + ':handoff:' + str(i),
            tuple(l.loop_ref for l in selected), tuple(dict.fromkeys(l.role_ref for l in selected)),
            tuple(j for j, a, b in links if a in members and b in members), relation))
        active = [l for l in selected if l.activation != 'inactive']
        for role in dict.fromkeys(l.role_ref for l in active):
            owned = [l for l in active if l.role_ref == role]
            if len(owned) > 1:
                findings.append((owned[1].occurrence, 'ws_multiple_recurrent_loops_per_role',
                    'Multiple active carriers of one role share a handoff component; ordered candidates retained.'))
    return tuple(groups), tuple(findings)
