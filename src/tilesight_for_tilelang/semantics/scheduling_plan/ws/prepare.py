"""Prepare role-local order, coordinates and operands without solving edges."""
from dataclasses import replace
from .contracts import PreparedNode, PreparedOperation, PreparedRole, RoleLoop, WSPreparedScope
from ..contracts import PlanDiagnostic
from ..loop_instances import binding_key, cost_weight, integer_header, iterations
from ...structure_pass import walk_structure
from ...value_binding import operation_identity
from ...participant_domains import specialize_participants
from ...ws_structure.recognition import ADDRESSED_BARRIERS
from ...operations import _SYNC_CALLS
from ..conditions.simplify import simplify as simplify_expression


def prepare_ws(node, inventory, *, boundary_ref, bindings=(), mode='cap16', incoming_guards=(), query_index=None, structure_nodes=(), compiler_layout_facts=()):
    from tilelang import tvm
    from .conditions import prepare_operand_guards, excludes_operation
    t = tvm.tirx
    analyzer = tvm.arith.Analyzer()
    scope = node.ws
    prefix = boundary_ref + ':ws'
    nodes = tuple(walk_structure(node))
    by_ref = {n.occurrence: n for n in nodes}
    role_ids = {role.role_id: prefix + ':role:' + str(i) for i, role in enumerate(scope.roles)}
    owners = {ref: role_ids[role.role_id] for role in scope.roles for ref in role.operation_refs}
    role_of_node = {}
    for role in scope.roles:
        for n in nodes:
            if any(n.occurrence[:len(p)] == p for p in role.fragment_refs):
                role_of_node[n.occurrence] = role_ids[role.role_id]
    sites = {}
    for op in inventory:
        if op.site.occurrence in by_ref:
            sites.setdefault(op.site.occurrence, []).append(op)
    issues, main, loops, operations, expansions = [], {}, [], [], []

    def issue(n, code, why):
        issues.append(PlanDiagnostic(code, prefix + ':' + str(n.occurrence), n.source.node_id, why))

    for code in scope.issues:
        issue(node, code, 'Inherited concrete WS structure issue.')
    def subst(value, local):
        if value is None or not isinstance(value, t.PrimExpr):
            return value
        env = {b.variable: t.IntImm(b.variable.dtype, b.actual_value) for b in local if b.actual_value is not None}
        # P1 owns structural branch elimination after its loop bindings are
        # known.  Use the common typed canonicalizer so boolean bitwise forms
        # emitted by TileLang become ordinary logical expressions before the
        # arithmetic analyzer decides whether a branch is dead.  P2 still
        # evaluates genuinely round-dependent predicates on its own axis.
        return simplify_expression(value, analyzer, env)

    inherited = tuple((subst(p.value, bindings), True, node.occurrence, 'inherited_context')
                      for p in node.context.predicates)
    inherited += tuple((subst(g, bindings), True, node.occurrence, 'enclosing_execution') for g in incoming_guards)

    inactive_scope = node.context.empty or any((type(e).__name__ == 'IntImm' or type(e) in (int, bool)) and not bool(int(e)) for e,_,_,_ in inherited)

    from .handoffs import locate_handoffs, group_handoffs
    endpoints, carriers, findings = locate_handoffs(scope, by_ref, bindings)
    if not carriers and not inactive_scope and any(role.loop_refs for role in scope.roles):
        issue(node, 'ws_handoff_selection_unavailable',
              'Role loops retained; current addressed associations do not identify a recurrent handoff group.')
    for path, code, why in findings:
        issue(by_ref[path], code, why)
    for role in scope.roles:
        refs = tuple(p for p in role.loop_refs if p in carriers)
        for p in refs:
            current = by_ref[p]
            header = current.loop
            ordinal = t.Var('ws_round_' + str(len(loops)), str(header.variable.dtype))
            minimum = subst(header.minimum.value, bindings)
            extent = subst(header.extent.value, bindings)
            coordinate = None if minimum is None else tvm.arith.Analyzer().simplify(minimum + ordinal)
            identity = prefix + ':loop:' + str(p)
            activation = 'inactive' if inactive_scope or current.context.empty or integer_header(header.extent, bindings) == 0 else 'active'
            loops.append(RoleLoop(identity, role_ids[role.role_id], p, header, ordinal, coordinate, activation, minimum, extent))
            main[p] = identity
            if activation != 'inactive' and (minimum is None or header.extent.value is None):
                issue(current, 'ws_role_loop_header_unresolved', 'Original symbolic header retained; its unresolved fields need binding.')

    groups, findings = group_handoffs(prefix, endpoints, loops, scope.role_associations)
    for path, code, why in findings:
        issue(by_ref[path], code, why)

    def build(n, local, inside=False, inactive=False, predicates=(), unresolved_weight=False):
        identity = prefix + ':node:' + str(n.occurrence) + ':' + binding_key(local)
        dead = inactive or n.context.empty or n.status == 'inactive'
        role = role_of_node.get(n.occurrence)
        own = []
        for op in sites.get(n.occurrence, ()):
            ref = operation_identity(op.site)
            target = ref + ':ws-instance:' + prefix + ':' + binding_key(local)
            participation = specialize_participants(n, local) if not dead else n.context.participants
            operand_guards = prepare_operand_guards(op.site, n, local, query_index, inactive=dead)
            op_dead = dead or excludes_operation(operand_guards)
            for guard in operand_guards:
                if guard.status == 'unresolved':
                    issue(n, 'ws_operand_guard_unresolved', ref + ': ' + ', '.join(guard.reasons))
            sync = op.site.name in _SYNC_CALLS or op.site.name in ADDRESSED_BARRIERS
            arguments = tuple(subst(a, local) for a in getattr(op.site.expression, 'args', ())) if sync else ()
            operations.append(PreparedOperation(target, ref, identity, owners.get(ref),
                'inactive' if op_dead else 'active', local, (0, 1) if op_dead else None if unresolved_weight else cost_weight(local),
                participation, op.issuer, op.site, n, predicates, arguments, operand_guards))
            own.append(target)
        if not dead and n.status == 'unknown_context':
            issue(n, 'ws_context_unresolved', 'Captured context is unresolved at this occurrence.')
        if n.ws is not None and n is not node:
            issue(n, 'ws_nested_scope_unprepared', 'Nested WS scope retained without combining roles.')
        temporal = n.loop is not None and n.loop.execution == 'temporal'
        primary = n.occurrence in main
        kind = 'role_loop' if primary else ('element_domain' if n.loop is not None and not temporal else n.kind)
        if primary:
            inside = True
            dead |= integer_header(n.loop.extent, local) == 0
        if temporal and inside and not primary and not dead:
            lo, count = integer_header(n.loop.minimum, local), integer_header(n.loop.extent, local)
            if lo is None or count is None or count < 0:
                issue(n, 'ws_inner_loop_header_unresolved', 'Inner temporal loop cannot be instantiated; header and subtree retained.')
                kind = 'unresolved_loop'
                unresolved_weight = True
            else:
                reps = count if mode == 'full' else min(count, 16)
                expansions.append(dict(node_id=identity, minimum=lo, extent=count,
                    representatives=reps, mode=mode, status='exact' if reps == count else 'representative'))
                children = tuple((str(b.representative_index) + ':' + label,
                    visit(child, local + (b,), inside, False, predicates, unresolved_weight))
                    for b in iterations(n, lo, count, mode) for label, child in n.children)
                if not count:
                    children = tuple((label, visit(child, local, inside, True, predicates, unresolved_weight)) for label,child in n.children)
                return PreparedNode(identity, 'serial_instances', n.occurrence, children, tuple(own), role,
                    activation='inactive' if not count else 'active', original=n)
        fact = n.execution_condition or (n.participation if n.participation is not None else n.branch)
        condition = subst(fact.condition.value, local) if fact is not None else None
        classification = ('participant' if n.participation is not None else
                          'coordinate' if n.execution_condition is not None else 'uniform') if fact is not None else ''
        if fact is not None:
            kind = 'participant_group' if n.participation is not None else 'guarded_group'
            if condition is None and not dead:
                issue(n, 'ws_condition_unresolved', 'Condition expression unavailable; alternatives retained.')
        children = []
        known = int(condition) if type(condition).__name__ == 'IntImm' else condition if type(condition) is bool else None
        for label, child in n.children:
            child_dead = dead or known is not None and label in ('then', 'else') and ((label == 'then') != bool(known))
            guards = predicates
            if fact is not None and label in ('then', 'else'):
                guards += ((condition, label == 'then', n.occurrence, classification),)
            children.append((label, visit(child, local, inside, child_dead, guards, unresolved_weight)))
        return PreparedNode(identity, kind, n.occurrence, tuple(children), tuple(own), role,
            main.get(n.occurrence), condition, classification, 'inactive' if dead else 'active', n)

    def visit(n, local, inside=False, inactive=False, predicates=(), unresolved_weight=False):
        return replace(build(n,local,inside,inactive,predicates,unresolved_weight),bindings=local)

    root = visit(node, bindings, inactive=inactive_scope, predicates=inherited)
    prepared_nodes = []
    def walk(n):
        prepared_nodes.append(n)
        for _,child in n.children:walk(child)
    walk(root)
    roles = tuple(PreparedRole(role_ids[role.role_id], role.participants,
        tuple(n.node_id for n in prepared_nodes if n.occurrence in role.fragment_refs),
        tuple(l.loop_ref for l in loops if l.role_ref == role_ids[role.role_id]),
        tuple(o.instance_id for o in operations if o.role_ref == role_ids[role.role_id]), 'inactive' if inactive_scope else role.activation, role.role_id)
        for role in scope.roles)
    if len({o.instance_id for o in operations}) != len(operations):
        raise ValueError('duplicate WS prepared operation')
    result = WSPreparedScope(prefix, scope.scope_id, boundary_ref, root, roles, tuple(loops), tuple(operations),
        tuple(o.instance_id for o in operations if o.site.name in _SYNC_CALLS or o.site.name in ADDRESSED_BARRIERS),
        scope.barrier_references, tuple(issues), tuple(expansions), mode, bindings, inherited,
        scope.role_associations, scope.role_components, endpoints, groups)
    from .persistent.recognition import identify_candidates
    from .persistent.domains import prepare_domains
    result = replace(result, persistent_candidates=prepare_domains(identify_candidates(result, nodes), nodes))
    from .protocol_inputs import prepare_protocol_inputs
    declarations, protocols = prepare_protocol_inputs(result, structure_nodes or nodes, query_index,
                                                     compiler_layout_facts=compiler_layout_facts)
    return replace(result, barrier_declarations=declarations, protocol_inputs=protocols)
