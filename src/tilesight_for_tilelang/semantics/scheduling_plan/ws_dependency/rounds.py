"""Register P1's original coordinates without equating independent role loops."""
from .contracts import RoundMap, Endpoint
from ...participant_domains import integer


def register(scope):
    rounds = tuple(RoundMap(l.loop_ref, l.role_ref, l.effective_minimum,
        l.effective_extent, l.ordinal, l.source_coordinate, l.activation,
        getattr(l.header, 'variable', None)) for l in scope.loops)
    loop_ids = {r.loop_ref for r in rounds}
    loop_domains = {r.loop_ref: r for r in rounds}
    operations = {o.instance_id: o for o in scope.operations}
    protocols = {p.operation_ref:p for p in scope.protocol_inputs}
    endpoints, seen, findings = [], set(), []

    def visit(node, stack=(), inactive=False, unresolved=False):
        inactive |= node.activation == 'inactive'
        unresolved |= node.kind == 'unresolved_loop'
        # Evaluating a loop header belongs to the containing scope.
        for identity in node.operations:
            if identity in seen or identity not in operations:
                raise ValueError('WS operation missing or multiply owned: ' + identity)
            seen.add(identity)
            op = operations[identity]
            disposition = ('inactive' if inactive or op.activation == 'inactive' else
                           'unresolved' if unresolved or len(stack) > 1 or op.activation != 'active' else 'active')
            protocol = protocols.get(identity)
            wait = next((integer(s.value) for s in protocol.scalars if s.path[-1]=='arg:15'), None) if protocol and protocol.implicit_commits else -1
            if disposition == 'active' and (wait is None or wait > 0):
                findings.append((identity,'WGMMA_implicit_partial_wait_control_pending'))
            endpoints.append(Endpoint(identity, op.source_operation_id, op.role_ref,
                                      node.node_id, stack, disposition, op, issue_completion=wait==0))
        if node.kind == 'role_loop':
            if node.loop_ref not in loop_ids:
                raise ValueError('WS role loop has no prepared header')
            stack += (node.loop_ref,)
            inactive |= integer(loop_domains[node.loop_ref].extent) == 0
            if len(stack) > 1 and not inactive:
                findings.append((node.node_id, 'nested_role_round_mapping_pending'))
        for _, child in node.children:
            visit(child, stack, inactive, unresolved)

    visit(scope.root)
    if seen != operations.keys():
        raise ValueError('WS operation absent from prepared tree')
    for r in rounds:
        if r.activation != 'inactive' and (r.minimum is None or r.extent is None):
            findings.append((r.loop_ref, 'role_round_domain_unresolved'))
    return rounds, tuple(endpoints), tuple(findings)
