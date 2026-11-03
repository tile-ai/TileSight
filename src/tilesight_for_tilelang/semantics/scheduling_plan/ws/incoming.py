"""Reference preceding protocol instances without transferring work ownership."""
from dataclasses import replace
from .contracts import PreparedOperation, IncomingProtocolNode
from .protocol_inputs import prepare_protocol_inputs, carries_protocol_state as call_carries_protocol_state
from .conditions import prepare_operand_guards, excludes_operation


def attach_incoming(scope, execution, structure_nodes):
    """Collect prior siblings on the selected path, never alternative arms.

    A preceding loop/scope is retained as an external boundary reference, not
    flattened into one arrival. P2 must explicitly interpret boundary state.
    """
    preceding = []

    def find(node):
        if node.node_id == scope.boundary_ref:
            return True
        for i, (_, child) in enumerate(node.children):
            saved = len(preceding)
            if node.kind in ('sequence', 'serial_instances', 'pipeline_segments'):
                preceding.extend(n for _, n in node.children[:i])
            if find(child):
                return True
            del preceding[saved:]
        return False

    if not find(execution.root):
        raise ValueError('WS boundary missing from P1 execution tree')
    operations = {o.operation_id: o for o in execution.operations}
    instances = {i.instance_id: i for i in execution.instances}
    incoming, boundaries = [], []

    def carries_protocol_state(node):
        """Whether a structural boundary can change the WS protocol ledger.

        Ordinary loops before a WS scope still belong to the surrounding P3
        sequence, but they are not WS protocol inputs.  Only a boundary that
        contains a recognized protocol operation needs a later state summary;
        treating every preceding loop as such creates a false P2 requirement.
        """
        for identity in node.operations:
            item = instances[identity]
            if call_carries_protocol_state(operations[item.source_operation_id].site):
                return True
        return any(carries_protocol_state(child) for _, child in node.children)

    def collect(node):
        if node.kind in ('serial_loop', 'pipeline_loop', 'ws_scope', 'deferred_region'):
            status = ('external_state_pending' if carries_protocol_state(node)
                      else 'no_protocol_effect')
            if status == 'external_state_pending':
                boundaries.append(node.node_id)
            return IncomingProtocolNode(node.node_id, node.kind, state_status=status)
        own = []
        for identity in node.operations:
            item = instances[identity]
            source = operations[item.source_operation_id]
            if not call_carries_protocol_state(source.site):
                continue
            context = source.context
            inactive = item.disposition == 'inactive' or context.context.empty
            guards = prepare_operand_guards(source.site, context, item.bindings,
                execution.selected.queries.index, inactive=inactive)
            inactive |= excludes_operation(guards)
            incoming.append(PreparedOperation(identity, item.source_operation_id,
                item.owner, None, 'inactive' if inactive else 'active' if item.disposition == 'retained' else 'unresolved',
                item.bindings, item.cost_weight, item.participants, source.issuer,
                source.site, context,
                tuple((p.value, True, context.occurrence, 'incoming_context') for p in context.context.predicates),
                sync_arguments=tuple(getattr(source.site.expression, 'args', ())),
                operand_guards=guards))
            own.append(identity)
        children = tuple((label, collect(child)) for label, child in node.children)
        return IncomingProtocolNode(node.node_id, node.kind, tuple(own), children)

    incoming_structure = tuple(collect(node) for node in preceding)
    if not incoming:
        return replace(scope, incoming_boundaries=tuple(dict.fromkeys(boundaries)),
                       incoming_structure=incoming_structure)
    # Reuse the P1 input binder, not a dependency parser. New resource identities
    # must share a registry with local operations, so bind both in one invocation.
    combined = replace(scope, operations=scope.operations + tuple(incoming))
    declarations, protocols = prepare_protocol_inputs(combined, structure_nodes,
                                                       execution.selected.queries.index,
                                                       compiler_layout_facts=execution.selected.compiler_layout_facts)
    local = {o.instance_id for o in scope.operations}
    return replace(scope, barrier_declarations=declarations,
        protocol_inputs=tuple(p for p in protocols if p.operation_ref in local),
        incoming_operations=tuple(incoming),
        incoming_protocol_inputs=tuple(p for p in protocols if p.operation_ref not in local),
        incoming_boundaries=tuple(dict.fromkeys(boundaries)), incoming_structure=incoming_structure)
