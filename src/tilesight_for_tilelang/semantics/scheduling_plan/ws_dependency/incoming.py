"""Reference P1's finite protocol prefix without taking ownership of its work."""
from dataclasses import replace
from ..ws.contracts import PreparedNode


def execution_view(scope):
    def convert(node):
        kind = node.kind if node.kind in ('participant_group','guarded_group') else 'sequence'
        return PreparedNode(node.node_id, kind, (),
            tuple((label, convert(child)) for label, child in node.children),
            node.operations)
    prefixes = tuple((f'incoming:{i}', convert(node))
                     for i, node in enumerate(scope.incoming_structure))
    if not prefixes and scope.incoming_operations:
        # Products constructed directly by clients still preserve list order.
        prefixes = tuple((f'incoming:{i}', PreparedNode('incoming:'+o.instance_id,
            'operation', (), operations=(o.instance_id,)))
            for i, o in enumerate(scope.incoming_operations))
    root = PreparedNode(scope.scope_id+':with-prefix', 'sequence', (),
                        prefixes + (('body', scope.root),))
    return replace(scope, root=root,
        operations=scope.incoming_operations + scope.operations,
        protocol_inputs=scope.incoming_protocol_inputs + scope.protocol_inputs)
