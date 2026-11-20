"""Structural placement and scalar facts for one-time WS protocol effects."""
from ..facts import integer


def source_order(facts):
    """Selected structural order, stable across execution-activity updates.

    This is not an event inventory. Dead operations retain their position so
    publication witnesses built before S4's final reachability remain valid.
    Event preparation separately filters Operation.active.
    """
    if not hasattr(facts,'ws_source_order'):
        order={}
        def walk(ref):
            node=facts.m.nodes[ref]
            for oid in node.operation_refs:
                order[oid]=len(order)
            for edge,child in node.children:
                if not node.selected_edge or edge==node.selected_edge:walk(child)
        walk(facts.m.root_ref)
        facts.ws_source_order=order
    return facts.ws_source_order


def external_position(facts, node_ref, scope_ref):
    """Only sequential sibling placement in the same enclosing invocation.

    Different thread-branch arms or another loop invocation are not a prefix
    merely because a depth-first walk visits them earlier.
    """
    def path(ref):
        result=[]
        while ref is not None:
            result.append(ref);ref=facts.m.nodes[ref].parent_ref
        return list(reversed(result))
    a,b=path(node_ref),path(scope_ref)
    def temporal(path):
        return [r for r in path if facts.m.nodes[r].attributes.get('axis_kind')=='temporal_loop']
    if temporal(a)!=temporal(b[:-1]):return None
    common=0
    while common<min(len(a),len(b)) and a[common]==b[common]:common+=1
    if common==len(a):
        return 'prefix' if facts.m.nodes[node_ref].kind!='branch' else None
    if common==len(b) or common==0:return None
    parent=facts.m.nodes[a[common-1]]
    if parent.kind!='sequence':return None
    children=[r for _,r in parent.children]
    return 'prefix' if children.index(a[common])<children.index(b[common]) else 'suffix'


def once(facts, prepared, record, event, slot, *, external=False):
    from .normalize import Pending,scalar,simplify
    if slot is None:raise Pending('ws_boundary_slot_unresolved')
    domain=event.participants.value or {}
    count=domain.get('count')
    if count and count.state=='known' and integer(count.value)==0:return None
    from ...elections import identity
    if not (domain.get('exact_membership_when_active') or identity(domain) is not None) or domain.get('joint_guards'):
        raise Pending('ws_boundary_participants_unresolved')
    a=facts.q.tvm.arith.Analyzer()
    for ref,polarity in domain.get('activation_guards',()):
        ctx=facts.m.contexts[facts.m.expression_contexts.get(ref,event.context_ref)]
        value=scalar(facts.q.resolve(ref,ctx,'structure'))
        value=integer(simplify(facts,a,value))
        if value is None:raise Pending('ws_boundary_activation_unresolved')
        if bool(value)!=polarity:return None
    phase=None
    if record['action']=='wait':
        phase=integer(simplify(facts,a,scalar(record.get('parameters',{}).get('arg:1',{}).get('value'))))
        if phase not in (0,1):raise Pending('ws_boundary_phase_unresolved')
    position=None
    if external:
        op=facts.m.operations[event.operation_ref]
        position=external_position(facts,op.owner_node_ref,prepared.source_node_ref)
        if position is None:raise Pending('ws_external_protocol_placement_unresolved')
    order=source_order(facts)
    if event.operation_ref not in order:raise Pending('ws_boundary_placement_unresolved')
    return dict(event_ref=event.event_id,storage_ref=record['resource']['storage_ref'],slot=slot,
                phase=phase,action=record['action'],loop_ref=None,axis_id=None,
                first=0,step=1,count=1,inner_bindings=(),
                source_ordinal=order[event.operation_ref],
                boundary_position=position,external=external)
