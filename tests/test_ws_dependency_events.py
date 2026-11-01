"""P2 consumes prepared products only; event inventory is not a full solver."""
from dataclasses import replace
from types import SimpleNamespace
import json
import pytest
from tilesight_for_tilelang.semantics.dependency_pass.geometry import Box
from tilesight_for_tilelang.semantics.participant_domains import ParticipantDomain
from tilesight_for_tilelang.semantics.scheduling_plan.ws.contracts import (
    PreparedNode, PreparedOperation, PreparedRole, RoleLoop, WSPreparedScope)
from tilesight_for_tilelang.semantics.scheduling_plan.ws_dependency import (
    analyze_ws_scope, ws_dependency_report)


def build():
    operations = []
    def operation(name, role='a', path=('value',), bounds=None):
        bounds = bounds or ((0, 32) if role == 'a' else (32, 64))
        domain = ParticipantDomain(('threadIdx.x',), Box((bounds,)), True, False)
        site = SimpleNamespace(expression_path=path, name='load', kind='load')
        operations.append(PreparedOperation(name, 'work:' + name, 'node:' + name, role,
            'active', (), (1, 1), domain, None, site, None))
        return PreparedNode('node:' + name, 'operation', (), operations=(name,), role_ref=role)
    before = operation('before')
    first = operation('first')
    last = operation('last')
    after = operation('after')
    other = operation('other', 'b')
    loop = PreparedNode('loop-node', 'role_loop', (), (('0', first), ('1', last)),
                        role_ref='a', loop_ref='loop-a')
    root = PreparedNode('root', 'sequence', (), (('0', before), ('1', loop), ('2', after), ('3', other)))
    scope = WSPreparedScope('scope', 'source', 'boundary', root,
        (PreparedRole('a', None, (), ('loop-a',), (), 'active'),
         PreparedRole('b', None, (), (), (), 'active')),
        (RoleLoop('loop-a', 'a', (), None, 'n', '1+n', effective_minimum=1, effective_extent=63),),
        tuple(operations), (), ())
    return scope, operation, operations


def keys(plan):
    return {(r.edge.source, r.edge.source_event, r.edge.target, r.edge.distance) for r in plan.relations}


def source_keys(plan):
    owners = {e.event_id:e.endpoint_ref for e in plan.events}
    return {(owners[s], event, owners[t], d) for s,event,t,d in keys(plan)}


def test_role_issue_keeps_startup_and_drain_as_finite_connections():
    scope, _, _ = build()
    plan = analyze_ws_scope(scope)
    assert keys(plan) == {('first', 'start', 'last', 0)}
    assert {(b.source,b.target) for b in plan.boundaries} == {('before','first'),('last','after')}
    assert plan.boundaries[0].validity[0].target_anchor == 'first_active'
    assert plan.boundaries[1].validity[0].source_anchor == 'last_active'
    assert all(b.source_event == 'start' for b in plan.boundaries)
    assert plan.rounds[0].minimum == 1 and plan.rounds[0].extent == 63
    assert not any('other' in (b.source,b.target) for b in plan.boundaries)
    assert dict(plan.stages)['barrier_generations'] == 'completed'
    json.dumps(ws_dependency_report(plan))


def test_expression_siblings_are_unordered_and_feed_parent_done_to_start():
    scope, op, operations = build()
    op('sum', path=('value',))
    op('left', path=('value','a'))
    op('right', path=('value','b'))
    expr = PreparedNode('expr', 'operation', (), operations=('right','sum','left'))
    scope = replace(scope, root=expr, loops=(), operations=tuple(operations[-3:]))
    plan = analyze_ws_scope(scope)
    assert keys(plan) == {('left','done','sum',0), ('right','done','sum',0)}


def test_alternative_arms_preserve_incoming_and_outgoing_issue_without_cross_arm_edge():
    scope, _, operations = build()
    own = {n.operations[0]:n for _,n in scope.root.children if n.operations}
    a, b = scope.root.children[1][1].children
    branch = PreparedNode('branch','guarded_group',(),(('then',a[1]),('else',b[1])))
    root = PreparedNode('root','sequence',(),(('0',own['before']),('1',branch),('2',own['after'])))
    scope = replace(scope,root=root,loops=(),operations=tuple(o for o in operations if o.role_ref=='a'))
    plan = analyze_ws_scope(scope)
    assert {('before','start','first',0),('before','start','last',0),
            ('first','start','after',0),('last','start','after',0)} <= keys(plan)
    assert not any(a in ('first','last') and b in ('first','last') for a,_,b,_ in keys(plan))


def test_loop_exit_keeps_both_branch_alternatives_and_symbolic_active_selectors():
    scope, _, operations = build()
    before, loop, after, other = scope.root.children
    children = loop[1].children
    branch = PreparedNode('branch','guarded_group',(),
        (('then',children[0][1]),('else',children[1][1])), condition='unknown-condition')
    scope = replace(scope, root=replace(scope.root, children=(before,
        ('loop',replace(loop[1],children=(('body',branch),))),after,other)))
    plan = analyze_ws_scope(scope)
    exits = [b for b in plan.boundaries if b.target=='after']
    assert {b.source for b in exits} == {'first','last'}
    assert all(b.validity[0].source_anchor=='last_active' for b in exits)
    assert all(b.selector_status=='symbolic_endpoint_guard_selection' for b in exits)


def test_inactive_and_unresolved_nested_endpoints_remain_accounted():
    scope, _, _ = build()
    before, loop, after, other = scope.root.children
    nested = replace(loop[1],node_id='inner',loop_ref='inner-loop')
    outer = replace(loop[1],children=(('body',nested),))
    scope = replace(scope, root=replace(scope.root,children=(before,('loop',outer),after,other)),
        loops=scope.loops+(replace(scope.loops[0],loop_ref='inner-loop'),))
    plan = analyze_ws_scope(scope)
    assert {e.endpoint_id for e in plan.endpoints if e.disposition=='unresolved'} == {'first','last'}
    assert ('inner','nested_role_round_mapping_pending') in plan.diagnostics
    assert len(plan.endpoints) == len(scope.operations)


def test_edge_identity_deduplicates_without_erasing_validity():
    from tilesight_for_tilelang.semantics.scheduling_plan.ws_dependency.edges import EdgeTable
    from tilesight_for_tilelang.semantics.scheduling_plan.ws_dependency.rounds import register
    scope, _, _ = build()
    _, endpoints, _ = register(scope)
    edges = EdgeTable(endpoints)
    for reason in ('one','two','one'):
        edges.add('first','last',kind=reason)
    relations, _ = edges.snapshot()
    assert len(relations)==1 and len(relations[0].edge.reasons)==2
    assert relations[0].validity[0].source_loop=='loop-a'
    with pytest.raises(ValueError,match='self dependency'):
        edges.add('first','first',kind='bad')


@pytest.mark.parametrize('count', [0, 'N'])
def test_possible_zero_trip_loop_does_not_erase_incoming_issue(count):
    scope, _, _ = build()
    scope = replace(scope, loops=(replace(scope.loops[0], effective_extent=count),))
    plan = analyze_ws_scope(scope)
    assert ('before','start','after',0) in keys(plan)
    if count == 0:
        assert not plan.boundaries
        assert {e.endpoint_id for e in plan.endpoints if e.disposition=='inactive'} == {'first','last'}


def test_common_operation_connects_both_roles_once_without_ordering_disjoint_roles():
    scope, op, operations = build()
    public = op('public', role=None, bounds=(0, 64))
    a = op('a-next', role='a')
    b = op('b-next', role='b')
    tail = op('tail', role=None, bounds=(0, 64))
    root = PreparedNode('root', 'sequence', (),
        (('0', public), ('1', a), ('2', b), ('3', tail)))
    plan = analyze_ws_scope(replace(scope, root=root, loops=(), operations=tuple(operations[-4:])))
    assert source_keys(plan) == {('public','start','a-next',0), ('public','start','b-next',0),
                         ('a-next','start','tail',0), ('b-next','start','tail',0)}
    assert len(plan.endpoints) == 4
    assert sum(e.operation.cost_weight[0] / e.operation.cost_weight[1]
               for e in plan.endpoints) == 4


def test_partial_group_write_to_issue_frontier_preserves_common_remainder():
    scope, op, operations = build()
    nodes = (op('public', role=None, bounds=(256,384)),
             op('producer', role='a', bounds=(256,288)),
             op('remainder', role='b', bounds=(288,384)),
             op('disjoint', role='b', bounds=(0,128)))
    root = PreparedNode('root', 'sequence', (), tuple((str(i),n) for i,n in enumerate(nodes)))
    plan = analyze_ws_scope(replace(scope, root=root, loops=(), operations=tuple(operations[-4:])))
    assert source_keys(plan) == {('public','start','producer',0), ('public','start','remainder',0)}


def test_common_nodes_keep_finite_loop_boundaries_and_recurrent_placement():
    scope, _, _ = build()
    scope = replace(scope, operations=tuple(replace(o, role_ref=None)
        if o.instance_id in ('before','last','after') else o for o in scope.operations))
    plan = analyze_ws_scope(scope)
    assert keys(plan) == {('first','start','last',0)}
    assert {(b.source,b.target) for b in plan.boundaries} == {('before','first'),('last','after')}
    assert {e.endpoint_id:e.loop_refs for e in plan.endpoints}['last'] == ('loop-a',)


def test_overlapping_alternative_roles_are_not_sequentialized_by_common_frontier():
    scope, op, operations = build()
    public = op('public', role=None, bounds=(0,64))
    a = op('arm-a', role='a', bounds=(0,64))
    b = op('arm-b', role='b', bounds=(0,64))
    tail = op('tail', role=None, bounds=(0,64))
    branch = PreparedNode('branch', 'guarded_group', (), (('then',a),('else',b)), condition='unknown')
    root = PreparedNode('root','sequence',(),(('0',public),('1',branch),('2',tail)))
    plan = analyze_ws_scope(replace(scope,root=root,loops=(),operations=tuple(operations[-4:])))
    assert {('public','start','arm-a',0),('public','start','arm-b',0),
            ('arm-a','start','tail',0),('arm-b','start','tail',0)} <= keys(plan)
    assert not any(s in ('arm-a','arm-b') and t in ('arm-a','arm-b') for s,_,t,_ in keys(plan))


def reachable(plan, source, target):
    graph = {}
    for edge in [r.edge for r in plan.relations] + list(plan.boundaries):
        graph.setdefault(edge.source, []).append(edge.target)
    todo, seen = [source], {source}
    for current in todo:
        if current == target:
            return True
        for child in graph.get(current, ()):
            if child not in seen:
                seen.add(child); todo.append(child)
    return False


def test_multiple_common_operations_never_bridge_disjoint_role_events():
    from fractions import Fraction
    scope, op, operations = build()
    nodes = (op('producer', 'a'), op('common1', None, bounds=(0,64)),
             op('common2', None, bounds=(0,64)), op('consumer', 'b'))
    scope = replace(scope, root=PreparedNode('root','sequence',(),
        tuple((str(i),n) for i,n in enumerate(nodes))), loops=(), operations=tuple(operations[-4:]))
    plan = analyze_ws_scope(scope)
    assert not reachable(plan, 'producer', 'consumer')
    assert len(plan.endpoints) == 4 and len(plan.events) == 6
    for name in ('common1','common2'):
        parts = [e for e in plan.events if e.endpoint_ref == name]
        assert sum(Fraction(*e.participation_fraction) for e in parts) == 1
        assert {e.participants.box.bounds for e in parts} == {((0,32),),((32,64),)}
    first = next(e.event_id for e in plan.events if e.endpoint_ref=='common1' and e.participants.box.bounds==((0,32),))
    last = next(e.event_id for e in plan.events if e.endpoint_ref=='common2' and e.participants.box.bounds==((32,64),))
    assert reachable(plan,'producer',first) and reachable(plan,last,'consumer')


def test_split_expression_edges_stay_in_the_same_physical_cell():
    scope, op, operations = build()
    group = op('group', 'a')
    op('sum',None,path=('value',),bounds=(0,64))
    op('left',None,path=('value','a'),bounds=(0,64))
    op('right',None,path=('value','b'),bounds=(0,64))
    expr = PreparedNode('expr','operation',(),operations=('sum','left','right'))
    scope = replace(scope, root=PreparedNode('root','sequence',(),(('0',group),('1',expr))),
                    loops=(),operations=tuple(operations[-4:]))
    plan = analyze_ws_scope(scope)
    events = {e.event_id:e for e in plan.events}
    values = [r.edge for r in plan.relations if r.edge.source_event=='done']
    assert len(values)==4
    assert all(events[e.source].participants.box==events[e.target].participants.box for e in values)
    assert all(events[e.source].endpoint_ref in ('left','right') and events[e.target].endpoint_ref=='sum' for e in values)


@pytest.mark.parametrize('name', ['tl.tileop.tma_copy','tl.tileop.gemm','tl.set_max_nreg'])
def test_multicell_protocol_call_is_retained_without_implicit_join(name):
    scope, op, operations = build()
    nodes = (op('producer','a'), op('call',None,bounds=(0,64)), op('consumer','b'))
    records = tuple(replace(o,site=SimpleNamespace(expression_path=('value',),name=name,kind='call'))
                    if o.instance_id=='call' else o for o in operations[-3:])
    scope=replace(scope,root=PreparedNode('root','sequence',(),tuple((str(i),n) for i,n in enumerate(nodes))),loops=(),operations=records)
    plan=analyze_ws_scope(scope)
    event=next(e for e in plan.events if e.endpoint_ref=='call')
    assert event.disposition=='unresolved' and event.participation_fraction is None
    diagnostic='register_control_warpgroup_membership_pending' if name=='tl.set_max_nreg' else 'event_call_partition_pending'
    assert ('call',diagnostic) in plan.diagnostics
    assert not reachable(plan,'producer','consumer')
    assert dict(plan.stages)['role_issue']=='partial'


def test_named_arrive_cells_do_not_form_an_implicit_thread_join():
    scope,op,operations=build()
    nodes=(op('producer','a'),op('arrive',None,bounds=(0,64)),op('consumer','b'))
    records=tuple(replace(o,site=SimpleNamespace(expression_path=('value',),
        name='tl.named_barrier_arrive',kind='call',accesses=()))
        if o.instance_id=='arrive' else o for o in operations[-3:])
    plan=analyze_ws_scope(replace(scope,root=PreparedNode('root','sequence',(),
        tuple((str(i),n) for i,n in enumerate(nodes))),loops=(),operations=records))
    assert len([e for e in plan.events if e.endpoint_ref=='arrive'])==2
    assert not reachable(plan,'producer','consumer')


def test_register_control_has_warp_events_without_warpgroup_completion_join():
    scope,op,operations=build()
    nodes=(op('reg',None,bounds=(256,384)),op('producer','a',bounds=(256,288)))
    records=tuple(replace(o,site=SimpleNamespace(expression_path=('value',),name='tl.set_max_nreg',kind='call'))
                  if o.instance_id=='reg' else o for o in operations[-2:])
    plan=analyze_ws_scope(replace(scope,root=PreparedNode('root','sequence',(),tuple((str(i),n) for i,n in enumerate(nodes))),loops=(),operations=records))
    reg=[e for e in plan.events if e.endpoint_ref=='reg']
    assert len(reg)==4 and all(e.partition_kind=='warp_register_control' for e in reg)
    assert all(e.participation_fraction is None for e in reg)
    assert len(plan.relations)==1
    edge=plan.relations[0].edge
    assert edge.source==reg[0].event_id and edge.source_event=='done' and edge.target=='producer'


def test_register_control_does_not_inherit_subwarp_scalar_cuts():
    scope,op,operations=build()
    nodes=(op('reg',None,bounds=(0,128)),op('leader','a',bounds=(0,1)))
    records=tuple(replace(o,site=SimpleNamespace(expression_path=('value',),name='tl.set_max_nreg',kind='call'))
                  if o.instance_id=='reg' else o for o in operations[-2:])
    plan=analyze_ws_scope(replace(scope,root=PreparedNode('root','sequence',(),tuple((str(i),n) for i,n in enumerate(nodes))),loops=(),operations=records))
    assert [e.participants.box.bounds[0] for e in plan.events if e.endpoint_ref=='reg']==[(0,32),(32,64),(64,96),(96,128)]


def test_unknown_membership_never_uses_envelope_volume_as_exact_work_fraction():
    scope, _, _ = build()
    scope=replace(scope,operations=tuple(replace(o,participants=replace(o.participants,
        definite=False,membership_definite=False)) if o.instance_id=='before' else o for o in scope.operations))
    plan=analyze_ws_scope(scope)
    before=next(e for e in plan.events if e.endpoint_ref=='before')
    assert before.disposition=='unresolved' and before.participation_fraction is None


@pytest.mark.parametrize('outer_path', [('value',), ('store',)])
def test_pending_call_is_not_bypassed_in_expression_projection(outer_path):
    scope, op, operations = build()
    group = op('group','a')
    op('outer',None,path=outer_path,bounds=(0,64))
    call_path = ('value','a') if outer_path==('value',) else ('value',)
    op('external',None,path=call_path,bounds=(0,64))
    op('argument',None,path=call_path+('arg:0',),bounds=(0,64))
    records=tuple(replace(o,site=SimpleNamespace(expression_path=call_path,name='tirx.call_extern',kind='call'))
                  if o.instance_id=='external' else o for o in operations[-4:])
    expr=PreparedNode('expr','operation',(),operations=('outer','external','argument'))
    scope=replace(scope,root=PreparedNode('root','sequence',(),(('0',group),('1',expr))),loops=(),operations=records)
    plan=analyze_ws_scope(scope)
    assert not any(s=='argument' and t=='outer' for s,_,t,_ in source_keys(plan))
    assert any(code=='expression_operand_event_pending' for _,code in plan.diagnostics)
    assert any(code=='expression_parent_event_pending' for _,code in plan.diagnostics)


def test_unconditional_common_sequence_keeps_only_each_cells_latest_frontier():
    scope, op, operations = build()
    count=20
    group=op('group','a')
    nodes=[group]+[op('common'+str(i),None,bounds=(0,64)) for i in range(count)]
    scope=replace(scope,root=PreparedNode('root','sequence',(),tuple((str(i),n) for i,n in enumerate(nodes))),
                  loops=(),operations=tuple(operations[-count-1:]))
    plan=analyze_ws_scope(scope)
    assert len(plan.relations)==1+2*(count-1)
    expected={('group','start','common0',0)} | {
        ('common'+str(i),'start','common'+str(i+1),0) for i in range(count-1)}
    assert source_keys(plan)==expected
