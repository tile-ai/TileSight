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
    assert dict(plan.stages)['barrier_generations'] == 'not_run'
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
