"""Task envelopes remain distinct from protocol rounds and work weights."""
from dataclasses import replace
from types import SimpleNamespace as NS

from tilesight_for_tilelang.semantics.scheduling_plan.ws.contracts import (
    PreparedNode, PreparedRole, HandoffGroup, WSPreparedScope)
from tilesight_for_tilelang.semantics.scheduling_plan.ws.persistent.recognition import identify_candidates
from tilesight_for_tilelang.semantics.scheduling_plan.ws.persistent.reporting import candidates_report


def fixture(*, paired=False, outer_carrier=True, nested=True, alternative=False):
    source, operations, loops, roles, roots = [], [], [], [], []
    def node(path, *, loop=None, kind='sequence', branch=None, children=()):
        n = NS(occurrence=path, source=NS(node_id=str(path)), kind=kind,
            loop=loop, execution_condition=branch, participation=None, branch=None,
            children=tuple(children))
        return n
    def axis(name, count):
        return NS(execution='temporal', variable=name,
            minimum=NS(value=0), extent=NS(value=count))
    def op(path, role):
        operations.append(NS(instance_id=str(path), role_ref=role, site=NS(occurrence=path)))
        return node(path, kind='operation')
    def collect(n):
        source.append(n)
        for _, c in n.children: collect(c)
    def prepared(n):
        return PreparedNode(str(n.occurrence), n.kind, n.occurrence,
            tuple((label, prepared(c)) for label, c in n.children), original=n)
    for i in range(3):
        role = 'role:' + str(i)
        outer_path = (i, 1)
        task_path = outer_path + ((1,) if paired else ())
        inner_path = task_path + ((2, 0) if alternative else (2,))
        inner = node(inner_path, loop=axis('inner', 'pair+1' if paired else 64),
                     children=(('body', op(inner_path + (0,), role)),))
        middle = node(task_path + (2,), branch=NS(condition=NS(value='choose')),
            children=(('then', inner), ('else', op(task_path+(2,1), role)))) if alternative else inner
        task = node(task_path, loop=axis('subtask' if paired else 'task', 2 if paired else 8),
            children=(('prefix',op(task_path+(0,),role)), ('body',middle), ('suffix',op(task_path+(3,),role))))
        outer = node(outer_path, loop=axis('task',1), children=(('body',task),)) if paired else task
        if not nested: outer=inner
        root = node((i,),children=(('setup',op((i,0),role)),('task',outer),('finish',op((i,3),role))))
        collect(root); roots.append(prepared(root))
        loops.append(NS(loop_ref=str(inner_path),role_ref=role,occurrence=inner_path,activation='active'))
        if nested and outer_carrier:
            loops.append(NS(loop_ref=str(task_path),role_ref=role,occurrence=task_path,activation='active'))
        roles.append(PreparedRole(role,None,(str((i,)),),(),(), 'active',role))
    root=PreparedNode('root','sequence',(),tuple((str(i),r) for i,r in enumerate(roots)))
    group=HandoffGroup('handoff',tuple(l.loop_ref for l in loops),tuple(r.role_ref for r in roles),(0,1),'different')
    scope=WSPreparedScope('scope','source','boundary',root,tuple(roles),tuple(loops),tuple(operations),(),(),handoff_groups=(group,))
    return scope, tuple(source)


def test_three_roles_preserve_work_and_single_task_envelopes():
    scope, nodes=fixture()
    candidates=identify_candidates(scope,nodes)
    c,=candidates
    assert c.status=='structural_candidate'
    assert c.protocol_state=='not_rebased' and c.workload_state=='not_averaged'
    for role in c.roles:
        assert len(role.task_axes)==1
        assert [r.phase for r in role.regions]==['prefix','body','suffix']
        refs=[i for r in role.regions for i in r.operation_refs]+list(role.setup_refs)+list(role.finalization_refs)
        assert len(refs)==len(set(refs))==5
        assert set(refs)=={o.instance_id for o in scope.operations if o.role_ref==role.role_ref}
    assert scope.persistent_candidates==()  # Identification never mutates source.


def test_causal_pair_retains_outer_axis_even_when_not_a_handoff_carrier():
    scope,nodes=fixture(paired=True,outer_carrier=False)
    c,=identify_candidates(scope,nodes)
    for role in c.roles:
        assert [a.variable for a in role.task_axes]==['task','subtask']
        assert [a.extent for a in role.task_axes]==[1,2]
        assert all(a.prepared_loop_ref is None for a in role.task_axes)
        assert all(len(r.repeat_axes)==2 for r in role.regions)


def test_no_nested_tasks_or_no_handoffs_do_not_become_persistent():
    scope,nodes=fixture(nested=False)
    assert not identify_candidates(scope,nodes)
    scope,nodes=fixture()
    scope=replace(scope,handoff_groups=(replace(scope.handoff_groups[0],association_indices=()),))
    assert not identify_candidates(scope,nodes)


def test_alternative_is_not_a_serial_drain_and_report_preserves_its_guard():
    scope,nodes=fixture(alternative=True)
    c,=identify_candidates(scope,nodes)
    for role in c.roles:
        alt,=[r for r in role.regions if r.phase=='alternative']
        assert alt.condition_path[0][1] is False
        assert role.task_conditions[0][1] is True
    report,=candidates_report((c,))
    assert not report['solver_input_changed']
    assert report['task_correspondence']=='pending_domain_alignment'
    assert report['roles'][0]['task_conditions'][0]['expression']=='choose'


def test_partially_missing_role_envelope_remains_an_incomplete_candidate():
    scope,nodes=fixture()
    modified=tuple(NS(**(vars(n)|{'loop':None})) if n.occurrence==(2,1) else n for n in nodes)
    c,=identify_candidates(scope,modified)
    assert c.status=='incomplete_candidate'
    assert len(c.roles)==2
    assert any(code=='no_enclosing_task_axis' for _,code in c.issues)
