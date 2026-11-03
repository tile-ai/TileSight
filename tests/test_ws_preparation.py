from tilesight_for_tilelang.semantics.scheduling_plan.pipeline_output import assemble_pipeline_output
"""Prepared WS preserves issue structure without solving protocol edges."""
import json
import pytest
from conftest import needs_tilelang
from test_ws_structure import fixture
from test_execution_structure import run, tree
pytestmark = needs_tilelang


def walk(node):
    yield node
    for _, child in node.children:
        yield from walk(child)


def test_roles_headers_and_source_order_survive_opaque_backend_boundary():
    from tilesight_for_tilelang.semantics.scheduling_plan.pipeline_analysis import analyze_pipeline_scopes
    from tilesight_for_tilelang.semantics.scheduling_plan.composition import reduce_regions
    result, report = run(fixture())
    scope, = result.ws_scopes
    assert len(scope.roles) == 2 and not scope.diagnostics
    assert [(l.header.numeric_minimum,l.header.numeric_extent) for l in scope.loops] == [(0,8),(1,7)]
    assert str(scope.loops[1].source_coordinate) == 'ws_round_1 + 1'
    assert any(n.kind == 'participant_group' for n in walk(scope.root))
    assert len(scope.roles[0].fragment_refs) == 2
    assert len(scope.operations) == len({o.instance_id for o in scope.operations})
    original = {o.operation_id for o in result.operations}
    assert {o.source_operation_id for o in scope.operations} <= original
    assert all(o.issuer is not None for o in scope.operations)
    assert scope.synchronization_refs and all(o.sync_arguments for o in scope.operations if o.instance_id in scope.synchronization_refs)
    assert not any(n.kind == 'pipeline_loop' for n in tree(result.root))
    p2 = analyze_pipeline_scopes(result)
    assert not p2.plans
    reduced = reduce_regions(assemble_pipeline_output(p2))
    assert reduced.pipeline_output.plans[0].pipeline is None
    assert reduced.pipeline_output.plans[0].requirements
    assert any(i.kind == 'loop_boundary' for c in reduced.chains.values() for i in c.items)
    assert not report['summary']['diagnostic_codes']
    json.dumps(report)


def slot_fixture(count):
    from tilelang import tvm
    t = tvm.tirx
    original = fixture()
    # First role's main loop contains a slot-selector serial loop.
    first = original.body.seq[0]
    main = first.then_case.seq[1]
    s = t.Var('slot', 'int32')
    branch = t.IfThenElse(main.loop_var % count == s, main.body, None)
    inner = t.For(s, 0, count, t.ForKind.SERIAL, branch)
    rewritten = t.For(main.loop_var, main.min, main.extent, main.kind, inner)
    first = t.IfThenElse(first.condition, t.SeqStmt([first.then_case.seq[0],rewritten,first.then_case.seq[2]]),None)
    return t.AttrStmt(original.node,'thread_extent',256,t.SeqStmt([first,*list(original.body.seq)[1:]]))


@pytest.mark.parametrize('mode,count,reps', [('full',3,3),('cap16',32,16)])
def test_inner_serial_binding_does_not_replace_primary_coordinate(mode,count,reps):
    result, report = run(slot_fixture(count),mode)
    scope, = result.ws_scopes
    expanded = [o for o in scope.operations if o.bindings]
    assert expanded and len({o.bindings[-1].representative_index for o in expanded}) == reps
    assert all((o.bindings[-1].actual_value is None) == (count>reps) for o in expanded)
    assert any('i' in str(n.condition) for n in walk(scope.root) if n.condition is not None)
    assert all('ws_round' not in str(n.condition) for n in walk(scope.root) if n.condition is not None)
    assert not scope.diagnostics
    assert all(o.cost_weight == ((2,1) if count>reps else (1,1)) for o in expanded)


def test_bound_inner_coordinate_eliminates_false_boolean_bitwise_arm_in_p1():
    from tilelang import tvm
    t=tvm.tirx
    original=fixture()
    first=original.body.seq[0]
    main=first.then_case.seq[1]
    j=t.Var('inner_condition_coordinate','int32')
    condition=t.call_intrin('bool',tvm.ir.Op.get('tirx.bitwise_and'),j==0,j==1)
    choice=t.IfThenElse(condition,t.Evaluate(101),t.Evaluate(202))
    inner=t.For(j,0,2,t.ForKind.SERIAL,choice)
    main=t.For(main.loop_var,main.min,main.extent,main.kind,t.SeqStmt([main.body,inner]))
    first=t.IfThenElse(first.condition,
        t.SeqStmt([first.then_case.seq[0],main,first.then_case.seq[2]]),None)
    source=t.AttrStmt(original.node,'thread_extent',256,
        t.SeqStmt([first,*list(original.body.seq)[1:]]))
    result,_=run(source,'full')
    scope,=result.ws_scopes
    choices=[n for n in walk(scope.root)
             if n.kind=='guarded_group' and n.condition is not None and
             'inner_condition_coordinate' not in str(n.condition)]
    # Both expanded representatives are statically false after P1 binds j.
    assert len(choices)==2
    assert all(not bool(int(n.condition)) for n in choices)
    assert all(dict(n.children)['then'].activation=='inactive' and
               dict(n.children)['else'].activation=='active' for n in choices)
    inactive_nodes={x.node_id for n in choices for x in walk(dict(n.children)['then'])}
    assert inactive_nodes and all(o.activation=='inactive' for o in scope.operations
                                  if o.owner in inactive_nodes)


def test_inactive_ws_retains_normal_prepared_report():
    from tilelang import tvm
    t=tvm.tirx
    source=fixture()
    k=t.Var('outer','int32')
    # Use original dead source; scope declared by a compiler marker.
    from tilesight_for_tilelang.semantics.structure import WS_SCOPE_ATTRIBUTE
    marked=t.AttrStmt(source.node.var,WS_SCOPE_ATTRIBUTE,1,source.body)
    source=t.AttrStmt(source.node,'thread_extent',256,t.For(k,0,0,t.ForKind.SERIAL,marked))
    result,report=run(source)
    # Ancestor inactivity must not hide nested typed WS reports.
    assert result.ws_scopes
    assert all(o.activation=='inactive' for scope in result.ws_scopes for o in scope.operations)
    assert not result.instances


def test_multiple_active_role_loops_are_a_specific_local_issue():
    from tilelang import tvm
    t=tvm.tirx
    source=fixture()
    first=source.body.seq[0]
    main=first.then_case.seq[1]
    first=t.IfThenElse(first.condition,t.SeqStmt([*list(first.then_case.seq),main]),None)
    source=t.AttrStmt(source.node,'thread_extent',256,t.SeqStmt([first,*list(source.body.seq)[1:]]))
    result,report=run(source)
    assert any(d.code=='ws_multiple_recurrent_loops_per_role' for s in result.ws_scopes for d in s.diagnostics)
    assert not any('conversion_deferred' in d.code for d in result.diagnostics)


def test_outer_expansion_keeps_distinct_scope_role_and_instance_ids():
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.structure import WS_SCOPE_ATTRIBUTE
    t=tvm.tirx
    source=fixture()
    k,j=t.Var('k','int32'),t.Var('j','int32')
    marked=t.AttrStmt(source.node.var,WS_SCOPE_ATTRIBUTE,1,source.body)
    inner=t.For(j,0,2,t.ForKind.SERIAL,marked)
    main=t.For(k,0,4,t.ForKind.SERIAL,inner,annotations={'tl_pipelined_num_stages':2})
    result,report=run(t.AttrStmt(source.node,'thread_extent',256,main),'full')
    assert len(result.ws_scopes)==2
    assert len({s.scope_id for s in result.ws_scopes})==2
    refs=[r.role_ref for s in result.ws_scopes for r in s.roles]
    assert len(refs)==len(set(refs))
    ids=[o.instance_id for s in result.ws_scopes for o in s.operations]
    assert len(ids)==len(set(ids))
    assert len({s.source_scope_id for s in result.ws_scopes})==1


def test_unknown_inner_loop_preserves_header_without_unit_weight():
    from tilelang import tvm
    t=tvm.tirx
    source=slot_fixture(3)
    first=source.body.seq[0]
    main=first.then_case.seq[1]
    inner=main.body
    unknown=t.Var('n','int32')
    inner=t.For(inner.loop_var,0,unknown,t.ForKind.SERIAL,inner.body)
    main=t.For(main.loop_var,main.min,main.extent,main.kind,inner)
    first=t.IfThenElse(first.condition,t.SeqStmt([first.then_case.seq[0],main,first.then_case.seq[2]]),None)
    source=t.AttrStmt(source.node,'thread_extent',256,t.SeqStmt([first,*list(source.body.seq)[1:]]))
    result,report=run(source)
    scope,=result.ws_scopes
    assert any(d.code=='ws_inner_loop_header_unresolved' for d in scope.diagnostics)
    bad=next(n for n in walk(scope.root) if n.kind=='unresolved_loop')
    assert bad.original.loop is not None
    under={n.node_id for _,c in bad.children for n in walk(c)}
    assert any(o.owner in under for o in scope.operations)
    assert all(o.cost_weight is None for o in scope.operations if o.owner in under and o.activation!='inactive')


def test_outer_coordinate_specializes_main_headers_and_preserves_inherited_guard():
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.structure import WS_SCOPE_ATTRIBUTE
    t=tvm.tirx
    original=fixture()
    k,j=t.Var('outer_k','int32'),t.Var('outer_j','int32')
    branches=[]
    for branch in (original.body.seq[0], original.body.seq[2]):
        arm=branch.then_case
        main=arm.seq[1]
        revised=t.For(main.loop_var,j,j,t.ForKind.SERIAL,main.body)
        branches.append(t.IfThenElse(branch.condition,t.SeqStmt([arm.seq[0],revised,arm.seq[2]]),None))
    marked=t.AttrStmt(original.node.var,WS_SCOPE_ATTRIBUTE,1,t.SeqStmt(branches))
    body=t.For(j,0,3,t.ForKind.SERIAL,marked)
    outer=t.For(k,0,4,t.ForKind.SERIAL,body,annotations={'tl_pipelined_num_stages':2})
    result,report=run(t.AttrStmt(original.node,'thread_extent',256,outer),'full')
    assert len(result.ws_scopes)==3
    for scope in result.ws_scopes:
        value=scope.incoming_bindings[-1].actual_value
        assert len(scope.loops)==2
        from tilesight_for_tilelang.semantics.scheduling_plan.ws.prepare import prepare_ws
        original_scope=next(n.original for n in tree(result.root) if n.node_id==scope.boundary_ref)
        guarded=prepare_ws(original_scope,result.operations,boundary_ref=scope.boundary_ref,
            bindings=scope.incoming_bindings,incoming_guards=(t.GT(j,0),t.EQ(k%2,0)),query_index=result.selected.queries.index)
        assert guarded.inherited_predicates and all(o.predicates for o in guarded.operations)
        assert any('outer_k' in str(e) for e,_,_,_ in guarded.inherited_predicates)
        if value==0:
            assert all(o.activation=='inactive' for o in guarded.operations)
            assert guarded.root.activation=='inactive'
        else:
            assert any(o.activation=='active' for o in guarded.operations)
        assert all(int(l.effective_minimum)==value and int(l.effective_extent)==value for l in scope.loops)
        assert all(l.header.numeric_extent is None for l in scope.loops)
        for loop in scope.loops:
            loop_node=next(n for n in walk(scope.root) if n.loop_ref==loop.loop_ref)
            bodyowners={n.node_id for _,c in loop_node.children for n in walk(c)}
            bodyops=[o for o in scope.operations if o.owner in bodyowners]
            assert bodyops and all((o.activation=='inactive') == (value==0) for o in bodyops)



def test_outer_unresolved_guard_preserves_known_conditional_role_domains():
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.structure import WS_SCOPE_ATTRIBUTE
    t=tvm.tirx
    original=fixture()
    k=t.Var('outer_k','int32')
    marked=t.AttrStmt(original.node.var,WS_SCOPE_ATTRIBUTE,1,original.body)
    outer=t.For(k,0,4,t.ForKind.SERIAL,t.IfThenElse(k%2==0,marked,None))
    result,report=run(t.AttrStmt(original.node,'thread_extent',256,outer))
    scope,=result.ws_scopes
    assert scope.inherited_predicates and all(o.predicates for o in scope.operations)
    assert any('outer_k' in str(e) for e,_,_,_ in scope.inherited_predicates)
    assert len(scope.roles)==2 and all(r.participants.exact_membership for r in scope.roles)
    assert not any(d.code=='ws_role_domains_unresolved' for d in scope.diagnostics)
    assert report['ws_scopes'][0]['status']=='complete'


@pytest.mark.parametrize('inactive',[False,True])
def test_operand_guards_are_prepared_without_replacing_main_axis(inactive):
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.structure import WS_SCOPE_ATTRIBUTE
    from unittest.mock import patch
    from tilesight_for_tilelang.semantics.expression_query import ExpressionResolver
    t=tvm.tirx
    original=fixture()
    first=original.body.seq[0]
    main=first.then_case.seq[1]
    k=main.loop_var
    j=t.Var('inner','int32')
    a=t.decl_buffer((2,),'float32',name='a',scope='shared')
    b=t.decl_buffer((2,),'float32',name='b',scope='shared')
    choice=t.call_intrin('float32',tvm.ir.Op.get('tirx.if_then_else'),t.EQ((k+j)%2,0),a[k%2],b[k%2])
    inner=t.For(j,0,2,t.ForKind.SERIAL,t.Evaluate(choice))
    main=t.For(k,0,0 if inactive else 8,t.ForKind.SERIAL,t.SeqStmt([main.body,inner]))
    first=t.IfThenElse(first.condition,t.SeqStmt([first.then_case.seq[0],main,first.then_case.seq[2]]),None)
    marked=t.AttrStmt(original.node.var,WS_SCOPE_ATTRIBUTE,1,t.SeqStmt([first,*list(original.body.seq)[1:]]))
    result,report=run(t.AttrStmt(original.node,'thread_extent',256,marked),'full')
    scope,=result.ws_scopes
    guarded=[o for o in scope.operations if o.operand_guards and o.site.kind=='load']
    assert guarded
    if inactive:
        assert all(o.activation=='inactive' and all(g.status=='inactive' and g.query is None for g in o.operand_guards) for o in guarded)
    else:
        assert not scope.diagnostics
        assert len(guarded)==4
        for op in guarded:
            assert len(op.operand_guards)==1
            guard=op.operand_guards[0]
            assert guard.status=='prepared'
            assert 'i' in str(guard.effective_expression)
            assert 'inner' not in str(guard.effective_expression)
            assert guard.query is not None
        assert {g.polarity for o in guarded for g in o.operand_guards}=={False,True}
    json.dumps(report)
