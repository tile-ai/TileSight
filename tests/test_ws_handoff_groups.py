"""Main handoffs are associated by protocol endpoints; other loops survive."""
import pytest
from conftest import needs_tilelang
from test_ws_structure import fixture
from test_execution_structure import run
from test_ws_preparation import walk
pytestmark=needs_tilelang


def alter_first(edit):
    from tilelang import tvm
    t=tvm.tirx
    source=fixture()
    first=source.body.seq[0]
    body=edit(first.then_case.seq[1])
    first=t.IfThenElse(first.condition,body,None)
    return t.AttrStmt(source.node,'thread_extent',256,t.SeqStmt([first,*list(source.body.seq)[1:]]))


def test_preparation_and_independent_pipeline_remain_ordered_without_extra_core():
    from tilelang import tvm
    t=tvm.tirx
    x,y=t.Var('pre','int32'),t.Var('post','int32')
    source=alter_first(lambda main:t.SeqStmt([
        t.For(x,0,128,t.ForKind.SERIAL,t.Evaluate(x+1)),main,
        t.For(y,0,8,t.ForKind.SERIAL,t.Evaluate(y+2),annotations={'tl_pipelined_num_stages':2})]))
    result,_=run(source)
    scope,=result.ws_scopes
    assert not scope.diagnostics
    assert len(scope.loops)==2 and len(scope.handoff_groups)==1
    loops=[n for n in walk(scope.root) if n.original.loop is not None]
    assert [str(n.original.loop.variable) for n in loops]==['pre','i','post','j']
    assert [n.kind for n in loops]==['loop','role_loop','loop','role_loop']
    assert scope.handoff_groups[0].extent_relation=='different'


def test_slot_equality_controls_carrier_even_if_barrier_only_mentions_selector():
    from tilelang import tvm
    t=tvm.tirx
    s=t.Var('slot','int32')
    def edit(main):
        call=main.body.value
        buffer=call.args[0].buffer
        arrive=t.Evaluate(t.call_intrin('handle',call.op,buffer[s]))
        inner=t.For(s,0,2,t.ForKind.SERIAL,t.IfThenElse(s==main.loop_var%2,arrive,None))
        return t.For(main.loop_var,main.min,main.extent,main.kind,inner)
    result,_=run(alter_first(edit),'full')
    scope,=result.ws_scopes
    assert not scope.diagnostics
    assert [str(l.header.variable) for l in scope.loops]==['i','j']
    assert any(e.selector_loops and e.basis=='selector_equality' for e in scope.handoff_endpoints)
    assert any(n.kind=='serial_instances' for n in walk(scope.root))


def test_outer_pipeline_does_not_absorb_inner_recurrent_handoff():
    from tilelang import tvm
    t=tvm.tirx
    outer=t.Var('outer','int32')
    result,_=run(alter_first(lambda main:t.For(outer,0,4,t.ForKind.SERIAL,main,
        annotations={'tl_pipelined_num_stages':2})))
    scope,=result.ws_scopes
    assert [str(l.header.variable) for l in scope.loops]==['i','j']
    assert not scope.expansions
    assert any(n.kind=='loop' and str(n.original.loop.variable)=='outer' for n in walk(scope.root))


def test_recurring_ancestor_events_are_not_deleted_or_labeled_one_time():
    from tilelang import tvm
    t=tvm.tirx
    outer=t.Var('outer','int32')
    def edit(main):
        return t.For(outer,0,4,t.ForKind.SERIAL,t.SeqStmt([main,main.body]))
    result,_=run(alter_first(edit))
    scope,=result.ws_scopes
    assert {str(l.header.variable) for l in scope.loops}=={'outer','i','j'}
    assert any(d.code=='ws_nested_handoff_carriers' for d in scope.diagnostics)
    assert not any(e.basis=='single_trip_enclosing_boundary' for e in scope.handoff_endpoints)


def test_distinct_slot_groups_can_have_multiple_sequential_loops_per_role():
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.structure import WS_SCOPE_ATTRIBUTE
    t=tvm.tirx
    source=fixture()
    branches=[]
    for first in (source.body.seq[0],source.body.seq[2]):
        main=first.then_case.seq[1]
        call=main.body.value
        barrier=call.args[0].buffer
        big=t.decl_buffer((4,), 'uint64', data=barrier.data, scope='shared')
        args=[big[call.args[0].indices[0]+2],*list(call.args)[1:]]
        second=t.For(main.loop_var,main.min,main.extent,main.kind,t.Evaluate(t.call_intrin('handle',call.op,*args)))
        branches.append(t.IfThenElse(first.condition,t.SeqStmt([main,second]),None))
    body=t.AttrStmt(source.node.var,WS_SCOPE_ATTRIBUTE,1,t.SeqStmt(branches))
    result,_=run(t.AttrStmt(source.node,'thread_extent',256,body))
    scope,=result.ws_scopes
    assert len(scope.handoff_groups)==2 and len(scope.loops)==4
    assert not scope.diagnostics


def test_marked_scope_without_supported_association_has_selection_diagnostic():
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.structure import WS_SCOPE_ATTRIBUTE
    t=tvm.tirx
    source=fixture(waits_only=True)
    body=t.AttrStmt(source.node.var,WS_SCOPE_ATTRIBUTE,1,source.body)
    result,_=run(t.AttrStmt(source.node,'thread_extent',256,body))
    scope,=result.ws_scopes
    assert not scope.handoff_groups
    assert any(d.code=='ws_handoff_selection_unavailable' for d in scope.diagnostics)
    assert sum(n.original.loop is not None for n in walk(scope.root))==2


def test_extent_comparison_uses_symbol_identity_not_spelling():
    from tilelang import tvm
    from types import SimpleNamespace as NS
    from tilesight_for_tilelang.semantics.scheduling_plan.ws.handoffs import group_handoffs
    t=tvm.tirx
    x,y=t.Var('n','int32'),t.Var('n','int32')
    endpoints=[NS(operation_ref='a',carrier=(0,)),NS(operation_ref='b',carrier=(1,))]
    association=NS(contribution_ref='a',wait_ref='b')
    def groups(a,b):
        loops=[NS(occurrence=(i,),loop_ref=str(i),role_ref=str(i),effective_extent=e,activation='active')
               for i,e in enumerate((a,b))]
        return group_handoffs('test',endpoints,loops,(association,))[0]
    assert groups(x,y)[0].extent_relation=='parameterized'
    assert groups(x,x)[0].extent_relation=='same_symbolic_expression'
