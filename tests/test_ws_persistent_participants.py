"""Task queries refresh membership, without assuming unknown thread predicates."""
from dataclasses import replace
import pytest
from conftest import needs_tilelang

pytestmark=needs_tilelang


def fixture():
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.structure_pass import analyze_structure,walk_structure
    from tilesight_for_tilelang.semantics.structure import WS_SCOPE_ATTRIBUTE
    t=tvm.tirx;tx=t.Var('tx','int32');k=t.Var('k','int32')
    body=t.For(k,0,8,t.ForKind.SERIAL,t.IfThenElse(tx<128,t.Evaluate(1),None))
    iv=t.IterVar(tvm.ir.Range(0,256),tx,t.IterVar.ThreadIndex,'threadIdx.x')
    result=analyze_structure(t.AttrStmt(iv,'thread_extent',256,t.AttrStmt(tx,WS_SCOPE_ATTRIBUTE,1,body)))
    node=next(n for n in walk_structure(result.normalized_root)
              if n.syntax is not None and n.syntax.kind=='evaluate')
    stale=replace(node.context.participants,definite=False,membership_definite=False,
                  reasons=('participant_predicate_unresolved',))
    return t,tx,k,replace(node,context=replace(node.context,participants=stale))


@pytest.mark.parametrize('polarity',[True,False])
def test_resolved_slot_guard_refreshes_exact_membership_but_keeps_occurrence(polarity):
    from tilesight_for_tilelang.semantics.scheduling_plan.ws.persistent.participants import bind_participants
    t,tx,k,node=fixture()
    domain=bind_participants(node,(),((tx<128,True,(),'participant'),(k%2==0,polarity,(),'coordinate')))
    assert domain.exact_membership and not domain.definite
    assert domain.box.bounds==((0,128),)
    assert not node.context.participants.exact_membership


@pytest.mark.parametrize('kind',['mixed','unknown','unknown_context'])
def test_unresolved_thread_membership_is_not_promoted(kind):
    from tilesight_for_tilelang.semantics.scheduling_plan.ws.persistent.participants import bind_participants
    t,tx,k,node=fixture()
    if kind=='unknown_context':node=replace(node,status='unknown_context')
    condition=tx<k if kind=='mixed' else None if kind=='unknown' else k%2==0
    domain=bind_participants(node,(),((tx<128,True,(),'participant'),(condition,True,(),'coordinate')))
    assert not domain.exact_membership


def test_task_binding_can_narrow_a_thread_predicate():
    from types import SimpleNamespace
    from tilesight_for_tilelang.semantics.scheduling_plan.ws.persistent.participants import bind_participants
    t,tx,k,node=fixture()
    domain=bind_participants(node,(SimpleNamespace(variable=k,actual_value=7),),
                             ((tx<128,True,(),'participant'),(tx<k,True,(),'participant')))
    assert domain.exact_membership and domain.box.bounds==((0,7),)
