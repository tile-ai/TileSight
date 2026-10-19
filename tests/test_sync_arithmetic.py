"""Arithmetic facts do not claim cohort matching or completion closure."""
from dataclasses import replace
import random

import pytest
pytest.importorskip('tilelang')
from tilelang import tvm
from tilesight_for_tilelang.semantics.contracts import ExecutionAxis,SourceRef
from tilesight_for_tilelang.semantics.dependencies.recursive import root_domain,enter_axis
from tilesight_for_tilelang.semantics.dependencies.sync_arithmetic import (
    contribution,slot_visits,visit_count,visit_prefix)
from test_sync_facts import barrier,block,call,copy,collect
from test_recursive_kernel_context import binding

t=tvm.tirx


def ring(expr_fn,lo=0,hi=128,slots=3,dtype='int32'):
    k=t.Var('k',dtype)
    axis=ExecutionAxis(SourceRef(('loop',)),k,lo,hi-lo,'temporal')
    domain=enter_axis(root_domain(),axis)
    return slot_visits(expr_fn(k),axis,domain,slots)


@pytest.mark.parametrize('a,b,m,lo,hi',[
    (1,0,3,0,128),(1,1,2,1,64),(1,-1,2,1,64),
    (2,1,6,-10,23),(-2,-3,6,-11,14),(0,2,3,-9,31),
    (3,2,7,100,115),(-1,0,3,-100,-33)])
def test_ring_visits_and_symbolic_prefix_match_integer_oracle(a,b,m,lo,hi):
    result=ring(lambda k:t.floormod(a*k+b,m),lo,hi,m)
    assert not result.gaps,result.gaps
    for v in result.visits:
        assert visit_count(v)==sum((a*i+b)%m==v.slot for i in range(lo,hi))
        prefix=visit_prefix(v)
        for i in range(lo,hi):
            expected=sum((a*j+b)%m==v.slot for j in range(lo,i))
            assert visit_count(v,i)==expected
            actual=tvm.arith.Analyzer().simplify(t.stmt_functor.substitute(
                prefix,{v.axis.variable:t.IntImm(v.axis.variable.dtype,i)}))
            assert int(actual)==expected


def test_random_congruences_do_not_enumerate_in_production():
    rng=random.Random(42)
    for _ in range(60):
        a,b,m=rng.randint(-6,6),rng.randint(-12,12),rng.randint(1,9)
        lo=rng.randint(-20,20);hi=lo+rng.randint(1,30)
        result=ring(lambda k:t.floormod(a*k+b,m),lo,hi,m)
        assert not result.gaps,(a,b,m,lo,hi,result.gaps)
        assert [visit_count(v) for v in result.visits]==[
            sum((a*i+b)%m==s for i in range(lo,hi)) for s in range(m)]


def test_family_count_independent_of_trip_count_and_preserves_axis():
    result=ring(lambda k:k%3,0,1000000000,3)
    assert not result.gaps and len(result.visits)==3
    assert sum(visit_count(v) for v in result.visits)==1000000000
    assert all(v.axis is result.axis for v in result.visits)


def test_empty_loop_does_not_evaluate_unexecuted_slot():
    result=ring(lambda k:t.call_extern('int32','opaque'),4,4,2)
    assert not result.gaps and all(visit_count(v)==0 for v in result.visits)


@pytest.mark.parametrize('form',[lambda k:t.IntImm('int32',3),lambda k:k%4])
def test_out_of_allocation_visits_are_not_discarded(form):
    result=ring(form,0,10,3)
    assert result.gaps==('slot_allocation_range_not_interpreted',) and not result.visits


def test_finite_width_checked_before_cancellation():
    def unsafe(k):
        term=t.Add(k,t.IntImm('int8',120))
        return t.FloorMod(t.Sub(term,term),t.IntImm('int8',3))
    result=ring(unsafe,0,16,3,'int8')
    assert result.gaps and not result.visits


def test_truncmod_is_not_floor_modulo_on_negative_coordinates():
    result=ring(lambda k:t.truncmod(k,3),-10,10,3)
    assert result.gaps and not result.visits


def test_printed_loop_name_does_not_bind_foreign_axis():
    other=t.Var('k','int32')
    result=ring(lambda k:other%3)
    assert result.gaps and not result.visits


def test_prefix_widening_does_not_wrap_int64_minimum():
    result=ring(lambda k:t.IntImm('int64',0),-(2**63),-(2**63)+4,1,'int64')
    assert result.gaps


@pytest.mark.parametrize('change',['missing','source','origin','execution'])
def test_slot_axis_requires_original_structural_identity(change):
    k=t.Var('k','int32')
    axis=ExecutionAxis(SourceRef(('loop',)),k,0,8,'temporal')
    domain=enter_axis(root_domain(),axis)
    if change=='missing':
        domain=replace(domain,axes=())
    elif change=='source':
        axis=replace(axis,source=SourceRef(('other_loop',)))
    elif change=='origin':
        axis=replace(axis,start=-1,extent=10)
    else:
        axis=replace(axis,execution='serial_element')
    result=slot_visits(k%2,axis,domain,2)
    assert result.gaps==('slot_axis_not_owned_by_domain',) and not result.visits


@pytest.mark.parametrize('lo,hi,scope,expected',[
    (0,128,32,4),(0,128,64,2),(128,256,128,1),
    (17,33,32,2),(33,65,64,1),(33,64,128,0),
    (256,288,32,1),(0,17,None,1)])
def test_elected_count_uses_absolute_active_warps(lo,hi,scope,expected):
    b=barrier();tx=t.Var('tx','int32')
    inventory,_=collect(block([b],binding(tx,'threadIdx.x',384,
        t.IfThenElse(t.And(tx>=lo,tx<hi),t.Evaluate(copy(b,leader=scope,arrive=1)),None))))
    event=next(e for e in inventory.effects if e.kind=='arrive')
    result=contribution(event,inventory)
    assert not result.gaps and result.count==expected


@pytest.mark.parametrize('scope',[None,32,128])
def test_split_active_set_is_not_re_elected(scope):
    b=barrier();tx=t.Var('tx','int32')
    inventory,_=collect(block([b],binding(tx,'threadIdx.x',128,
        t.IfThenElse(tx!=17,t.Evaluate(copy(b,leader=scope,arrive=1)),None))))
    events=[e for e in inventory.effects if e.kind=='arrive']
    assert len(events)==2
    assert all(contribution(e,inventory).gaps==('elected_active_set_union_not_interpreted',)
               for e in events)


def test_identical_references_do_not_re_elect_or_duplicate_count():
    b=barrier();tx=t.Var('tx','int32')
    inventory,_=collect(block([b],binding(tx,'threadIdx.x',128,t.Evaluate(copy(b,arrive=1)))))
    event=next(e for e in inventory.effects if e.kind=='arrive')
    repeated=replace(inventory,effects=inventory.effects+(event,event))
    assert contribution(event,repeated).count==4


def test_explicit_thread_count_is_neither_bytes_nor_one():
    b=barrier();tx=t.Var('tx','int32')
    inventory,_=collect(block([b],binding(tx,'threadIdx.x',128,
        t.Evaluate(call('tirx.ptx_arrive_barrier_expect_tx',b[0],4096)))))
    event=next(e for e in inventory.effects if e.kind=='arrive')
    assert contribution(event,inventory).count==128


def test_no_physical_binding_is_not_assumed_one_thread():
    b=barrier();inventory,_=collect(block([b],t.Evaluate(call('tirx.ptx_arrive_barrier',b[0]))))
    result=contribution(inventory.effects[0],inventory)
    assert result.count is None and result.gaps


def test_election_does_not_guess_multidimensional_warp_linearization():
    b=barrier();tx=t.Var('tx','int32');ty=t.Var('ty','int32')
    inventory,_=collect(block([b],binding(tx,'threadIdx.x',32,
        binding(ty,'threadIdx.y',2,t.Evaluate(copy(b,arrive=1))))))
    event=next(e for e in inventory.effects if e.kind=='arrive')
    assert contribution(event,inventory).gaps==('elected_physical_coordinates_not_interpreted',)


@pytest.mark.parametrize('declared,restricted,allowed',[(1,False,True),(2,False,False),(2,True,False)])
def test_only_declared_zero_singleton_yz_axes_reduce_to_one_dimension(declared,restricted,allowed):
    b=barrier();tx=t.Var('tx','int32');ty=t.Var('ty','int32');tz=t.Var('tz','int32')
    body=t.Evaluate(copy(b,leader=128,arrive=1))
    if restricted:body=t.IfThenElse(ty==0,body,None)
    inventory,_=collect(block([b],binding(tx,'threadIdx.x',128,
        binding(ty,'threadIdx.y',declared,binding(tz,'threadIdx.z',1,body)))))
    event=next(e for e in inventory.effects if e.kind=='arrive')
    result=contribution(event,inventory)
    assert (result.count==1 and not result.gaps) if allowed else result.gaps
    assert len([a for a in event.domain.axes if a.execution=='thread'])==3
