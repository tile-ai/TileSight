"""Affine interval partitioning retains source coordinates and local guards."""
import json

import pytest
from conftest import needs_tilelang
from tilesight_for_tilelang.semantics.branch_selection import select_branches, branch_selection_report
from tilesight_for_tilelang.semantics.structure_pass import analyze_structure
from tilesight_for_tilelang.semantics.scheduling_plan.pipeline_segments import plan_segments, choice_for


def fixture(condition, *, minimum=0, extent=12):
    from tilelang import tvm
    t = tvm.tirx
    k = t.Var('k', 'int32')
    a = t.decl_buffer((32,), 'float32', scope='shared')
    stmt = t.For(k, minimum, extent, t.ForKind.SERIAL,
        t.IfThenElse(condition(t,k), t.BufferStore(a, t.FloatImm('float32',1), [k]),
                     t.BufferStore(a, t.FloatImm('float32',2), [k])),
        annotations={'tl_pipelined_num_stages':2})
    selected = select_branches(analyze_structure(stmt))
    before = json.dumps(branch_selection_report(selected),sort_keys=True)
    plans = plan_segments(selected.normalized_root)
    assert json.dumps(branch_selection_report(selected),sort_keys=True) == before
    return selected.normalized_root, plans


def guard(node):
    if node.execution_condition is not None:
        return node
    for _,child in node.children:
        found = guard(child)
        if found is not None:
            return found


@needs_tilelang
@pytest.mark.parametrize('condition,expected',[
    (lambda t,k:k<5, [(0,5,'then'),(5,7,'else')]),
    (lambda t,k:2*k+1<=10, [(0,5,'then'),(5,7,'else')]),
    (lambda t,k:-2*k+9>0, [(0,5,'then'),(5,7,'else')]),
    (lambda t,k:t.EQ(k,5), [(0,5,'else'),(5,1,'then'),(6,6,'else')]),
    (lambda t,k:t.NE(k,5), [(0,5,'then'),(5,1,'else'),(6,6,'then')]),
    (lambda t,k:t.And(k>=3,k<8), [(0,3,'else'),(3,5,'then'),(8,4,'else')]),
])
def test_exact_integer_cuts(condition,expected):
    node,plans=fixture(condition)
    g=guard(node)
    assert [(int(p.minimum),int(p.extent),choice_for(p,g)) for p in plans]==expected
    assert all(p.variable.same_as(node.loop.variable) for p in plans)


@needs_tilelang
def test_nonzero_start_and_domain_clipping():
    node,plans=fixture(lambda t,k:t.Or(k<4,k>=7),minimum=3,extent=6)
    g=guard(node)
    assert [(int(p.minimum),int(p.extent),choice_for(p,g)) for p in plans]==[
        (3,1,'then'),(4,3,'else'),(7,2,'then')]


@needs_tilelang
def test_modulo_and_other_coordinate_not_selected():
    from tilelang import tvm
    t=tvm.tirx
    _,plans=fixture(lambda t,k:t.EQ(k%2,0))
    assert plans==()
    tx=t.Var('tx','int32')
    _,plans=fixture(lambda t,k:k<tx)
    assert plans==()


@needs_tilelang
def test_symbolic_clipping_has_nonnegative_extent_and_valid_conditional_choices():
    from dataclasses import replace
    from tilelang import tvm
    t=tvm.tirx
    node,_=fixture(lambda t,k:k<5)
    n=t.Var('n','int32')
    node=replace(node,loop=replace(node.loop,extent=replace(node.loop.extent,value=n,status='symbolic')))
    plans=plan_segments(node)
    assert len(plans)==2
    for actual in (0,2,5,8):
        sizes=[int(tvm.arith.Analyzer().simplify(t.stmt_functor.substitute(p.extent,{n:t.IntImm('int32',actual)}))) for p in plans]
        assert all(x>=0 for x in sizes)
        assert sum(sizes)==actual


@needs_tilelang
def test_common_partition_and_unsupported_guard_retention():
    from tilelang import tvm
    t=tvm.tirx;k=t.Var('k','int32');a=t.decl_buffer((32,),'float32')
    def store(value):return t.BufferStore(a,t.FloatImm('float32',value),[k])
    stmt=t.For(k,0,12,t.ForKind.SERIAL,t.SeqStmt([
        t.IfThenElse(k<4,store(1),store(2)),
        t.IfThenElse(k<8,store(3),store(4)),
        t.IfThenElse(t.EQ(k%2,0),store(5),store(6))]),annotations={'tl_pipelined_num_stages':2})
    node=select_branches(analyze_structure(stmt)).normalized_root
    plans=plan_segments(node)
    assert [(int(p.minimum),int(p.extent)) for p in plans]==[(0,4),(4,4),(8,4)]
    assert all(len(p.choices)==2 for p in plans)


@needs_tilelang
def test_nested_pipeline_is_not_inspected():
    from tilelang import tvm
    t=tvm.tirx;k=t.Var('k','int32');j=t.Var('j','int32');a=t.decl_buffer((32,),'float32')
    inner=t.For(j,0,12,t.ForKind.SERIAL,t.IfThenElse(k<4,t.BufferStore(a,t.FloatImm('float32',1),[0]),None),
                annotations={'tl_pipelined_num_stages':2})
    outer=t.For(k,0,12,t.ForKind.SERIAL,inner,annotations={'tl_pipelined_num_stages':2})
    node=select_branches(analyze_structure(outer)).normalized_root
    assert plan_segments(node)==()
