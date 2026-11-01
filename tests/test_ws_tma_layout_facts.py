"""Forward compiler layouts select TMA arrival semantics without name matching."""
from dataclasses import replace
from types import SimpleNamespace
import pytest
from conftest import needs_tilelang
from test_ws_protocol_solver import Fixture, replace_namespace

pytestmark = needs_tilelang


def copy_fixture():
    from tilelang.layout import Layout
    from tilesight_for_tilelang.semantics.contracts import AccessDescription
    f = Fixture()
    f.op('copy', 'tl.tileop.tma_copy', 'p', (0,128))
    a = f.t.decl_buffer((1,16,8192), 'float32', name='A')
    s = f.t.decl_buffer((2,64), 'float32', name='S', scope='shared.dyn')
    accesses = (AccessDescription('src','read','tile_region',a,'A','A',(0,0,0),(1,1,64)),
                AccessDescription('dst','write','tile_region',s,'S','S',(0,0),(1,64)))
    op = replace(f.operations[0], site=replace_namespace(f.operations[0].site,
        accesses=accesses, expression=SimpleNamespace(annotations={'leader_scope_threads':128})))
    layout = Layout(s.shape, lambda i,j: (i//256,j//256,i%256,j%256))
    return f, op, s, layout


def test_forward_layout_is_identity_bound_and_not_a_physical_contiguity_claim():
    from tilelang.layout import make_linear_layout
    from tilesight_for_tilelang.capture_layouts import SharedLayoutFact
    from tilesight_for_tilelang.semantics.scheduling_plan.ws.tma_facts import prepare_tma_facts
    f,op,s,layout = copy_fixture()
    fact = SharedLayoutFact(s,layout)
    assert prepare_tma_facts(op)[1] == 'bulk_variant_unresolved'
    assert prepare_tma_facts(op,(fact,fact))[1] == 'descriptor_bulk_shared_layout_not_linear'
    linear = SharedLayoutFact(s,make_linear_layout(s))
    assert prepare_tma_facts(op,(linear,))[1] == 'bulk_variant_unresolved'
    assert prepare_tma_facts(op,(fact,linear))[1] == 'shared_layout_facts_conflict'
    # Neither identical spelling nor a different view of the same storage binds.
    for other in (f.t.decl_buffer(s.shape,s.dtype,name='S',scope='shared.dyn'),
                  f.t.decl_buffer(s.shape,s.dtype,name='view',data=s.data,scope='shared.dyn')):
        assert not other.same_as(s)
        assert prepare_tma_facts(op,(SharedLayoutFact(other,layout),))[1] == 'bulk_variant_unresolved'


def test_forward_fact_capture_deduplicates_and_survives_branch_selection():
    from tilelang import tvm
    from tilesight_for_tilelang.capture_layouts import shared_layout_facts
    from tilesight_for_tilelang.semantics.structure_pass import normalize_structure, structure_report
    from tilesight_for_tilelang.semantics.structure import extract_structure
    from tilesight_for_tilelang.semantics.branch_selection import select_branches, branch_selection_report
    f,op,s,layout = copy_fixture()
    t=f.t
    body=t.Evaluate(t.BufferLoad(s,[0,0]))
    inner=t.SBlock([],[],[],'inner',body,annotations={'layout_map':{s.data:layout}})
    outer=t.SBlock([],[],[],'outer',t.SBlockRealize([],True,inner),alloc_buffers=[s],
                   annotations={'layout_map':{s.data:layout}})
    stmt=t.SBlockRealize([],True,outer)
    facts=shared_layout_facts(tvm.IRModule({'main':t.PrimFunc([],stmt)}))
    assert len(facts)==1 and facts[0].buffer.same_as(s)
    result=normalize_structure(extract_structure(stmt),compiler_layout_facts=facts)
    selected=select_branches(result)
    assert selected.compiler_layout_facts is facts
    assert branch_selection_report(selected)['compiler_layout_facts']==structure_report(result)['compiler_layout_facts']


def test_descriptor_layout_arrival_reaches_generation_solver():
    from tilesight_for_tilelang.semantics.scheduling_plan.ws.contracts import ProtocolScalar
    from tilesight_for_tilelang.semantics.scheduling_plan.ws_dependency.analysis import analyze_ws_scope
    f=Fixture()
    copy=f.op('copy','tl.tileop.tma_copy','p',(0,128),slot=0)
    p=f.protocols[-1]
    f.protocols[-1]=replace(p,election=(128,(0,)),arrival_rule='descriptor_bulk_shared_layout_not_linear',
        scalars=p.scalars+(ProtocolScalar(('annotation/emit_arrive',),1,f.t.IntImm('int32',1),'constant'),))
    wait=f.op('wait','tl.mbarrier_wait_parity','c',(128,256),slot=0,phase=0)
    plan=analyze_ws_scope(f.scope([copy,wait],[('bar',(1,))]))
    assert not plan.diagnostics and len(plan.flips)==1
    assert {e.kind for e in plan.barrier_result.inventory.effects if e.occurrence.event.event_id=='copy'}=={'arrival','transaction'}
    assert next(e for e in plan.barrier_result.inventory.effects if e.kind=='arrival').weight==1
