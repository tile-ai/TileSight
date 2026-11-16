"""Representative rounds bind thread predicates, not operation coordinates."""
import pytest
from conftest import needs_tilelang
from test_frontend_s3 import api, stores
from test_frontend_s4 import run
from tilesight_for_tilelang.frontend import analyze_s3
from tilesight_for_tilelang.frontend.scenarios import select_scenarios
from tilesight_for_tilelang.frontend.contracts import payload
from tilesight_for_tilelang.frontend.pipeline import validate

pytestmark = needs_tilelang


def build(style='topk'):
    tvm,t=api();tx=t.Var('tx','int32');k=t.Var('k','int32')
    out=t.decl_buffer((8,256),'int32',name='out')
    condition=tx+t.shift_left(1,k)<256 if style=='topk' else t.shift_left(1,k)<=tx%32
    body=t.For(k,0,5,t.ForKind.SERIAL,t.IfThenElse(condition,
        t.BufferStore(out,1,[k,tx]),t.BufferStore(out,2,[k,tx])))
    iv=t.IterVar(tvm.ir.Range(0,256),tx,t.IterVar.ThreadIndex,'threadIdx.x')
    return t.PrimFunc([out.data],t.AttrStmt(iv,'thread_extent',256,body),buffer_map={out.data:out})


@pytest.mark.parametrize('style,counts', [('topk',[255,1]),('scan',[248,8])])
def test_mixed_filter_rebinds_exact_participants_without_axis_leak(style,counts):
    source=analyze_s3(build(style));before=payload(source)
    m=select_scenarios(source)
    assert payload(source)==before
    assert set(m.operations)==set(source.operations)
    branch=next(n for n in m.nodes.values() if n.kind=='branch')
    selection=m.selections[branch.node_id]
    assert selection['policy']=='representative_participants' and selection['edge'] is None
    assert list(selection['selection_bindings'].values())==[0]
    assert not m.coordinate_bindings
    assert [int(o.participants.value['count'].value) for o in stores(m)]==counts
    for op in stores(m):
        assert not op.participants.value['joint_guards']
        ctx=m.contexts[op.execution_context_ref]
        assert ctx.source_reachability[0][0]==selection['condition_ref']
        assert ctx.effective_model_guards[0][0]==selection['model_predicate_ref']
        address=next(p.address.value for p in op.operands if p.role=='address')
        assert str(address['offsets'][0])=='k'
        assert not m.work_variations[op.instance_id]['participant_axis_ids'] or all(
            a['kind']!='temporal_loop' for a in ctx.axes
            if a['axis_id'] in m.work_variations[op.instance_id]['participant_axis_ids'])
    assert not validate(m)


def test_ws_mixed_filter_is_not_representative_bound():
    source=analyze_s3(build())
    for n in source.nodes.values():n.ws_scope=True
    m=select_scenarios(source)
    assert not m.selections
    assert all(o.participants.value['joint_guards'] for o in stores(m))


def test_unknown_round_extent_does_not_invent_thread_count():
    tvm,t=api();tx=t.Var('tx','int32');k=t.Var('k','int32');count=t.Var('count','int32')
    out=t.decl_buffer((64,),'int32',name='out')
    body=t.For(k,0,count,t.ForKind.SERIAL,t.IfThenElse(tx<k,t.BufferStore(out,1,[tx]),None))
    iv=t.IterVar(tvm.ir.Range(0,64),tx,t.IterVar.ThreadIndex,'threadIdx.x')
    m=run(t.AttrStmt(iv,'thread_extent',64,body),(out,))
    assert not m.selections
    assert any(x['code']=='representative_iteration_unresolved' for x in m.findings)
    assert stores(m)[0].participants.value['count'].state=='unresolved'


def test_factored_numerical_condition_keeps_round_binding_and_source_history():
    tvm,t=api();tx=t.Var('tx','int32');k=t.Var('k','int32')
    data=t.decl_buffer((64,),'int32',name='data');out=t.decl_buffer((64,),'int32',name='out')
    body=t.For(k,0,4,t.ForKind.SERIAL,t.IfThenElse(t.And(tx<32-k,data[tx]>0),t.BufferStore(out,1,[tx]),None))
    iv=t.IterVar(tvm.ir.Range(0,64),tx,t.IterVar.ThreadIndex,'threadIdx.x')
    m=run(t.AttrStmt(iv,'thread_extent',64,body),(data,out))
    selection=next(iter(m.selections.values()))
    assert selection['policy']=='representative_participants'
    assert selection['prior_selection']['policy']=='modeled_conjuncts'
    assert int(stores(m)[0].participants.value['count'].value)==32
    assert not validate(m)


def test_nested_loop_aliases_bind_only_the_thread_predicate():
    tvm,t=api();tx=t.Var('tx','int32');k=t.Var('k','int32');j=t.Var('j','int32');alias=t.Var('alias','int32')
    out=t.decl_buffer((16,64),'int32',name='out')
    body=t.For(k,3,4,t.ForKind.SERIAL,
        t.For(j,k+1,2,t.ForKind.SERIAL,t.IfThenElse(t.Let(alias,k+1,tx<alias+j),t.BufferStore(out,1,[k,tx]),None)))
    iv=t.IterVar(tvm.ir.Range(0,64),tx,t.IterVar.ThreadIndex,'threadIdx.x')
    m=run(t.AttrStmt(iv,'thread_extent',64,body),(out,))
    choice=next(iter(m.selections.values()))
    assert {m.symbols[s]['name']:v for s,v in choice['selection_bindings'].items()}=={'k':3,'j':4}
    op=stores(m)[0]
    assert int(op.participants.value['count'].value)==8
    assert str(next(p.address.value['offsets'][0] for p in op.operands if p.role=='address'))=='k'
    assert not validate(m)


def test_mixed_thread_model_does_not_restrict_unconditional_successor():
    tvm,t=api();tx=t.Var('tx','int32');k=t.Var('k','int32')
    out=t.decl_buffer((8,64),'int32',name='out')
    body=t.For(k,0,4,t.ForKind.SERIAL,t.SeqStmt([
        t.IfThenElse(tx<16-k,t.BufferStore(out,1,[k,tx]),None),t.BufferStore(out,2,[k,tx])]))
    iv=t.IterVar(tvm.ir.Range(0,64),tx,t.IterVar.ThreadIndex,'threadIdx.x')
    m=run(t.AttrStmt(iv,'thread_extent',64,body),(out,))
    conditional,successor=stores(m)
    assert int(conditional.participants.value['count'].value)==16
    assert int(successor.participants.value['count'].value)==64
    ctx=m.contexts[successor.execution_context_ref]
    assert not ctx.effective_model_guards and not ctx.condition_facts
    assert not validate(m)


@pytest.mark.parametrize('with_data', [False,True])
def test_factored_choice_cannot_change_round_to_make_thread_filter_nonempty(with_data):
    tvm,t=api();tx=t.Var('tx','int32');k=t.Var('k','int32')
    data=t.decl_buffer((64,),'int32',name='data');out=t.decl_buffer((64,),'int32',name='out')
    condition=t.And(k==0,tx<k)
    if with_data:condition=t.And(condition,data[tx]>0)
    body=t.For(k,0,4,t.ForKind.SERIAL,t.IfThenElse(condition,t.BufferStore(out,1,[tx]),None))
    iv=t.IterVar(tvm.ir.Range(0,64),tx,t.IterVar.ThreadIndex,'threadIdx.x')
    m=run(t.AttrStmt(iv,'thread_extent',64,body),(data,out))
    assert not stores(m)
    assert not any(x['stage']=='S4' for x in m.findings)
    assert all(v==0 for s in m.selections.values() for v in s.get('selection_bindings',{}).values())
    assert not validate(m)


def test_validator_rejects_inconsistent_selection_history():
    tvm,t=api();tx=t.Var('tx','int32');k=t.Var('k','int32')
    out=t.decl_buffer((64,),'int32',name='out')
    body=t.For(k,0,4,t.ForKind.SERIAL,t.IfThenElse(t.And(k<2,tx<32-k),t.BufferStore(out,1,[tx]),None))
    iv=t.IterVar(tvm.ir.Range(0,64),tx,t.IterVar.ThreadIndex,'threadIdx.x')
    m=run(t.AttrStmt(iv,'thread_extent',64,body),(out,))
    choice=next(iter(m.selections.values()))
    assert not validate(m)
    choice['selection_bindings']={s:v+1 for s,v in choice['selection_bindings'].items()}
    assert any(code=='representative_selection_bindings_conflict' for _,code in validate(m))


@pytest.mark.parametrize('factored', [False,True])
def test_nested_filter_inherits_all_ancestor_representative_choices(factored):
    tvm,t=api();tx=t.Var('tx','int32');k=t.Var('k','int32')
    out=t.decl_buffer((64,),'int32',name='out')
    guard=t.And(k<=1,tx<32) if factored else k<=1
    body=t.For(k,0,4,t.ForKind.SERIAL,t.IfThenElse(guard,
        t.IfThenElse(tx<k,t.BufferStore(out,1,[tx]),None),None))
    iv=t.IterVar(tvm.ir.Range(0,64),tx,t.IterVar.ThreadIndex,'threadIdx.x')
    m=run(t.AttrStmt(iv,'thread_extent',64,body),(out,))
    assert not stores(m)
    assert not any(x['stage']=='S4' for x in m.findings)
    assert not validate(m)


def test_fixed_outer_axis_does_not_prevent_first_legal_inner_round():
    tvm,t=api();tx=t.Var('tx','int32');k=t.Var('k','int32');j=t.Var('j','int32')
    out=t.decl_buffer((64,),'int32',name='out')
    body=t.For(k,0,4,t.ForKind.SERIAL,t.IfThenElse(tx<k+1,
        t.For(j,0,4,t.ForKind.SERIAL,t.IfThenElse(tx<j,t.BufferStore(out,1,[tx]),None)),None))
    iv=t.IterVar(tvm.ir.Range(0,64),tx,t.IterVar.ThreadIndex,'threadIdx.x')
    m=run(t.AttrStmt(iv,'thread_extent',64,body),(out,))
    assert len(stores(m))==1 and int(stores(m)[0].participants.value['count'].value)==1
    choices=[{m.symbols[s]['name']:v for s,v in r['selection_bindings'].items()}
             for r in m.selections.values()]
    assert {'k':0} in choices and {'j':1} in choices
    from tilesight_for_tilelang.frontend.scenario_evidence import iteration_choices
    merged,conflicts=iteration_choices(m.selections.values())
    assert not conflicts and {m.symbols[s]['name']:v for s,v in merged.items()}=={'k':0,'j':1}
    assert not validate(m)
