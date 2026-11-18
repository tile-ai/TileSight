import pytest
from conftest import needs_tilelang
from test_frontend_s3 import api, stores
from test_frontend_s4 import run
from tilesight_for_tilelang.frontend import analyze_s3
from tilesight_for_tilelang.frontend.scenarios import select_scenarios

pytestmark = needs_tilelang


def build(compound=True, ws=False):
    tvm, t = api()
    tx = t.Var('tx', 'int32')
    state = t.decl_buffer((1,), 'int32', name='state', scope='local')
    out = t.decl_buffer((64,), 'int32', name='out')
    unknown = t.BufferLoad(state, [0]) < 4
    condition = t.And(tx < 32, unknown) if compound else unknown
    branch = t.IfThenElse(condition, t.BufferStore(out, 1, [tx]), t.BufferStore(out, 2, [tx]))
    iv = t.IterVar(tvm.ir.Range(0,64), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    f = t.PrimFunc([out.data], t.AttrStmt(iv,'thread_extent',64,branch), buffer_map={out.data:out})
    m = analyze_s3(f)
    if ws:
        for n in m.nodes.values(): n.ws_scope = True
    return m


def test_opaque_residual_preserves_exact_conjunct_and_exclusive_branches():
    m = select_scenarios(build())
    assert [int(o.participants.value['count'].value) for o in stores(m)] == [32,32]
    evidence = next(iter(m.selections.values()))
    assert evidence['policy'] == 'ignore_unresolved_condition'
    assert len(evidence['terms']) == 1
    assert evidence['certainty'] == 'modeled'


def test_opaque_whole_condition_selects_first_branch_and_ws_is_unchanged():
    m = select_scenarios(build(False))
    assert len(stores(m)) == 1
    assert int(stores(m)[0].participants.value['count'].value) == 64
    ws = select_scenarios(build(False, True))
    assert not ws.selections
    assert all(o.participants.value['count'].state == 'unresolved' for o in stores(ws))


def test_residual_choice_after_numerical_factoring_is_not_overwritten():
    tvm,t=api()
    tx=t.Var('tx','int32')
    state=t.decl_buffer((1,),'int32',scope='local',name='state')
    data=t.decl_buffer((64,),'int32',name='data')
    out=t.decl_buffer((64,),'int32',name='out')
    body=t.IfThenElse(t.And(state[0]<tx,data[tx]>0),t.BufferStore(out,1,[tx]),None)
    iv=t.IterVar(tvm.ir.Range(0,64),tx,t.IterVar.ThreadIndex,'threadIdx.x')
    m=run(t.AttrStmt(iv,'thread_extent',64,body),(data,out))
    branch=next(n for n in m.nodes.values() if n.kind=='branch')
    choice=m.selections[branch.node_id]
    assert choice['policy']=='ignore_unresolved_condition'
    assert choice['prior_selection']['policy']=='modeled_conjuncts'
    assert not branch.attributes.get('model_predicate_ref')
    assert int(stores(m)[0].participants.value['count'].value)==64
    from tilesight_for_tilelang.frontend.assembly import build_draft
    from tilesight_for_tilelang.frontend.work import bind_work
    from tilesight_for_tilelang.frontend.dependency import analyze_dependencies
    draft=build_draft(analyze_dependencies(bind_work(m)))
    assert (branch.node_id,'ignore_unresolved_condition') in draft.assumptions
