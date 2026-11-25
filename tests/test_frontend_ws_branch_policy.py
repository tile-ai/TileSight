import pytest
from conftest import needs_tilelang
from test_frontend_s3 import api, stores
from tilesight_for_tilelang.frontend import analyze_s3
from tilesight_for_tilelang.frontend.scenarios import select_scenarios
from tilesight_for_tilelang.frontend.work import bind_work

pytestmark = needs_tilelang


def select(body, buffers=()):
    _, t = api()
    source = analyze_s3(t.PrimFunc([b.data for b in buffers], body,
                                 buffer_map={b.data:b for b in buffers}))
    for node in source.nodes.values():
        node.ws_scope = True
    return select_scenarios(source)


def test_ws_numerical_first_branch_keeps_actor_and_logical_domain():
    tvm, t = api()
    tx, i = t.Var('tx','int32'), t.Var('i','int32')
    x, y = t.decl_buffer((8,), 'float32'), t.decl_buffer((8,), 'float32')
    branch = t.IfThenElse(x[i] == 0, t.BufferStore(y, 0.0, [i]), t.BufferStore(y, 1.0/x[i], [i]))
    body = t.IfThenElse(tx >= 32, t.For(i,0,8,t.ForKind.PARALLEL,branch), None)
    iv = t.IterVar(tvm.ir.Range(0,64),tx,t.IterVar.ThreadIndex,'threadIdx.x')
    m = select(t.AttrStmt(iv,'thread_extent',64,body),(x,y))
    assert len(stores(m)) == 1
    assert int(stores(m)[0].participants.value['count'].value) == 32
    stats = m.scenarios['scenario:0']['ws_branch_policies']
    assert stats['counts']['modeled_first'] == 1
    assert stats['counts']['preserve_participants'] == 1
    work = bind_work(m)
    from tilesight_for_tilelang.frontend.pipeline import validate
    assert not validate(m)
    profiles = [p for p in work.work_profiles.values() if p['quantity']['metric']=='write_bytes']
    assert len(profiles) == 1 and not profiles[0]['unresolved_fields']
    assert int(profiles[0]['total'].value) == 8*4


def test_ws_mixed_boolean_factors_preserve_thread_and_logical_filters():
    tvm,t=api();tx,i=t.Var('tx','int32'),t.Var('i','int32')
    x,y=t.decl_buffer((8,),'float32'),t.decl_buffer((8,),'float32')
    cond=t.And(tx<32,t.And(i<4,x[i]>0))
    body=t.For(i,0,8,t.ForKind.PARALLEL,t.IfThenElse(cond,t.BufferStore(y,1.0,[i]),None))
    iv=t.IterVar(tvm.ir.Range(0,64),tx,t.IterVar.ThreadIndex,'threadIdx.x')
    m=select(t.AttrStmt(iv,'thread_extent',64,body),(x,y))
    n=next(n for n in m.nodes.values() if n.kind=='branch')
    assert n.selected_edge is None and n.attributes.get('model_predicate_ref')
    assert n.attributes['ws_branch_policy']['policy']=='modeled_conjuncts'
    model=m.expressions[n.attributes['model_predicate_ref']].raw
    assert 'tx' in str(model) and 'i' in str(model) and 'buffer' not in str(model)
    assert all(t['selection_bindings']=={} for t in n.attributes['modeled_condition_terms'])


def test_ws_data_branch_controlling_later_slot_is_preserved():
    from test_frontend_call_effects import intrin
    _,t=api()
    x=t.decl_buffer((1,),'float32');slot=t.decl_buffer((1,),'int32',scope='local')
    bar=t.decl_buffer((2,),'uint64',scope='shared.barrier')
    body=t.SeqStmt([t.IfThenElse(x[0]>0,t.BufferStore(slot,0,[0]),t.BufferStore(slot,1,[0])),
        t.Evaluate(intrin(t,'handle','tl.mbarrier_wait_parity',bar[slot[0]],0))])
    m=select(body,(x,))
    n=next(n for n in m.nodes.values() if n.kind=='branch')
    assert n.selected_edge is None
    assert n.attributes['ws_branch_policy']['policy']=='preserve_protocol'
    assert n.attributes['ws_branch_policy']['reason']=='value_used_by_address_or_loop_or_protocol'


def test_ws_data_branch_enclosing_arrive_is_preserved():
    from test_frontend_call_effects import intrin
    _,t=api();x=t.decl_buffer((1,),'float32');bar=t.decl_buffer((1,),'uint64',scope='shared.barrier')
    m=select(t.IfThenElse(x[0]>0,t.Evaluate(intrin(t,'handle','tirx.ptx_arrive_barrier',bar[0])),None),(x,))
    n=next(n for n in m.nodes.values() if n.kind=='branch')
    assert n.selected_edge is None
    assert n.attributes['ws_branch_policy']['reason']=='controls_protocol_operation'
    assert n.attributes['ws_branch_policy']['consumer_refs']


def test_ws_boundary_condition_has_no_representative_round():
    _,t=api();k=t.Var('k','int32');a=t.decl_buffer((8,),'float32')
    m=select(t.For(k,0,8,t.ForKind.SERIAL,t.IfThenElse(k>0,t.BufferStore(a,1.0,[k]),None)),(a,))
    n=next(n for n in m.nodes.values() if n.kind=='branch')
    assert n.selected_edge is None and not m.selections
    assert n.attributes['ws_branch_policy']['policy']=='preserve_periodic'


def test_validator_still_rejects_ws_representative_rounds():
    from tilesight_for_tilelang.frontend.pipeline import validate
    _,t=api();x=t.decl_buffer((1,),'float32');y=t.decl_buffer((1,),'float32')
    m=select(t.IfThenElse(x[0]>0,t.BufferStore(y,1.0,[0]),None),(x,y))
    n=next(n for n in m.nodes.values() if n.kind=='branch')
    m.selections[n.node_id]['policy']='representative_round'
    assert (n.node_id,'ws_representative_branch_selected') in validate(m)


def test_deferred_ws_operand_binding_preserves_selection_and_final_facts():
    from tilesight_for_tilelang.frontend.scenarios import ScenarioBuilder
    from tilesight_for_tilelang.frontend.pipeline import validate
    from test_frontend_call_effects import intrin
    tvm, t = api()
    tx = t.Var('tx', 'int32')
    x, y = t.decl_buffer((1,), 'float32'), t.decl_buffer((1,), 'float32')
    slot = t.decl_buffer((1,), 'int32', scope='local')
    bar = t.decl_buffer((2,), 'uint64', scope='shared.barrier')
    body = t.IfThenElse(tx < 128, t.SeqStmt([
        t.IfThenElse(x[0] > 0, t.BufferStore(slot, 0, [0]), t.BufferStore(slot, 1, [0])),
        t.Evaluate(intrin(t, 'handle', 'tl.mbarrier_wait_parity', bar[slot[0]], 0)),
        t.IfThenElse(x[0] == 0, t.BufferStore(y, 0.0, [0]), t.BufferStore(y, 1.0 / x[0], [0]))]), None)
    iv = t.IterVar(tvm.ir.Range(0, 256), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    source = analyze_s3(t.PrimFunc([x.data, y.data], t.AttrStmt(iv, 'thread_extent', 256, body),
                                 buffer_map={x.data:x, y.data:y}))
    for n in source.nodes.values():
        n.ws_scope = True
    m = ScenarioBuilder(source).run()
    branches = [n for n in m.nodes.values() if n.kind == 'branch']
    protected = branches[1]
    assert protected.selected_edge is None
    assert branches[-1].selected_edge == 'then'
    assert not validate(m)
    for op in m.operations.values():
        if op.active:
            ctx = m.contexts[op.execution_context_ref]
            assert ctx.revision == m.model_revision
            assert op.participants.value['derived_from_context_revision'] == m.model_revision
            assert all(p.resolved_value.state != 'unvisited' for p in op.operands)
