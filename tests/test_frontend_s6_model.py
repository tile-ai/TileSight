"""The S6 model is authoritative; source work is provenance only."""
import pytest
from conftest import needs_tilelang

pytestmark = needs_tilelang


def test_snapshot_preserves_native_geometry_identity_but_detaches_mutable_records():
    from test_frontend_s3 import api
    from tilesight_for_tilelang.frontend.contracts import Fact
    from tilesight_for_tilelang.frontend.dependency.model import snapshot
    _,t=api()
    k=t.Var('k','int32')
    original={'fact':Fact.known({'offsets':(k*16,), 'mutable':[1]}),'symbols':{'k':k}}
    copied=snapshot(original)
    assert copied is not original and copied['fact'] is not original['fact']
    assert copied['symbols']['k'].same_as(k)
    assert copied['fact'].value['offsets'][0].a.same_as(k)
    copied['fact'].value['mutable'].append(2)
    assert original['fact'].value['mutable']==[1]


def test_s7_does_not_read_source_operations_or_profiles_after_sealing():
    from test_frontend_s3 import api
    from test_frontend_s5 import bind
    from tilesight_for_tilelang.frontend.dependency import analyze_dependencies
    from tilesight_for_tilelang.frontend.assembly import build_draft
    _, t = api()
    k = t.Var('k', 'int32')
    out = t.decl_buffer((8,), 'int32', name='out')
    m = analyze_dependencies(bind(t.For(k, 0, 8, t.ForKind.SERIAL,
        t.BufferStore(out, k + 1, [k])), (out,)))
    before = build_draft(m).payload()
    class Forbidden(dict):
        def __getitem__(self, key):
            raise AssertionError('S7 read a source table')
        def get(self, *args):
            raise AssertionError('S7 read a source table')
        def values(self):
            raise AssertionError('S7 read a source table')
    m.operations, m.work_profiles = Forbidden(), Forbidden()
    assert build_draft(m).payload() == before


def test_s7_rejects_unsealed_model_without_source_fallback():
    from types import SimpleNamespace
    from tilesight_for_tilelang.frontend.dependency.contracts import DependencyPlan
    from tilesight_for_tilelang.frontend.assembly import build_draft
    with pytest.raises(ValueError, match='sealed S6 model'):
        build_draft(SimpleNamespace(dependency_plan=DependencyPlan()))


@pytest.mark.parametrize('first', [0, 1])
@pytest.mark.parametrize('selected_domain', [False, True])
@pytest.mark.parametrize('protocol', [False, True])
def test_task_activation_has_own_total_and_preserves_variable_inner_domain(first, selected_domain, protocol):
    from copy import copy
    from test_frontend_s3 import api
    from test_frontend_s5 import bind
    from test_frontend_call_effects import intrin
    from tilesight_for_tilelang.frontend.dependency.facts import Facts
    from tilesight_for_tilelang.frontend.dependency.ws.prepare import prepare
    from tilesight_for_tilelang.frontend.dependency.ws.model_work import project_profiles
    from tilesight_for_tilelang.frontend.work.integrate import number
    tvm, t = api()
    tx, task, k = [t.Var(n, 'int32') for n in ('tx', 'task', 'k')]
    out = t.decl_buffer((256,), 'int32', name='out')
    iv = t.IterVar(tvm.ir.Range(0,256),tx,t.IterVar.ThreadIndex,'threadIdx.x')
    n = t.Var('n','int32')
    stores = t.IfThenElse(task%2==0,t.BufferStore(out,11,[tx]),t.BufferStore(out,22,[tx]))
    if selected_domain:
        stores = t.IfThenElse(k<n,stores,None)
    inner_body = t.SeqStmt([stores,
        t.Evaluate(intrin(t,'int32','tirx.tvm_storage_sync','shared',3,256))]) if protocol else stores
    inner = t.For(k,0,n if selected_domain else task+1,t.ForKind.SERIAL,inner_body)
    body = t.For(task,0,4,t.ForKind.SERIAL,
        t.SeqStmt([t.Bind(n,t.if_then_else(task%2==0,task+1,2*task+4)),inner]) if selected_domain else inner)
    scope = t.AttrStmt(tvm.runtime.convert([128,128]),'kWarpSpecializationScope',0,body)
    m = bind(t.AttrStmt(iv,'thread_extent',256,scope),(out,))
    f = Facts(m)
    node = next(n for n in m.nodes.values() if n.ws_scope)
    p = prepare(f,node)
    if selected_domain and protocol:
        from tilesight_for_tilelang.frontend.dependency.ws.averaging import model
        average = model(f,p)
        assert average['status']=='ready'
        assert average['means'][0]['modeled_round_count']==5  # mean of the protocol's full task-dependent interval
    axis = next(s for s, v in m.symbol_objects.items() if v.same_as(task))
    spec = dict(task_bindings={axis:first})
    view = copy(m)
    project_profiles(f,p,spec,view)
    rows = [r for r in m.work_profiles.values() if r['quantity']['metric']=='write_bytes']
    assert len(rows)==2
    assert sorted(number(r['total'].value) for r in rows)==[4*256*4,(16 if selected_domain else 6)*256*4]
    changed = [view.work_profiles[r['profile_id']] for r in rows]
    expected = 20 if selected_domain and protocol else 28 if selected_domain and first else 10
    assert sorted(number(r['total'].value) for r in changed)==[0,expected*256*4]
    assert all(a is not b and b['model_profile_ref'] != a['profile_id'] for a,b in zip(rows,changed))
    if not selected_domain:
        assert all(a['domains'] == b['domains'] for a,b in zip(rows,changed))
    assert spec['model_decisions'] and all(d['selected_polarity']==(first==0) for d in spec['model_decisions'])


def test_protocol_slice_follows_guarded_value_used_after_branch_and_preserves_scope():
    from types import SimpleNamespace as NS
    from tilesight_for_tilelang.frontend.dependency.ws.model_work import protocol_slice
    # Equal expression spellings in independent scopes have distinct refs.
    ctx = NS(lexical_env={'slot':'merged'}, effective_model_guards=(), local_guards=(), axes=())
    def expr(opcode, children=(), symbol=None):
        return NS(opcode=opcode,children=children,symbol_ref=symbol)
    m = NS(expressions={'g1':expr('EQ'),'g2':expr('EQ'), 'slot_read':expr('Var',symbol='slot')},
        expression_contexts={'slot_read':'after'},contexts={'after':ctx},nodes={},
        definitions={'merged':NS(kind='guarded_merge',symbol_ref='slot',rhs_ref=None,input_refs=(),
            alternatives=(((('g1',True),),'left'),((('g1',False),),'right')),context_ref='after'),
            'left':NS(kind='guarded_merge',symbol_ref='slot',rhs_ref=None,input_refs=(),alternatives=(),context_ref='after'),
            'right':NS(kind='guarded_merge',symbol_ref='slot',rhs_ref=None,input_refs=(),alternatives=(),context_ref='after')},
        operations={'wait':NS(execution_context_ref='after',
            operands=[NS(expr_ref='slot_read',role='resource',definition_refs=('merged',))])})
    p = NS(events={'wait':NS(event_id='wait',operation_ref='wait')},
           protocol_inputs=[{'event_ref':'wait'}])
    protected = protocol_slice(m,p)
    assert 'g1' in protected and 'g2' not in protected


@pytest.mark.parametrize('first', [0,1])
def test_quantity_input_slots_rebind_selected_size_without_recounting_threads(first):
    from copy import copy
    from test_frontend_s3 import api
    from test_frontend_s5 import bind
    from tilesight_for_tilelang.frontend.dependency.facts import Facts
    from tilesight_for_tilelang.frontend.dependency.ws.prepare import prepare
    from tilesight_for_tilelang.frontend.dependency.ws.model_work import project_profiles
    from tilesight_for_tilelang.frontend.work.integrate import number
    tvm,t=api()
    tx,task,n=[t.Var(x,'int32') for x in ('tx','task','n')]
    src=t.decl_buffer((128,),'float32',name='src')
    dst=t.decl_buffer((128,),'float32',name='dst',scope='shared')
    a=t.call_intrin('handle',tvm.ir.Op.get('tl.tileop.region'),src[0],1,n)
    b=t.call_intrin('handle',tvm.ir.Op.get('tl.tileop.region'),dst[0],2,n)
    body=t.For(task,0,4,t.ForKind.SERIAL,t.SeqStmt([
        t.Bind(n,t.if_then_else(task%2==0,task+1,2*task+4)),
        t.Evaluate(t.call_intrin('handle',tvm.ir.Op.get('tl.tileop.copy'),a,b))]))
    scope=t.AttrStmt(tvm.runtime.convert([128,128]),'kWarpSpecializationScope',0,body)
    iv=t.IterVar(tvm.ir.Range(0,256),tx,t.IterVar.ThreadIndex,'threadIdx.x')
    m=bind(t.AttrStmt(iv,'thread_extent',256,scope),(src,))
    f=Facts(m);p=prepare(f,next(n for n in m.nodes.values() if n.ws_scope))
    axis=next(s for s,v in m.symbol_objects.items() if v.same_as(task))
    view=copy(m);spec=dict(task_bindings={axis:first})
    project_profiles(f,p,spec,view)
    rows=[r for r in m.work_profiles.values() if r['quantity']['metric'] in ('read_bytes','write_bytes')]
    assert len(rows)==2 and all(number(r['total'].value)==80 for r in rows)
    selected=[view.work_profiles[r['profile_id']] for r in rows]
    assert all(not r['unresolved_fields'] for r in selected)
    assert all(number(r['total'].value)==(40 if first==0 else 112) for r in selected)


def test_absorbed_path_predicate_cannot_simplify_averaged_amount():
    from copy import copy
    from test_frontend_s3 import api
    from test_frontend_s5 import bind
    from tilesight_for_tilelang.frontend.dependency.facts import Facts
    from tilesight_for_tilelang.frontend.dependency.ws.prepare import prepare
    from tilesight_for_tilelang.frontend.dependency.ws.model_work import project_profiles
    from tilesight_for_tilelang.frontend.work.integrate import number
    tvm,t=api()
    tx,task=[t.Var(x,'int32') for x in ('tx','task')]
    src=t.decl_buffer((128,),'float32',name='src')
    dst=t.decl_buffer((128,),'float32',name='dst',scope='shared')
    a=t.call_intrin('handle',tvm.ir.Op.get('tl.tileop.region'),src[0],1,t.min(task,2))
    b=t.call_intrin('handle',tvm.ir.Op.get('tl.tileop.region'),dst[0],2,t.min(task,2))
    body=t.For(task,0,4,t.ForKind.SERIAL,t.IfThenElse(task<2,
        t.Evaluate(t.call_intrin('handle',tvm.ir.Op.get('tl.tileop.copy'),a,b)),None))
    scope=t.AttrStmt(tvm.runtime.convert([128,128]),'kWarpSpecializationScope',0,body)
    iv=t.IterVar(tvm.ir.Range(0,256),tx,t.IterVar.ThreadIndex,'threadIdx.x')
    m=bind(t.AttrStmt(iv,'thread_extent',256,scope),(src,))
    f=Facts(m);p=prepare(f,next(n for n in m.nodes.values() if n.ws_scope))
    axis=next(s for s,v in m.symbol_objects.items() if v.same_as(task))
    view=copy(m);spec=dict(task_bindings={axis:0})
    project_profiles(f,p,spec,view)
    rows=[r for r in m.work_profiles.values() if r['quantity']['metric'] in ('read_bytes','write_bytes')]
    assert len(rows)==2 and all(number(r['total'].value)==4 for r in rows)
    assert all(number(view.work_profiles[r['profile_id']]['total'].value)==20 for r in rows)


def test_protocol_selection_survives_two_memory_definitions():
    from test_frontend_s3 import api
    from test_frontend_s5 import bind
    from test_frontend_call_effects import intrin
    from tilesight_for_tilelang.frontend.dependency.facts import Facts
    from tilesight_for_tilelang.frontend.dependency.ws.prepare import prepare
    from tilesight_for_tilelang.frontend.dependency.ws.model_work import decisions_for
    tvm,t=api()
    tx,task=[t.Var(x,'int32') for x in ('tx','task')]
    phase=t.decl_buffer((1,),'int32',name='phase',scope='local')
    slot=t.decl_buffer((1,),'int32',name='slot',scope='local')
    barrier=t.decl_buffer((2,),'uint64',name='barrier',scope='shared.barrier')
    body=t.For(task,0,4,t.ForKind.SERIAL,t.SeqStmt([
        t.IfThenElse(task%2==0,t.BufferStore(phase,0,[0]),t.BufferStore(phase,1,[0])),
        t.BufferStore(slot,phase[0],[0]),
        t.Evaluate(intrin(t,'handle','tl.mbarrier_wait_parity',barrier[slot[0]],0))]))
    scope=t.AttrStmt(tvm.runtime.convert([128,128]),'kWarpSpecializationScope',0,body)
    iv=t.IterVar(tvm.ir.Range(0,256),tx,t.IterVar.ThreadIndex,'threadIdx.x')
    m=bind(t.AttrStmt(iv,'thread_extent',256,scope))
    f=Facts(m);p=prepare(f,next(n for n in m.nodes.values() if n.ws_scope))
    axis=next(s for s,v in m.symbol_objects.items() if v.same_as(task))
    decisions=decisions_for(f,p,{axis:0})
    assert decisions and all(d['role']=='protocol_activation' for d in decisions)


def test_protocol_execution_domain_protects_path_derived_loop_extent():
    from test_frontend_s3 import api
    from test_frontend_s5 import bind
    from test_frontend_call_effects import intrin
    from tilesight_for_tilelang.frontend.dependency.facts import Facts
    from tilesight_for_tilelang.frontend.dependency.ws.prepare import prepare
    from tilesight_for_tilelang.frontend.dependency.ws.model_work import decisions_for
    tvm,t=api()
    tx,task,n,k=[t.Var(x,'int32') for x in ('tx','task','n','k')]
    barrier=t.decl_buffer((1,),'uint64',name='barrier',scope='shared.barrier')
    body=t.For(task,0,4,t.ForKind.SERIAL,t.SeqStmt([
        t.Bind(n,t.if_then_else(task%2==0,task+1,2*task+4)),
        t.For(k,0,n,t.ForKind.SERIAL,
            t.Evaluate(intrin(t,'handle','tl.mbarrier_wait_parity',barrier[0],0)))]))
    scope=t.AttrStmt(tvm.runtime.convert([128,128]),'kWarpSpecializationScope',0,body)
    iv=t.IterVar(tvm.ir.Range(0,256),tx,t.IterVar.ThreadIndex,'threadIdx.x')
    m=bind(t.AttrStmt(iv,'thread_extent',256,scope))
    f=Facts(m);p=prepare(f,next(n for n in m.nodes.values() if n.ws_scope))
    axis=next(s for s,v in m.symbol_objects.items() if v.same_as(task))
    decisions=decisions_for(f,p,{axis:0})
    assert decisions and all(d['role']=='protocol_activation' for d in decisions)
