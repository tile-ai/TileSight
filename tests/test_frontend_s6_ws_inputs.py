"""WS preparation consumes S1-S5 facts without changing their meaning."""
import pytest
from conftest import needs_tilelang
from test_frontend_s3 import api
from test_frontend_s5 import bind
from test_frontend_call_effects import intrin
from tilesight_for_tilelang.frontend.contracts import payload
from tilesight_for_tilelang.frontend.dependency import analyze_dependencies
from tilesight_for_tilelang.frontend.dependency.ws.contracts import validate_inputs
from tilesight_for_tilelang.frontend.pipeline import validate

pytestmark = needs_tilelang


@pytest.mark.parametrize('count,shift,expected',[(8192,0,True),(8192,4,False),(2,2,False),(0,0,False)])
def test_s1_confirms_periodic_slot_image_not_overlapping_hull(count,shift,expected):
    from test_frontend_s3 import analyze
    tvm,t=api();tx=t.Var('tx','int32');k=t.Var('k','int32');j=t.Var('j','int32')
    iv=t.IterVar(tvm.ir.Range(0,256),tx,t.IterVar.ThreadIndex,'threadIdx.x')
    bar=t.decl_buffer((8,),'uint64',name='bar',scope='shared.barrier')
    producer=t.For(k,0,count,t.ForKind.SERIAL,
        t.Evaluate(intrin(t,'handle','tirx.ptx_arrive_barrier',bar[k%4])))
    consumer=t.For(j,0,count,t.ForKind.SERIAL,
        t.Evaluate(intrin(t,'handle','tl.mbarrier_wait_parity',bar[j%4+shift],j//4%2)))
    m=analyze(t.AttrStmt(iv,'thread_extent',256,t.IfThenElse(tx<128,producer,consumer)))
    assert any('ws' in n.attributes for n in m.nodes.values())==expected


def fixture():
    tvm,t=api()
    tx=t.Var('tx','int32');iv=t.IterVar(tvm.ir.Range(0,256),tx,t.IterVar.ThreadIndex,'threadIdx.x')
    bar=t.decl_buffer((2,),'uint64',name='bar',scope='shared.barrier')
    out=t.decl_buffer((4,),'int32',name='out',scope='shared')
    k=t.Var('k','int32');j=t.Var('j','int32')
    arrive=lambda slot:t.Evaluate(intrin(t,'handle','tirx.ptx_arrive_barrier',bar[slot]))
    wait=lambda slot,phase:t.Evaluate(intrin(t,'handle','tl.mbarrier_wait_parity',bar[slot],phase))
    producer=t.For(k,0,4,t.ForKind.SERIAL,t.SeqStmt([t.BufferStore(out,k,[k]),arrive(k%2)]))
    consumer=t.For(j,1,3,t.ForKind.SERIAL,wait(j%2,j//2%2))
    # A public operation is part of the WS scope, not one copy per actor.
    body=t.SeqStmt([t.BufferStore(out,0,[0]),t.IfThenElse(tx<128,producer,consumer)])
    scope=t.AttrStmt(tvm.runtime.convert([128,128]),'kWarpSpecializationScope',0,body)
    m=bind(t.AttrStmt(iv,'thread_extent',256,t.SeqStmt([arrive(0),scope])))
    # A real S1 block attaches exactly this metadata. Use a scope owner here
    # to avoid constructing unrelated block-layout syntax in this unit test.
    storage=next((ref,s) for ref,s in m.storages.items() if s['name']=='bar')
    m.nodes[m.root_ref].attributes['barrier_initialization']=((storage[1]['symbol_ref'],(128,128)),)
    return m,storage[0]


def test_ws_contract_retains_source_axes_and_symbolic_slots_without_unrolling():
    m,bar=fixture();before=payload(m);result=analyze_dependencies(m)
    assert payload(m)==before
    p=next(iter(result.dependency_plan.preparations.values()))
    assert p.status=='prepared_not_solved' and not validate_inputs(m,p)
    assert not validate(result)
    assert len(p.loops)==2
    assert sorted((int(x['axis']['lower'].value),int(x['axis']['extent'].value)) for x in p.loops.values())==[(0,4),(1,3)]
    assert len([e for e in p.events.values() if m.operations[e.operation_ref].semantics['opcode']=='buffer_store'])==2
    assert {v['action'] for v in p.protocol_inputs}=={'arrive','wait'}
    assert all(v['resource']['storage_ref']==bar for v in p.protocol_inputs)
    assert all(type(v['resource']['offsets'][0]).__name__!='IntImm' for v in p.protocol_inputs)
    assert len(p.barrier_initializations)==1
    assert p.barrier_initializations[0]['threshold_by_slot']==(128,128)
    assert len(p.external_protocol_refs)==1
    # Unsolved WS remains a deliberate structural boundary, not a fake serial
    # pipeline with cross-actor launch edges.
    assert any(f['code']=='ws_deferred' for f in result.findings)
    assert result.dependency_plan.coverage['prepared_ws_events']==len(p.events)


def test_actor_streams_cover_public_and_private_events_once_with_contexts():
    m,_=fixture();p=next(iter(analyze_dependencies(m).dependency_plan.preparations.values()))
    refs=[ref for stream in p.actor_streams.values() for ref in stream['event_refs']]
    assert len(refs)==len(set(refs))==len(p.events)
    counts={int(e.participants.value['count'].value) for e in p.events.values()}
    assert counts=={128,256}
    for stream in p.actor_streams.values():
        ordinals=[p.event_placements[ref]['source_ordinal'] for ref in stream['event_refs']]
        assert ordinals==sorted(ordinals)
    for ref,e in p.events.items():
        op=m.operations[e.operation_ref]
        ctx=m.contexts[op.execution_context_ref]
        assert e.guards==ctx.effective_model_guards+ctx.local_guards
        assert e.participants is op.participants
        assert e.work_profile_refs==tuple(op.work['profile_refs'])


def test_input_audit_checks_references_not_missing_protocol_precision():
    m,_=fixture();p=next(iter(analyze_dependencies(m).dependency_plan.preparations.values()))
    p.protocol_inputs[0]['resource']['offsets']=()
    p.barrier_initializations=()
    assert not validate_inputs(m,p)
    # The future generation solver must ask for these facts when proving a
    # release. Preparation can still inventory events and address dependencies.
    first=next(iter(p.events))
    p.events[first].context_ref='missing'
    assert 'ws_context_reference_mismatch' in validate_inputs(m,p)
    p.structure['event_refs'] += (first,)
    assert 'ws_structure_event_inventory_mismatch' in validate_inputs(m,p)
    del p.event_placements[first]
    assert 'ws_placement_inventory_mismatch' in validate_inputs(m,p)


def test_ws_inventory_keeps_cp_async_submit_commit_wait_and_rendezvous_distinct():
    from test_frontend_call_effects import ptr
    tvm,t=api()
    src=t.decl_buffer((4,),'float32',name='src')
    dst=t.decl_buffer((4,),'float32',name='dst',scope='shared')
    calls=[intrin(t,'void','tl.ptx_cp_async',ptr(t,dst,2),ptr(t,src,1),4),
           intrin(t,'int32','tirx.ptx_commit_group'),
           intrin(t,'int32','tirx.ptx_wait_group',0),
           intrin(t,'int32','tirx.tvm_storage_sync','shared',3,128)]
    body=t.SeqStmt([t.Evaluate(c) for c in calls])
    m=bind(t.AttrStmt(tvm.runtime.convert([128,128]),'kWarpSpecializationScope',0,body),(src,))
    p=next(iter(analyze_dependencies(m).dependency_plan.preparations.values()))
    assert [(r['mechanism'],r['action']) for r in p.protocol_inputs]==[
        ('cp_async_group','submit'),('cp_async_group','commit'),('cp_async_group','wait'),
        ('named_barrier','rendezvous')]
    submit=p.protocol_inputs[0]
    assert len(submit['access_refs'])==2 and not submit['implicit_commit']
    assert len(p.protocol_inputs[-1]['parameters'])==3
    assert not validate_inputs(m,p)
