"""Cap16 preserves unconditional CTA rendezvous without inventing generations."""
from types import SimpleNamespace
import pytest
from conftest import needs_tilelang
from tilesight_for_tilelang.frontend.contracts import Fact
from tilesight_for_tilelang.frontend.dependency.synchronization import compressed_cta_rendezvous


def fixture():
    event=SimpleNamespace(inner_iterations=({'actual_value':None},),participants=Fact.known(dict(
        activation=Fact.known(True),full_cta_when_active=True,exact_membership_when_active=True,joint_guards=())))
    op=SimpleNamespace(semantics=dict(opcode='tirx.tvm_storage_sync'),
                       operands=[SimpleNamespace(resolved_value=Fact.known('shared'))])
    return event,op


def test_known_full_cta_sync_is_eligible():
    assert compressed_cta_rendezvous(*fixture())


@pytest.mark.parametrize('change',['named','async','subset','unknown_activation','joint','not_compressed'])
def test_other_protocols_and_unknown_participants_are_not_eligible(change):
    event,op=fixture()
    if change=='named':op.operands.extend([SimpleNamespace(resolved_value=Fact.known(1))]*2)
    elif change=='async':op.semantics['opcode']='tl.wait_wgmma'
    elif change=='subset':event.participants.value['full_cta_when_active']=False
    elif change=='unknown_activation':event.participants.value['activation']=Fact.unresolved('runtime')
    elif change=='joint':event.participants.value['joint_guards']=(('unknown',True),)
    else:event.inner_iterations=()
    assert not compressed_cta_rendezvous(event,op)


@needs_tilelang
def test_inner_cta_sync_cap16_keeps_order_and_source_work():
    from test_frontend_s3 import api
    from test_frontend_s5 import bind
    from test_frontend_call_effects import intrin
    from tilesight_for_tilelang.frontend.dependency import analyze_dependencies
    from tilesight_for_tilelang.frontend.dependency.inner_loops import work_quantities
    tvm,t=api();tx,k,j=[t.Var(name,'int32') for name in ('tx','k','j')]
    iv=t.IterVar(tvm.ir.Range(0,128),tx,t.IterVar.ThreadIndex,'threadIdx.x')
    shared=t.decl_buffer((128,),'int32',scope='shared')
    sync=lambda:t.Evaluate(intrin(t,'int32','tirx.tvm_storage_sync',t.StringImm('shared')))
    inner=t.For(j,0,64,t.ForKind.SERIAL,t.SeqStmt([t.BufferStore(shared,1,[tx]),sync(),sync()]))
    main=t.For(k,0,2,t.ForKind.SERIAL,inner,annotations={'tl_pipelined_num_stages':2})
    source=bind(t.AttrStmt(iv,'thread_extent',128,main))
    result=analyze_dependencies(source)
    region=next(r for r in result.dependency_plan.regions.values() if r.kind=='pipeline')
    assert not region.requirements
    barriers=[e for e in region.events.values() if source.operations[e.operation_ref].semantics['opcode']=='tirx.tvm_storage_sync']
    assert len(barriers)==32 and all(e.completion=='synchronous' for e in barriers)
    assert 'inner_serial_cap16_rendezvous' in region.assumptions
    stores=[e for e in region.events.values() if source.operations[e.operation_ref].semantics['opcode']=='buffer_store']
    ref=stores[0].work_profile_refs[0]
    assert sum(float(work_quantities(source,e)[ref].value) for e in stores)==float(source.work_profiles[ref]['total'].value)
