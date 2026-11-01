"""Protocol traces: source work, deferred completion, prefix and event granularity."""
from dataclasses import replace
from types import SimpleNamespace
import pytest
from conftest import needs_tilelang
from test_ws_protocol_solver import Fixture, replace_namespace

pytestmark = needs_tilelang


def analyze(scope):
    from tilesight_for_tilelang.semantics.scheduling_plan.ws_dependency.analysis import analyze_ws_scope
    return analyze_ws_scope(scope)


def test_noinc_covers_committed_and_uncommitted_writes_without_blocking_issue():
    from tilesight_for_tilelang.semantics.contracts import AccessDescription
    f = Fixture(); k = f.t.Var('k','int32')
    buffer = f.t.decl_buffer((16,), 'float32', scope='shared')
    nodes = [f.op('copy1','test.copy','p',(0,128)),
        f.op('commit1','tirx.ptx_commit_group','p',(0,128)),
        f.op('copy2','test.copy','p',(0,128)),
        f.op('commit2','tirx.ptx_commit_group','p',(0,128)),
        f.op('copy3','test.copy','p',(0,128)),
        f.op('arrive','tirx.ptx_cp_async_barrier_noinc','p',(0,128),slot=k%2),
        f.op('after','test.scalar','p',(0,128))]
    for i in (0,2,4):
        access = AccessDescription('dst','write','point',buffer,'shared','shared',(k%2,),(1,))
        f.operations[i] = replace(f.operations[i],site=replace_namespace(f.operations[i].site, accesses=(access,)))
    p = f.loop('p','p',k,0,8,nodes)
    c = f.loop('c','c',k,0,8,[f.op('wait','tl.mbarrier_wait_parity','c',(128,256),slot=k%2,phase=(k//2)%2)])
    plan = analyze(f.scope([p,c],[('bar',(128,128))]))
    assert not plan.diagnostics
    assert len(plan.flips)==2
    arrivals = [a for a in plan.protocol_actions if a.kind=='async_arrival']
    assert arrivals and all(a.weight==128 for a in arrivals)
    assert {r.source for r in plan.protocol_relations if r.target=='arrive' and r.source!=r.target} == {'copy1','copy2','copy3'}
    edge = next(e.edge for e in plan.relations if e.edge.source=='arrive' and e.edge.target=='after')
    assert edge.source_event=='start'
    assert not any(r.source.startswith('commit') for r in plan.protocol_relations)
    assert len(plan.assumptions)>=3  # Stores retain their class; completion coverage is explicit.


def test_noinc_empty_group_still_contributes_threads():
    f=Fixture()
    a=f.op('arrive','tl.ptx_cp_async_barrier_noinc','p',(0,128),slot=0)
    b=f.op('wait','tl.mbarrier_wait_parity','c',(128,256),slot=0,phase=0)
    plan=analyze(f.scope([a,b],[('bar',(128,))]))
    assert not plan.diagnostics
    assert len(plan.flips)==1
    assert not plan.assumptions


def test_incoming_tma_is_one_external_transaction_and_first_wait_dependency():
    from tilesight_for_tilelang.semantics.scheduling_plan.ws.contracts import ProtocolScalar
    f=Fixture(); k=f.t.Var('k','int32')
    f.op('prefix','tl.tileop.tma_copy',None,(0,256),slot=0)
    prefix=f.operations.pop(); protocol=f.protocols.pop()
    protocol=replace(protocol, scalars=protocol.scalars+(
        ProtocolScalar(('annotation/emit_arrive',),1,1,'constant'),),
        election=(256,(0,)),arrival_rule='descriptor_bulk_noncontiguous_global')
    wait=f.op('wait','tl.mbarrier_wait_parity','c',(128,256),slot=0,phase=0)
    f.operations[-1]=replace(f.operations[-1],predicates=((f.t.EQ(k,0),True,(),'coordinate'),))
    scope=f.scope([f.loop('c','c',k,0,8,[wait])],[('bar',(1,))])
    plan=analyze(replace(scope,incoming_operations=(prefix,),incoming_protocol_inputs=(protocol,)))
    assert not plan.diagnostics
    assert len([a for a in plan.protocol_actions if a.kind=='transaction'])==1
    arrival,=[a for a in plan.protocol_actions if a.kind=='arrival']
    assert arrival.weight==1 and arrival.occurrence.loop is None
    endpoint=next(e for e in plan.endpoints if e.endpoint_id=='prefix')
    assert endpoint.work_ownership=='external_reference'
    assert len(scope.operations)==1  # Prefix does not become WS-owned work.
    r,=[r for r in plan.protocol_relations if r.reason=='barrier_wait_completion']
    assert r.target_coordinates.first==0 and r.target_coordinates.count==1


def test_incoming_loop_boundary_is_not_fabricated_as_once():
    f=Fixture();scope=f.scope([])
    plan=analyze(replace(scope,incoming_boundaries=('external-loop',)))
    assert ('external-loop','incoming_protocol_boundary_state_pending') in plan.diagnostics
    assert not plan.flips


def test_bitwise_phase_is_simplified_under_symbolic_rounds():
    f=Fixture(); k=f.t.Var('k','int32')
    a=f.loop('p','p',k,0,8,[f.op('arrive','tl.ptx_arrive_barrier','p',(0,128),slot=0)])
    b=f.loop('c','c',k,0,8,[f.op('wait','tl.mbarrier_wait_parity','c',(128,256),slot=0,
                                 phase=f.t.bitwise_and(k,1))])
    plan=analyze(f.scope([a,b],[('bar',(128,))]))
    assert not plan.diagnostics
    assert sum(r.target_coordinates.count for r in plan.protocol_relations
               if r.reason=='barrier_wait_completion')==8


def test_subwarp_scalar_does_not_split_wgmma_compute_or_warp_wait():
    f=Fixture()
    nodes=[f.op('leader','test.scalar','a',(128,129)),
           f.op('gemm','tl.tileop.wgmma_gemm','a',(128,256),depth=-1,commit=True),
           f.op('wait','tl.wait_wgmma','a',(128,256),depth=0),
           f.op('after','test.scalar','a',(128,129))]
    plan=analyze(f.scope(nodes))
    assert not plan.diagnostics
    compute=[e for e in plan.events if e.endpoint_ref=='gemm']
    waits=[e for e in plan.events if e.endpoint_ref=='wait']
    assert len(compute)==1 and compute[0].participants.box.bounds==((128,256),)
    assert [e.participants.box.bounds for e in waits]==[((i,i+32),) for i in range(128,256,32)]
    assert {r.target for r in plan.protocol_relations if r.reason=='WGMMA_group_retirement'}=={e.event_id for e in waits}
    launch=next(r.edge for r in plan.relations if r.edge.source=='leader' and r.edge.target=='gemm')
    assert launch.source_event=='start'


def test_warp_wait_inherits_implicit_warpgroup_retirement_state():
    f=Fixture(); k=f.t.Var('k','int32')
    leader=f.op('leader','test.scalar','a',(0,1))
    body=f.loop('loop','a',k,0,16,[f.op('gemm','tl.tileop.wgmma_gemm','a',(0,128),depth=0,commit=True)])
    wait=f.op('wait','tl.wait_wgmma','a',(0,128),depth=0)
    plan=analyze(f.scope([leader,body,wait]))
    assert not plan.diagnostics
    assert not any(r.reason=='WGMMA_group_retirement' and r.target.startswith('wait') for r in plan.protocol_relations)
    assert all(r.source_event=='done' for r in plan.protocol_relations if r.reason=='role_issue_next_round' and r.source=='gemm')


@pytest.mark.parametrize('start,extent,scope,expected',[(0,128,128,(0,)),(128,128,128,(4,)),(0,128,32,(0,1,2,3))])
def test_tma_election_uses_physical_warps_and_noncontiguous_global_geometry(start,extent,scope,expected):
    from tilesight_for_tilelang.semantics.scheduling_plan.ws.tma_facts import prepare_tma_facts
    from tilesight_for_tilelang.semantics.contracts import AccessDescription
    f=Fixture(); f.op('copy','tl.tileop.tma_copy','p',(start,start+extent))
    buffer=f.t.decl_buffer((128,1024),'float16')
    access=AccessDescription('src','read','tile_region',buffer,'A','A',(0,0),(128,64))
    shared=f.t.decl_buffer((128,64),'float16',scope='shared')
    dst=AccessDescription('dst','write','tile_region',shared,'S','S',(0,0),(128,64))
    op=f.operations[0]
    op=replace(op,site=replace_namespace(op.site,accesses=(access,dst),expression=SimpleNamespace(annotations={'leader_scope_threads':scope})))
    election,rule=prepare_tma_facts(op)
    assert election==(scope,expected)
    assert rule=='descriptor_bulk_noncontiguous_global'
    contiguous=replace(access,extents=(128,1024))
    op=replace(op,site=replace_namespace(op.site,accesses=(contiguous,dst)))
    assert prepare_tma_facts(op)[1]=='bulk_variant_unresolved'
    tx=f.t.Var('tx','int32');j=f.t.Var('j','int32')
    op=replace(op,site=replace_namespace(op.site,expression=SimpleNamespace(annotations={})),
        context=SimpleNamespace(context=SimpleNamespace(axes=(SimpleNamespace(variable=tx,physical_tag='threadIdx.x'),))),
        predicates=((tx<((j+1)*128),True,(),'participant'),))
    assert prepare_tma_facts(op)[1]=='election_scope_requires_unspecialized_context'
    op=replace(op,predicates=((tx%128<32,True,(),'participant'),))
    assert prepare_tma_facts(op)[1]=='election_scope_requires_unspecialized_context'
