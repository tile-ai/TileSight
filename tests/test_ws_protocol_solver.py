"""Native algebra tests against small explicit protocol traces."""
from types import SimpleNamespace
from dataclasses import replace
import pytest
from conftest import needs_tilelang

pytestmark=needs_tilelang


class Fixture:
    def __init__(self):
        from tilelang import tvm
        self.t=tvm.tirx
        self.operations=[];self.protocols=[];self.loops=[]

    def op(self,name,call,role,bounds,loop=None,slot=None,phase=None,barrier='bar',depth=None,commit=False):
        from tilesight_for_tilelang.semantics.scheduling_plan.ws.contracts import PreparedOperation,PreparedNode,ProtocolInput,ProtocolScalar,BarrierAddress
        from tilesight_for_tilelang.semantics.participant_domains import ParticipantDomain
        from tilesight_for_tilelang.semantics.dependency_pass.geometry import Box
        def scalar(path,value):return ProtocolScalar(path,value,self.t.IntImm('int32',value) if isinstance(value,int) else value,'symbolic')
        values=[];addresses=[]
        if slot is not None:
            index=scalar(('arg:0','index:0'),slot)
            values.append(index)
            addresses.append((('arg:0',),BarrierAddress(barrier,barrier,(index,),(),0,(3,))))
        if phase is not None:values.append(scalar(('arg:1',),phase))
        if depth is not None:values.append(scalar(('arg:15',) if commit else ('arg:0',),depth))
        site=SimpleNamespace(expression_path=('value',),name=call,kind='call',accesses=())
        context=SimpleNamespace(context=SimpleNamespace(axes=()))
        domain=ParticipantDomain(('threadIdx.x',),Box((bounds,)),True,False)
        self.operations.append(PreparedOperation(name,name,'node:'+name,role,'active',(),(1,1),domain,None,site,context))
        if not call.startswith('test.'):
            self.protocols.append(ProtocolInput(name,call,'active',tuple(values),tuple(addresses),implicit_commits=int(commit)))
        return PreparedNode('node:'+name,'operation',(),operations=(name,),role_ref=role)

    def loop(self,ref,role,k,minimum,count,children):
        from tilesight_for_tilelang.semantics.scheduling_plan.ws.contracts import RoleLoop,PreparedNode
        self.loops.append(RoleLoop(ref,role,(),SimpleNamespace(variable=k),k-minimum,k,
                                  effective_minimum=minimum,effective_extent=count))
        return PreparedNode('node:'+ref,'role_loop',(),tuple((str(i),n) for i,n in enumerate(children)),role_ref=role,loop_ref=ref)

    def scope(self,nodes,thresholds=()):
        from tilesight_for_tilelang.semantics.scheduling_plan.ws.contracts import WSPreparedScope,PreparedNode,BarrierDeclaration
        root=PreparedNode('root','sequence',(),tuple((str(i),n) for i,n in enumerate(nodes)))
        return WSPreparedScope('scope','source','boundary',root,(),tuple(self.loops),tuple(self.operations),(),(),
            barrier_declarations=tuple(BarrierDeclaration(b,b,b,(),tuple(v)) for b,v in thresholds),protocol_inputs=tuple(self.protocols))


def test_ready_and_two_consumer_free_use_different_round_maps():
    from tilesight_for_tilelang.semantics.scheduling_plan.ws_dependency.analysis import analyze_ws_scope
    f=Fixture();k=f.t.Var('k','int32');j=f.t.Var('j','int32');h=f.t.Var('h','int32')
    p=f.loop('producer','p',k,0,8,[
        f.op('wait-free','tl.mbarrier_wait_parity','p',(256,288),slot=k%2,phase=(k//2+1)%2),
        f.op('copy','tl.tileop.tma_copy','p',(256,288),slot=k%2,barrier='ready'),
        f.op('publish','tl.ptx_arrive_barrier','p',(256,288),slot=k%2,barrier='ready')])
    roles=[]
    for role,var,bounds in [('a',j,(0,128)),('b',h,(128,256))]:
        roles.append(f.loop(role,role,var,0,8,[
            f.op(role+'wait','tl.mbarrier_wait_parity',role,bounds,slot=var%2,phase=(var//2)%2,barrier='ready'),
            f.op(role+'free','tl.ptx_arrive_barrier',role,bounds,slot=var%2)]))
    plan=analyze_ws_scope(f.scope([p,*roles],[('bar',(256,256)),('ready',(32,32))]))
    assert not plan.diagnostics
    assert len(plan.flips)==4 and len(plan.initial_satisfactions)==2
    free={x.event_id for x in plan.flips if x.storage_ref=='bar'}
    assert {r.source for r in plan.protocol_relations if r.target in free}=={'afree','bfree'}
    assert all(r.source_coordinates.first*2+int(next(x for x in plan.flips if x.event_id==r.source).slot[0])+2==r.target_coordinates.first
               for r in plan.protocol_relations if r.source in free)
    assert all(a.weight==128 for a in plan.protocol_actions if a.kind=='arrival' and a.key[0]=='bar')


def test_protocol_occurrence_consumes_projected_participants_not_source_thread_predicate():
    from tilesight_for_tilelang.semantics.scheduling_plan.ws_dependency.analysis import analyze_ws_scope
    f=Fixture();k=f.t.Var('k','int32');tx=f.t.Var('tx','int32')
    node=f.op('arrive','tl.ptx_cp_async_barrier_noinc','p',(0,128),slot=k%2)
    f.operations[0]=replace(f.operations[0],predicates=((tx<128,True,(),'participant'),))
    plan=analyze_ws_scope(f.scope([f.loop('loop','p',k,0,8,[node])],[('bar',(128,128))]))
    assert not plan.diagnostics
    actions=[a for a in plan.protocol_actions if a.kind=='async_arrival']
    assert {a.key[1] for a in actions}=={(0,),(1,)}
    assert sum(a.occurrence.coordinates.count for a in actions)==8


def test_wait_one_retires_QK_and_wait_zero_retires_PV():
    from tilesight_for_tilelang.semantics.scheduling_plan.ws_dependency.analysis import analyze_ws_scope
    f=Fixture();k=f.t.Var('k','int32')
    body=[f.op('qk','tl.tileop.wgmma_gemm','a',(0,128),depth=-1,commit=True),
          f.op('pv','tl.tileop.wgmma_gemm','a',(0,128),depth=-1,commit=True),
          f.op('wait1','tl.wait_wgmma','a',(0,128),depth=1),
          f.op('wait0','tl.wait_wgmma','a',(0,128),depth=0)]
    plan=analyze_ws_scope(f.scope([f.loop('loop','a',k,0,64,body)]))
    assert not plan.diagnostics
    retiring=[r for r in plan.protocol_relations if r.reason=='WGMMA_group_retirement']
    assert {(r.source,r.target) for r in retiring}=={('qk','wait1'),('pv','wait0')}
    assert all(r.source_coordinates==r.target_coordinates for r in retiring)
    assert sum(r.source_coordinates.count for r in retiring)==128


def test_missing_contributor_and_bad_phase_remain_local_findings():
    from tilesight_for_tilelang.semantics.scheduling_plan.ws_dependency.analysis import analyze_ws_scope
    f=Fixture();k=f.t.Var('k','int32')
    a=f.loop('a','a',k,0,4,[f.op('arrive','tl.ptx_arrive_barrier','a',(0,128),slot=0)])
    b=f.loop('b','b',k,0,4,[f.op('wait','tl.mbarrier_wait_parity','b',(128,256),slot=0,phase=0)])
    plan=analyze_ws_scope(f.scope([a,b],[('bar',(128,))]))
    assert any(code=='barrier_wait_phase_disagrees_with_generation' for _,code in plan.diagnostics)
    plan=analyze_ws_scope(f.scope([a,b],[('bar',(256,))]))
    assert any(code=='barrier_generation_partition_pending' for _,code in plan.diagnostics)


def test_local_affine_distance_two_and_conditional_effect_closure():
    from tilesight_for_tilelang.semantics.scheduling_plan.ws_dependency.analysis import analyze_ws_scope
    from tilesight_for_tilelang.semantics.contracts import AccessDescription,AccessEffect
    f=Fixture();k=f.t.Var('k','int32');buffer=f.t.decl_buffer((128,),'float32',scope='local')
    write=f.op('write','test.write','a',(0,128))
    read=f.op('read','test.read','a',(0,128))
    update=f.op('update','test.update','a',(0,128))
    accesses=[AccessDescription('dst','write','point',buffer,'S','S',(k,),(1,)),
              AccessDescription('src','read','point',buffer,'S','S',(k-2,),(1,)),
              AccessDescription('acc','conditional_read_write','point',buffer,'acc','acc',(0,),(1,),
                                effects=(AccessEffect('read',f.t.IntImm('bool',0),polarity=False),AccessEffect('write')))]
    for i,access in enumerate(accesses):
        site=replace_namespace(f.operations[i].site,accesses=(access,))
        f.operations[i]=replace(f.operations[i],site=site)
    plan=analyze_ws_scope(f.scope([f.loop('loop','a',k,0,64,[write,read,update])]))
    carried=[r for r in plan.protocol_relations if r.source=='write' and r.target=='read' and r.reason=='local_RAW']
    assert any(r.target_coordinates.first-r.source_coordinates.first==2 for r in carried)
    assert any(r.source==r.target=='update' and r.target_coordinates.first-r.source_coordinates.first==1
               for r in plan.protocol_relations)


def replace_namespace(value,**kwargs):
    return SimpleNamespace(**(vars(value)|kwargs))


def test_unresolved_inner_address_uses_conservative_positive_distance_one():
    from tilesight_for_tilelang.semantics.scheduling_plan.ws_dependency.analysis import analyze_ws_scope
    from tilesight_for_tilelang.semantics.contracts import AccessDescription
    f=Fixture();k=f.t.Var('k','int32');j=f.t.Var('j','int32')
    buffer=f.t.decl_buffer((128,),'float32',scope='local')
    write=f.op('write','test.write','a',(0,128))
    access=AccessDescription('dst','write','point',buffer,'S','S',(k//2+j,),(1,))
    f.operations[0]=replace(f.operations[0],site=replace_namespace(f.operations[0].site,accesses=(access,)))
    plan=analyze_ws_scope(f.scope([f.loop('loop','a',k,0,8,[write])]))
    assert not plan.diagnostics
    carried=[r for r in plan.protocol_relations if r.source==r.target=='write' and r.reason=='local_WAW']
    assert carried and all(r.target_coordinates.first-r.source_coordinates.first==1 for r in carried)
    assert any(a[2]=='unknown_positive_distance_one' and a[4]=='address_overlap_possible'
               for a in plan.assumptions)


def test_empty_rounds_preserve_issue_and_local_data_order():
    from tilesight_for_tilelang.semantics.scheduling_plan.ws_dependency.analysis import analyze_ws_scope
    from tilesight_for_tilelang.semantics.contracts import AccessDescription
    f=Fixture();k=f.t.Var('k','int32');buffer=f.t.decl_buffer((128,),'float32',scope='local')
    a=f.op('write','test.write','a',(0,128));b=f.op('read','test.read','a',(0,128))
    for i,(mode,offset,size) in enumerate([('write',k,4),('read',k-1,1)]):
        access=AccessDescription('value',mode,'tile_region',buffer,'S','S',(offset,),(size,))
        f.operations[i]=replace(f.operations[i],site=replace_namespace(f.operations[i].site,accesses=(access,)),
                                predicates=((f.t.EQ(k%2,0),True,(),'coordinate'),))
    plan=analyze_ws_scope(f.scope([f.loop('loop','a',k,0,8,[a,b])]))
    assert not plan.diagnostics
    assert any(r.reason=='local_RAW' and r.target_coordinates.first-r.source_coordinates.first==2
               for r in plan.protocol_relations)
    assert any(r.reason=='role_issue_next_round' and r.target_coordinates.first-r.source_coordinates.first==2
               for r in plan.protocol_relations)


def test_issue_closure_uses_ordinary_data_condition_union():
    from tilesight_for_tilelang.semantics.scheduling_plan.ws_dependency.analysis import analyze_ws_scope
    f=Fixture();k=f.t.Var('k','int32');i=f.t.Var('i','int32')
    a=f.op('a','test.scalar','a',(0,128));b=f.op('b','test.scalar','a',(0,128))
    f.operations[0]=replace(f.operations[0],
        site=replace_namespace(f.operations[0].site,kind='scalar'),
        predicates=((i<32,True,(),'data'),))
    plan=analyze_ws_scope(f.scope([f.loop('loop','a',k,0,8,[a,b])]))
    assert not plan.diagnostics
    assert any(r.reason=='role_issue_next_round' for r in plan.protocol_relations)
    assert any(a[1]=='possible_data_condition_union' for a in plan.assumptions)


def test_cp_async_source_uses_ordinary_data_condition_union():
    from tilesight_for_tilelang.semantics.scheduling_plan.ws_dependency.analysis import analyze_ws_scope
    from tilesight_for_tilelang.semantics.contracts import AccessDescription
    f=Fixture();k=f.t.Var('k','int32');i=f.t.Var('i','int32')
    shared=f.t.decl_buffer((128,),'float32',scope='shared')
    write=f.op('write','test.store','p',(0,128))
    arrive=f.op('arrive','tl.ptx_cp_async_barrier_noinc','p',(0,128),slot=k%2)
    access=AccessDescription('store','write','point',shared,'S','S',(i,),(1,))
    f.operations[0]=replace(f.operations[0],
        site=replace_namespace(f.operations[0].site,kind='store',accesses=(access,)),
        predicates=((i<32,True,(),'coordinate'),))
    plan=analyze_ws_scope(f.scope([f.loop('loop','p',k,0,8,[write,arrive])],[('bar',(128,128))]))
    assert not plan.diagnostics
    assert any(r.source=='write' and r.target=='arrive' and
               r.reason=='cp_async_deferred_arrival_completion'
               for r in plan.protocol_relations)
    assert any(a[1]=='possible_data_condition_union' for a in plan.assumptions)


def test_barrier_view_offset_changes_physical_slot():
    from tilesight_for_tilelang.semantics.scheduling_plan.ws_dependency.analysis import analyze_ws_scope
    f=Fixture();a=f.op('a','tl.ptx_arrive_barrier','a',(0,128),slot=0)
    b=f.op('b','tl.mbarrier_wait_parity','b',(128,256),slot=0,phase=0)
    p=f.protocols[1];path,address=p.addresses[0]
    f.protocols[1]=replace(p,addresses=((path,replace(address,element_offset=1)),))
    plan=analyze_ws_scope(f.scope([a,b],[('bar',(128,128))]))
    assert any(code=='barrier_arrival_stream_missing' for _,code in plan.diagnostics)
    assert not any(r.target=='b' and r.reason=='barrier_wait_completion' for r in plan.protocol_relations)


def test_unimplemented_explicit_commit_is_visible_not_silent_ready():
    from tilesight_for_tilelang.semantics.scheduling_plan.ws_dependency.analysis import analyze_ws_scope
    f=Fixture();a=f.op('commit','tl.warpgroup_commit_batch','a',(0,128))
    b=f.op('wait','tl.warpgroup_wait','a',(0,128),depth=0)
    plan=analyze_ws_scope(f.scope([a,b]))
    assert len(plan.diagnostics)==2
    assert plan.backend_readiness=='pending_ws_solver'


def test_finite_guard_gap_keeps_write_completion_not_only_launch():
    from tilesight_for_tilelang.semantics.scheduling_plan.ws_dependency.analysis import analyze_ws_scope
    from tilesight_for_tilelang.semantics.contracts import AccessDescription
    f=Fixture();k=f.t.Var('k','int32');buffer=f.t.decl_buffer((1,),'float32',scope='local')
    a=f.op('write','test.write','a',(0,128));b=f.op('read','test.read','a',(0,128))
    for i,(mode,when) in enumerate([('write',0),('read',3)]):
        access=AccessDescription('value',mode,'point',buffer,'S','S',(0,),(1,))
        f.operations[i]=replace(f.operations[i],site=replace_namespace(f.operations[i].site,accesses=(access,)),
                                predicates=((f.t.EQ(k,when),True,(),'coordinate'),))
    plan=analyze_ws_scope(f.scope([f.loop('loop','a',k,0,4,[a,b])]))
    assert not plan.diagnostics
    assert any(r.reason=='local_RAW' and r.source_event=='done' and r.source_coordinates.first==0 and r.target_coordinates.first==3
               for r in plan.protocol_relations)
