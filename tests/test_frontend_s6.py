"""Check actual events/distances and input immutability."""
import pytest
from conftest import needs_tilelang
from test_frontend_s3 import api
from test_frontend_s5 import bind
from tilesight_for_tilelang.frontend.dependency import analyze_dependencies
from tilesight_for_tilelang.frontend.contracts import payload

pytestmark = needs_tilelang


def analyze(body, buffers=()):
    source = bind(body, buffers)
    before = payload(source)
    result = analyze_dependencies(source)
    assert payload(source) == before
    assert result.operations is source.operations
    assert result.contexts is source.contexts
    assert result.work_profiles is source.work_profiles
    return result.dependency_plan


def test_accumulator_complete_recurrence_and_launch():
    _, t = api()
    k = t.Var('k', 'int32')
    a = t.decl_buffer((1,), 'int32', name='a', scope='local')
    plan = analyze(t.For(k, 0, 4, t.ForKind.SERIAL, t.BufferStore(a, a[0] + 1, [0])))
    r = next(iter(plan.regions.values()))
    assert any(e.distance == 1 and 'RAW' in e.reasons and e.source_event == 'done' for e in r.constraints)
    assert any(e.distance == 1 and e.source_event == 'start' for e in r.constraints)
    assert not r.requirements


def test_nonadjacent_dependency_and_partial_write_retained():
    _, t = api()
    a = t.decl_buffer((2,), 'int32', name='a', scope='local')
    b = t.decl_buffer((1,), 'int32', name='b', scope='local')
    plan = analyze(t.SeqStmt([t.BufferStore(a, 1, [0]), t.BufferStore(a, 2, [1]), t.BufferStore(b, a[0], [0])]))
    r = next(iter(plan.regions.values()))
    assert any('RAW' in e.reasons for e in r.constraints)
    assert len(r.boundary['outgoing_writes']) == 3
    assert not any(e.distance for e in r.constraints)


def test_rotation_distance_two_without_main_unroll():
    _, t = api()
    k = t.Var('k', 'int32')
    a = t.decl_buffer((2,), 'int32', name='a', scope='local')
    plan = analyze(t.For(k, 0, 8, t.ForKind.SERIAL, t.BufferStore(a, 1, [k % 2])))
    r = next(iter(plan.regions.values()))
    assert any(e.distance == 2 and 'WAW' in e.reasons for e in r.constraints)
    assert not any(e.distance == 1 and 'WAW' in e.reasons for e in r.constraints)
    assert len([e for e in r.events.values() if e.accesses]) == 1


def test_one_iteration_has_no_cross_round_edges():
    _, t = api()
    k = t.Var('k', 'int32')
    a = t.decl_buffer((1,), 'int32', name='a', scope='local')
    plan = analyze(t.For(k, 0, 1, t.ForKind.SERIAL, t.BufferStore(a, a[0]+1, [0])))
    assert not any(e.distance for r in plan.regions.values() for e in r.constraints)


def test_thread_branches_are_not_disjoint_shared_memory():
    tvm, t = api()
    tx = t.Var('tx', 'int32')
    iv = t.IterVar(tvm.ir.Range(0, 64), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    a = t.decl_buffer((1,), 'int32', name='a', scope='shared')
    body = t.IfThenElse(tx < 32, t.BufferStore(a, 1, [0]), t.BufferStore(a, 2, [0]))
    plan = analyze(t.AttrStmt(iv, 'thread_extent', 64, body))
    assert any(x['code'] == 'cross_actor_order_unresolved' for r in plan.regions.values() for x in r.requirements)


def test_input_pointer_identity_is_not_noalias_proof():
    _, t = api()
    a, b = [t.decl_buffer((1,), 'int32', name=n) for n in ('a', 'b')]
    plan = analyze(t.SeqStmt([t.BufferStore(a, 1, [0]), t.BufferStore(b, 2, [0])]), (a,b))
    assert any('WAW' in e.reasons and 'possible_address_overlap' in e.assumptions
               for r in plan.regions.values() for e in r.constraints)


def test_full_read_still_needs_input_after_partial_write():
    from dataclasses import replace
    from tilesight_for_tilelang.frontend.dependency.contracts import Region
    from tilesight_for_tilelang.frontend.dependency.facts import Facts
    from tilesight_for_tilelang.frontend.dependency.solve import solve_segment
    _, t = api()
    a = t.decl_buffer((8,), 'int32', name='a', scope='local')
    m = bind(t.SeqStmt([t.BufferStore(a, 1, [0]), t.Evaluate(a[0])]))
    f = Facts(m)
    events = {o.instance_id: f.event(o.instance_id, {}, '') for o in m.operations.values() if o.active}
    reader = next(e for e in events.values() if any(a.mode == 'read' for a in e.accesses))
    reader.accesses = tuple(replace(a, extents=(t.IntImm('int32', 8),)) for a in reader.accesses)
    r = Region('r','segment',m.root_ref,'test',events=events)
    solve_segment(f,r)
    assert any(a.event_ref == reader.event_id for a in r.boundary['incoming_reads'])


def test_control_producer_has_complete_dependency():
    tvm, t = api()
    tx = t.Var('tx', 'int32')
    iv = t.IterVar(tvm.ir.Range(0, 64), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    a = t.decl_buffer((1,), 'int32', name='a', scope='local')
    plan = analyze(t.AttrStmt(iv, 'thread_extent', 64, t.IfThenElse(tx < 32, t.BufferStore(a, 1, [0]), None)))
    r = next(iter(plan.regions.values()))
    assert any('value_or_control' in e.reasons and e.source_event == 'done'
               and '/predicate' in e.source and '/store' in e.target for e in r.constraints)


@pytest.mark.parametrize('scope,recognized', [('shared', True), ('warp', False)])
def test_storage_sync_checks_scope(scope, recognized):
    from test_frontend_call_effects import intrin
    tvm, t = api()
    tx = t.Var('tx','int32')
    iv = t.IterVar(tvm.ir.Range(0,64),tx,t.IterVar.ThreadIndex,'threadIdx.x')
    a = t.decl_buffer((1,), 'int32', name='a', scope='shared')
    body = t.SeqStmt([t.BufferStore(a, 1, [0]),
                     t.Evaluate(intrin(t,'int32','tirx.tvm_storage_sync',scope)),
                     t.BufferStore(a, 2, [0])])
    plan = analyze(t.AttrStmt(iv,'thread_extent',64,body))
    constraints = [e for r in plan.regions.values() for e in r.constraints]
    assert any('cta_barrier' in e.reasons for e in constraints) == recognized


def test_workload_failure_does_not_reject_access_analysis():
    _, t = api()
    a = t.decl_buffer((1,), 'int32', name='a', scope='local')
    m = bind(t.SeqStmt([t.BufferStore(a, 1, [0]), t.Evaluate(a[0])]))
    for op in m.operations.values():
        op.work = dict(disposition='unresolved', reason='test_unknown_cost')
    plan = analyze_dependencies(m).dependency_plan
    assert any('RAW' in e.reasons for r in plan.regions.values() for e in r.constraints)


def test_launch_edge_does_not_drain_previous_operation():
    _, t = api()
    a, b = [t.decl_buffer((1,), 'int32', name=n, scope='local') for n in ('a','b')]
    plan = analyze(t.SeqStmt([t.BufferStore(a, 1, [0]), t.BufferStore(b, 1, [0])]))
    r = next(iter(plan.regions.values()))
    stores = [e for e in r.events if e.endswith('/store')]
    assert len(stores) == 2 and all(e in r.boundary['exit_events'] for e in stores)


def test_leaf_loop_preserves_dynamic_header_operations():
    _, t = api()
    k = t.Var('k','int32')
    n = t.decl_buffer((1,), 'int32', name='n')
    a = t.decl_buffer((1,), 'int32', name='a', scope='local')
    m = bind(t.For(k, 0, n[0], t.ForKind.SERIAL, t.BufferStore(a, 1, [0])), (n,))
    plan = analyze_dependencies(m).dependency_plan
    header_ops = set(m.nodes[m.root_ref].operation_refs)
    assert header_ops
    found = {e.operation_ref for r in plan.regions.values() if r.origin == 'loop_header' for e in r.events.values()}
    assert header_ops <= found


@pytest.mark.parametrize('wait_count,completed,pending', [(0, 2, False), (1, 1, True)])
def test_async_groups_pair_by_history_not_adjacency(wait_count, completed, pending):
    from test_frontend_call_effects import intrin, ptr
    _, t = api()
    src = t.decl_buffer((4,), 'float32', name='src')
    dst = t.decl_buffer((4,), 'float32', name='dst', scope='shared')
    scratch = t.decl_buffer((1,), 'int32', name='scratch', scope='local')
    copy = lambda: t.Evaluate(intrin(t,'void','tl.ptx_cp_async',ptr(t,dst,2),ptr(t,src,1),4))
    commit = lambda: t.Evaluate(intrin(t,'int32','tirx.ptx_commit_group'))
    wait = t.Evaluate(intrin(t,'int32','tirx.ptx_wait_group',wait_count))
    plan = analyze(t.SeqStmt([copy(), t.BufferStore(scratch,1,[0]), commit(), copy(), commit(), wait]), (src,))
    r = next(iter(plan.regions.values()))
    assert len([e for e in r.constraints if 'async_wait_complete' in e.reasons]) == completed
    assert bool(r.boundary['async_protocol']['pending_copies']) == pending
    assert not any(x['code'] in ('completion_not_lowered','protocol_not_lowered') for x in r.requirements)


def test_unmatched_async_wait_keeps_entry_requirement():
    from test_frontend_call_effects import intrin
    _, t = api()
    scratch = t.decl_buffer((1,), 'int32', name='scratch', scope='local')
    plan = analyze(t.SeqStmt([t.Evaluate(intrin(t,'int32','tirx.ptx_wait_group',0)), t.BufferStore(scratch,1,[0])]))
    assert any(x['code']=='async_queue_entry_unresolved' for r in plan.regions.values() for x in r.requirements)


def test_rng_state_has_complete_edges_without_workload_rebinding():
    from test_frontend_call_effects import intrin
    _, t = api()
    body = t.SeqStmt([t.Evaluate(intrin(t,'uint32','tl.rng_rand')),t.Evaluate(intrin(t,'uint32','tl.rng_rand'))])
    plan = analyze(body)
    assert any('implicit_state' in e.reasons and e.source_event=='done' for r in plan.regions.values() for e in r.constraints)


@pytest.mark.parametrize('subset_wait', [False, True])
def test_async_wait_release_crosses_actor_subdomain(subset_wait):
    from test_frontend_call_effects import intrin
    tvm,t = api()
    tx = t.Var('tx','int32')
    iv = t.IterVar(tvm.ir.Range(0,64),tx,t.IterVar.ThreadIndex,'threadIdx.x')
    a = t.decl_buffer((1,), 'int32', name='a', scope='local')
    wait = t.Evaluate(intrin(t,'int32','tirx.ptx_wait_group',0))
    store = t.BufferStore(a,1,[0])
    body = t.SeqStmt([t.IfThenElse(tx<32,wait,None) if subset_wait else wait,
                      store if subset_wait else t.IfThenElse(tx<32,store,None)])
    plan=analyze(t.AttrStmt(iv,'thread_extent',64,body))
    assert any('async_wait_release' in e.reasons and e.target.endswith('/store') for r in plan.regions.values() for e in r.constraints)


def test_loop_tail_wait_releases_next_round_on_completion():
    from test_frontend_call_effects import intrin
    _,t=api()
    k=t.Var('k','int32')
    a=t.decl_buffer((1,),'int32',name='a',scope='local')
    plan=analyze(t.For(k,0,4,t.ForKind.SERIAL,t.SeqStmt([t.BufferStore(a,1,[0]),t.Evaluate(intrin(t,'int32','tirx.ptx_wait_group',0))])))
    assert any(e.distance==1 and 'async_wait_release' in e.reasons and e.source_event=='done' for r in plan.regions.values() for e in r.constraints)


def test_true_guards_do_not_block_overwrite_or_cta_barrier():
    from test_frontend_call_effects import intrin
    tvm,t=api()
    tx=t.Var('tx','int32');iv=t.IterVar(tvm.ir.Range(0,64),tx,t.IterVar.ThreadIndex,'threadIdx.x')
    a=t.decl_buffer((1,),'int32',name='a',scope='shared')
    body=t.IfThenElse(t.IntImm('bool',1), t.SeqStmt([t.BufferStore(a,1,[0]),
         t.Evaluate(intrin(t,'int32','tirx.tvm_storage_sync','shared')),t.Evaluate(a[0])]),None)
    plan=analyze(t.AttrStmt(iv,'thread_extent',64,body))
    r=next(iter(plan.regions.values()))
    assert not r.requirements
    assert not r.boundary['incoming_reads']
    assert any('cta_barrier' in e.reasons for e in r.constraints)


@pytest.mark.parametrize('count,valid',[(32,True),(64,False)])
def test_named_barrier_uses_exact_thread_domain(count,valid):
    from test_frontend_call_effects import intrin
    tvm,t=api();tx=t.Var('tx','int32');iv=t.IterVar(tvm.ir.Range(0,64),tx,t.IterVar.ThreadIndex,'threadIdx.x')
    a=t.decl_buffer((1,),'int32',name='a',scope='local')
    body=t.IfThenElse(tx<32,t.SeqStmt([t.BufferStore(a,1,[0]),
        t.Evaluate(intrin(t,'int32','tirx.tvm_storage_sync','shared',3,count)),t.BufferStore(a,2,[0])]),None)
    plan=analyze(t.AttrStmt(iv,'thread_extent',64,body));r=next(iter(plan.regions.values()))
    assert any('cta_barrier' in e.reasons for e in r.constraints)==valid
    assert any(x['code']=='named_barrier_generation_incomplete' for x in r.requirements)==(not valid)


def test_unresolved_activation_is_not_proved_by_its_source_guard():
    from dataclasses import replace
    from tilesight_for_tilelang.frontend.contracts import Fact
    from tilesight_for_tilelang.frontend.dependency.facts import Facts
    _,t=api();a=t.decl_buffer((1,),'int32',name='a',scope='local')
    m=bind(t.BufferStore(a,1,[0]));f=Facts(m);op=next(o for o in m.operations.values() if o.semantics['opcode']=='buffer_store')
    e=f.event(op.instance_id,{},'')
    e.participants=Fact.known(dict(e.participants.value,activation=Fact.unresolved('runtime_data')))
    assert not f.executes_when_participating(e)


@pytest.mark.parametrize('name,flags,expected',[
    ('tl.tileop.copy',{'disable_tma':True},'synchronous'),
    ('tl.tileop.copy',{'no_implicit_async_commit_wait':1},'unresolved'),
    ('tl.tileop.tma_copy',{},'unresolved'),
    ('tl.tileop.wgmma_gemm',{},'unresolved')])
def test_completion_separates_hints_from_explicit_async(name,flags,expected):
    from types import SimpleNamespace
    from tilesight_for_tilelang.frontend.dependency.completion import classify
    op=SimpleNamespace(semantics=dict(opcode=name,annotations=flags,completion='unresolved'),operands=[])
    assert classify(op)==expected


def test_named_barrier_id_is_not_namespaced_by_actor():
    from test_frontend_call_effects import intrin
    tvm,t=api();tx=t.Var('tx','int32');iv=t.IterVar(tvm.ir.Range(0,64),tx,t.IterVar.ThreadIndex,'threadIdx.x')
    a=t.decl_buffer((1,),'int32',name='a',scope='local')
    def branch(value):
        return t.SeqStmt([t.BufferStore(a,value,[0]),t.Evaluate(intrin(t,'int32','tirx.tvm_storage_sync','shared',3,32))])
    plan=analyze(t.AttrStmt(iv,'thread_extent',64,t.IfThenElse(tx<32,branch(1),branch(2))))
    assert any(x['code']=='named_barrier_generation_ambiguous' for r in plan.regions.values() for x in r.requirements)
    assert not any('cta_barrier' in e.reasons for r in plan.regions.values() for e in r.constraints)


def test_named_barrier_sparse_lanes_are_not_a_complete_warp():
    from test_frontend_call_effects import intrin
    tvm,t=api();tx=t.Var('tx','int32');iv=t.IterVar(tvm.ir.Range(0,64),tx,t.IterVar.ThreadIndex,'threadIdx.x')
    a=t.decl_buffer((1,),'int32',name='a',scope='local')
    body=t.IfThenElse(tx%2==0,t.SeqStmt([t.BufferStore(a,1,[0]),
        t.Evaluate(intrin(t,'int32','tirx.tvm_storage_sync','shared',3,32))]),None)
    plan=analyze(t.AttrStmt(iv,'thread_extent',64,body))
    assert any(x['code']=='named_barrier_partial_warp' for r in plan.regions.values() for x in r.requirements)
    assert not any('cta_barrier' in e.reasons for r in plan.regions.values() for e in r.constraints)


@pytest.mark.parametrize('extent', [1,2,8])
def test_periodic_async_queue_uses_group_count_for_distance(extent):
    from test_frontend_call_effects import intrin, ptr
    _,t=api();k=t.Var('k','int32')
    src=t.decl_buffer((4,),'float32',name='src');dst=t.decl_buffer((4,),'float32',name='dst',scope='shared')
    copy=lambda:t.Evaluate(intrin(t,'void','tl.ptx_cp_async',ptr(t,dst,2),ptr(t,src,1),4))
    commit=lambda:t.Evaluate(intrin(t,'int32','tirx.ptx_commit_group'))
    body=t.SeqStmt([t.Evaluate(intrin(t,'int32','tirx.ptx_wait_group',1)),copy(),commit(),copy(),commit()])
    plan=analyze(t.For(k,0,extent,t.ForKind.SERIAL,body),(src,))
    edges=[e for r in plan.regions.values() for e in r.constraints if 'async_wait_complete' in e.reasons]
    assert sorted(e.distance for e in edges)==[d for d in (1,2) if d<extent]
    assert not any(x['code'] in ('async_group_crosses_region_boundary','async_queue_entry_unresolved') for r in plan.regions.values() for x in r.requirements)
    assert any(r.boundary['async_protocol']['entry_waits'] for r in plan.regions.values())
    tails=[x for r in plan.regions.values() for x in r.boundary['async_protocol']['finite_tail_obligations']]
    offsets={x['source']:list(range(x['relative_iteration_offsets']['start'],
                                   x['relative_iteration_offsets']['stop'],
                                   x['relative_iteration_offsets']['step'])) for x in tails}
    copies=[e.event_id for r in plan.regions.values() for e in r.events.values() if e.completion=='asynchronous']
    assert offsets=={copies[0]:[0],copies[1]:list(range(1-min(2,extent),1))}
    assert all(x['source_event']=='done' for x in tails)


def test_contiguous_prefix_is_one_region_for_queue_history():
    from test_frontend_call_effects import intrin, ptr
    _,t=api();k=t.Var('k','int32')
    src=t.decl_buffer((4,),'float32',name='src');dst=t.decl_buffer((4,),'float32',name='dst',scope='shared')
    a=t.decl_buffer((1,),'int32',name='a',scope='local')
    body=t.SeqStmt([t.Evaluate(intrin(t,'void','tl.ptx_cp_async',ptr(t,dst,2),ptr(t,src,1),4)),
        t.BufferStore(a,1,[0]),t.Evaluate(intrin(t,'int32','tirx.ptx_commit_group')),
        t.Evaluate(intrin(t,'int32','tirx.ptx_wait_group',0)),t.For(k,0,4,t.ForKind.SERIAL,t.BufferStore(a,k,[0]))])
    plan=analyze(body,(src,))
    assert any('async_wait_complete' in e.reasons for r in plan.regions.values() for e in r.constraints)
    assert not any(x['code'].startswith('async_') for r in plan.regions.values() for x in r.requirements)


def test_tile_async_copy_commits_and_matches_equivalent_participants():
    from tilelang import language as T
    from test_frontend_call_effects import intrin
    tvm,t=api();tx=t.Var('tx','int32')
    iv=t.IterVar(tvm.ir.Range(0,64),tx,t.IterVar.ThreadIndex,'threadIdx.x')
    src=t.decl_buffer((32,),'float32',name='src');dst=t.decl_buffer((32,),'float32',name='dst',scope='shared')
    body=t.SeqStmt([
        t.IfThenElse(tx<32,t.Evaluate(T.async_copy(src,dst)),None),
        t.IfThenElse(tx//32==0,t.Evaluate(intrin(t,'int32','tirx.ptx_wait_group',0)),None)])
    plan=analyze(t.AttrStmt(iv,'thread_extent',64,body),(src,))
    assert any('async_wait_complete' in e.reasons and e.source_event=='done'
               for r in plan.regions.values() for e in r.constraints)
    assert not any(x['code'].startswith('async_') for r in plan.regions.values() for x in r.requirements)
    assert not any(r.boundary['async_protocol']['pending_copies'] for r in plan.regions.values())
