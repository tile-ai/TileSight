"""Facts retain identity and issuer semantics without claiming synchronization."""
from collections import Counter

import pytest
pytest.importorskip('tilelang')
from tilelang import tvm
from tilesight_for_tilelang.semantics.contracts import Op
from tilesight_for_tilelang.semantics.structure import extract_structure
from tilesight_for_tilelang.semantics.dependencies.recursive import interpret,root_domain
from tilesight_for_tilelang.semantics.dependencies.participants import summarize_participants
from tilesight_for_tilelang.semantics.dependencies.sync_facts import collect_sync_facts
from test_recursive_kernel_context import binding
from test_recursive_scalar_state import loop

t=tvm.tirx


def call(name,*args,annotations=None):
    return t.Call('handle',tvm.ir.Op.get(name),
                  [t.IntImm('int32',x) if type(x) is int else x for x in args],
                  annotations=annotations)


def barrier(name='bar',slots=2):
    return t.decl_buffer((slots,),'uint64',name=name,scope='shared.barrier')


def block(buffers,body,counts=None):
    counts=counts or {b.data:[32]*int(b.shape[0]) for b in buffers}
    return t.SBlockRealize([],t.const(True,'bool'),t.SBlock([],[],[],'scope',body,
        alloc_buffers=buffers,annotations={'barrier_init':counts}))


def collect(stmt):
    root=interpret(extract_structure(stmt),lambda n,d:(Op('elementwise',n.source.node_id),))
    participants=summarize_participants(root)
    return collect_sync_facts(participants),participants


def region(b,mode):
    return call('tl.tileop.region',b[0],mode,int(b.shape[0]))


def copy(b,*,leader=32,arrive=None,dtype='float16'):
    a=t.decl_buffer((16,),dtype,name='G',scope='global')
    s=t.decl_buffer((16,),dtype,name='S',scope='shared')
    ann={'barrier':b[0]}
    if leader is not None:ann['leader_scope_threads']=t.IntImm('int32',leader)
    if arrive is not None:ann['emit_arrive']=t.IntImm('int32',arrive)
    return call('tl.tileop.tma_copy',region(a,1),region(s,2),annotations=ann)


def test_same_printed_arrays_and_element_addresses_remain_distinct():
    a,b=barrier(),barrier()
    stmt=block([a,b],t.SeqStmt([t.Evaluate(call('tirx.ptx_arrive_barrier',a[0])),
        t.Evaluate(call('tl.mbarrier_wait_parity',a[1],0)),
        t.Evaluate(call('tirx.ptx_arrive_barrier',b[0]))]))
    result,_=collect(stmt)
    assert result.decoded and len(result.declarations)==2
    assert result.effects[0].identity==result.effects[1].identity
    assert result.effects[0].identity!=result.effects[2].identity
    assert [int(e.slot) for e in result.effects]==[0,1,0]
    assert all(d.initial_phase==0 for d in result.declarations)


def test_declaration_does_not_escape_lexical_block():
    b=barrier()
    result,_=collect(t.SeqStmt([block([b],t.Evaluate(0)),
                               t.Evaluate(call('tl.mbarrier_wait_parity',b[0],0))]))
    assert not result.decoded
    assert result.effects[0].identity is None
    assert 'sync_declaration_not_found_in_scope' in [g.reason for g in result.gaps]


@pytest.mark.parametrize('offset',[0,1])
def test_same_data_buffer_view_is_not_silently_bound_as_declared_handle(offset):
    b=barrier();view=t.decl_buffer((2,),'uint64',name='view',scope='shared.barrier',data=b.data,elem_offset=offset)
    result,_=collect(block([b],t.Evaluate(call('tl.mbarrier_wait_parity',view[0],0))))
    assert not result.decoded and result.effects[0].slot is None
    assert 'sync_handle_view_or_scope_not_interpreted' in [g.reason for g in result.gaps]


def test_pointer_handle_is_retained_without_guessed_address():
    b=barrier()
    result,_=collect(block([b],t.Evaluate(call('tl.mbarrier_wait_parity',b.data,0))))
    assert not result.decoded and result.effects[0].operands[0].same_as(b.data)
    assert result.effects[0].identity is None


def test_explicit_arrival_count_is_not_expected_transaction_bytes():
    b=barrier();tx=t.Var('tx','int32')
    result,_=collect(block([b],binding(tx,'threadIdx.x',128,
        t.Evaluate(call('tirx.ptx_arrive_barrier_expect_tx',b[0],4096)))))
    assert result.decoded
    expect,arrive=result.effects
    assert expect.kind=='expect_transaction' and int(expect.transaction_bytes)==4096
    assert arrive.kind=='arrive' and arrive.transaction_bytes is None
    assert arrive.contribution=='each_participating_thread'
    assert int(arrive.domain.expression_context.ranges[tx].extent)==128


@pytest.mark.parametrize('begin',[0,128])
def test_tma_election_retains_scope_and_absolute_role_coordinates(begin):
    b=barrier();tx=t.Var('tx','int32')
    stmt=block([b],binding(tx,'threadIdx.x',256,
        t.IfThenElse(t.And(tx>=begin,tx<begin+128),t.Evaluate(copy(b,arrive=1)),None)))
    result,participants=collect(stmt)
    assert result.decoded and len(result.effects)==3
    assert {e.kind for e in result.effects}=={'expect_transaction','transaction_complete','arrive'}
    assert all(int(e.leader_scope)==32 for e in result.effects)
    assert all(e.contribution=='canonical_warp_mod_ceil_scope32_then_elect_active_lane' for e in result.effects)
    assert all(int(e.domain.expression_context.ranges[tx].min)==begin for e in result.effects)
    assert all(e.transaction_bytes is None and e.payload_rule for e in result.effects)
    assert all(len(e.payload_regions)==2 for e in result.effects)
    assert len(participants.owners)==1
    assert {e.owner_ids for e in result.effects}=={(0,)}


def test_tma_no_arrive_by_default_and_current_role_default_scope():
    b=barrier();tx=t.Var('tx','int32')
    result,_=collect(block([b],binding(tx,'threadIdx.x',256,
        t.IfThenElse(tx>=128,t.Evaluate(copy(b,leader=None)),None))))
    assert result.decoded and len(result.effects)==2
    assert all(int(e.leader_scope)==128 for e in result.effects)


def test_tma_zero_scope_is_not_a_valid_copy_override():
    b=barrier();tx=t.Var('tx','int32')
    result,_=collect(block([b],binding(tx,'threadIdx.x',128,t.Evaluate(copy(b,leader=0)))))
    assert not result.decoded
    assert 'tma_leader_scope_not_interpreted' in [g.reason for g in result.gaps]


def test_tma_store_commit_retains_elected_issuer_and_is_not_a_wgmma_group():
    tx=t.Var('tx','int32')
    g=t.decl_buffer((16,),'float16',name='G',scope='global')
    s=t.decl_buffer((16,),'float16',name='S',scope='shared')
    store=call('tl.tileop.tma_copy',region(s,1),region(g,2),
               annotations={'leader_scope_threads':t.IntImm('int32',32)})
    result,_=collect(binding(tx,'threadIdx.x',256,t.IfThenElse(tx>=128,t.Evaluate(store),None)))
    assert result.decoded and len(result.effects)==1
    event=result.effects[0]
    assert event.kind=='commit' and event.mechanism=='tma_store'
    assert int(event.leader_scope)==32 and int(event.domain.expression_context.ranges[tx].min)==128
    assert event.contribution=='canonical_warp_mod_ceil_scope32_then_elect_active_lane'


def test_named_barriers_share_launch_scope_not_role_scope():
    tx=t.Var('tx','int32')
    result,_=collect(binding(tx,'threadIdx.x',256,t.IfThenElse(tx<128,
        t.Evaluate(call('tl.named_barrier_arrive',1,256)),
        t.Evaluate(call('tirx.tvm_storage_sync',t.StringImm('shared'),1,256)))))
    assert result.decoded and len(result.declarations)==1
    assert result.effects[0].identity==result.effects[1].identity
    assert [e.kind for e in result.effects]==['arrive','arrive_wait']
    assert all(int(e.expected_count)==256 for e in result.effects)
    assert all(int(e.domain.expression_context.ranges[tx].extent)==128 for e in result.effects)


def test_named_barriers_in_distinct_physical_scopes_do_not_alias():
    x,y=t.Var('x','int32'),t.Var('y','int32')
    result,_=collect(t.SeqStmt([
        binding(x,'threadIdx.x',128,t.Evaluate(call('tl.named_barrier_arrive',1,256))),
        binding(y,'threadIdx.y',128,t.Evaluate(call('tirx.tvm_storage_sync',t.StringImm('shared'),1,256)))]))
    assert len(result.declarations)==2
    assert result.effects[0].identity!=result.effects[1].identity


def test_cluster_handle_retains_source_but_not_local_barrier_slot():
    b=t.decl_buffer((2,),'uint64',name='cluster_bar',scope='shared.cluster_barrier')
    result,_=collect(block([b],t.Evaluate(call('tl.mbarrier_wait_parity',b[0],0))))
    assert not result.decoded and result.effects[0].slot is None
    assert result.effects[0].operands[0].buffer.same_as(b)


def test_explicit_transaction_bytes_remain_symbolic_not_thread_scaled():
    b=barrier();k=t.Var('k','int32');tx=t.Var('tx','int32')
    result,_=collect(block([b],binding(tx,'threadIdx.x',128,
        loop(k,4,t.Evaluate(call('tl.mbarrier_expect_tx',b[0],(k+1)*1024))))))
    assert result.decoded and len(result.effects)==1
    assert not isinstance(result.effects[0].transaction_bytes,t.IntImm)
    value=t.stmt_functor.substitute(result.effects[0].transaction_bytes,{k:t.IntImm('int32',1)})
    assert int(tvm.arith.Analyzer().simplify(value))==2048


def test_slot_and_parity_remain_symbolic_across_rounds():
    b=barrier(slots=3);k=t.Var('k','int32')
    result,_=collect(block([b],loop(k,128,
        t.Evaluate(call('tl.mbarrier_wait_parity',b[k%3],t.bitwise_xor(k//3%2,1))))))
    assert result.decoded and len(result.effects)==1
    event=result.effects[0]
    assert not isinstance(event.slot,t.IntImm) and not isinstance(event.parity,t.IntImm)
    assert any(a.variable.same_as(k) for a in event.domain.axes)


def gemm(name='tl.tileop.wgmma_gemm',wait=-1):
    b=t.decl_buffer((16,),'float32',name='S',scope='shared')
    args=[region(b,1),region(b,1),region(b,3)]+[0]*16
    args[15]=wait
    return call(name,*args)


def test_implicit_and_empty_explicit_commit_are_separate_facts():
    result,participants=collect(t.SeqStmt([t.Evaluate(gemm()),
        t.Evaluate(call('tl.warpgroup_commit_batch')),
        t.Evaluate(call('tl.wait_wgmma',1)),t.Evaluate(call('tl.wait_wgmma',0))]))
    assert result.decoded
    assert [e.kind for e in result.effects]==['commit','commit','group_wait','group_wait']
    assert result.effects[0].owner_ids==(0,) and result.effects[1].owner_ids==()
    assert [int(e.group_limit) for e in result.effects[2:]]==[1,0]


@pytest.mark.parametrize('product_count',[0,2])
def test_implicit_tile_effect_cannot_claim_unique_work_owner_without_one(product_count):
    root=interpret(extract_structure(t.Evaluate(gemm())),
                   lambda n,d:tuple(Op('gemm',str(i)) for i in range(product_count)))
    result=collect_sync_facts(summarize_participants(root))
    assert not result.decoded and len(result.effects)==1
    assert 'tile_owner_not_identified' in [g.reason for g in result.gaps]
    assert len(result.effects[0].owner_ids)==product_count


def test_explicit_empty_commit_needs_no_tile_work_owner():
    root=interpret(extract_structure(t.Evaluate(call('tl.warpgroup_commit_batch'))),lambda n,d:())
    result=collect_sync_facts(summarize_participants(root))
    assert result.decoded and result.effects[0].owner_ids==()


def test_internal_wait_is_retained_but_generic_gemm_is_not_assumed_wgmma():
    known,_=collect(t.Evaluate(gemm(wait=0)))
    assert known.decoded and [e.kind for e in known.effects]==['commit','group_wait']
    unknown,_=collect(t.Evaluate(gemm(name='tl.tileop.gemm')))
    assert not unknown.decoded and not unknown.effects


def test_proxy_and_operand_fences_do_not_become_waits():
    b=t.decl_buffer((16,),'float32',scope='local')
    result,_=collect(t.SeqStmt([t.Evaluate(call('tl.fence_proxy_async')),
        t.Evaluate(call('tl.warpgroup_fence_operand',t.StringImm('float32'),b.data,0,16))]))
    assert result.decoded and [e.kind for e in result.effects]==['proxy_fence','operand_fence']


def test_unknown_external_call_is_a_named_gap_not_an_empty_sync_proof():
    result,_=collect(t.Evaluate(t.call_extern('handle','unknown_effect')))
    assert not result.decoded and result.gaps


@pytest.mark.parametrize('known',[True,False])
def test_store_rhs_opaque_effect_is_not_a_clean_inventory(known):
    b=t.decl_buffer((1,),'int32',name='out')
    value=(t.Call('int32',tvm.ir.Op.get('tirx.tvm_storage_sync'),[t.StringImm('shared')])
           if known else t.call_extern('int32','opaque_effect'))
    result,_=collect(t.BufferStore(b,value,[0]))
    assert not result.decoded
    assert 'embedded_sync_order_not_interpreted' in [g.reason for g in result.gaps]


def test_named_identity_does_not_simplify_away_unsafe_finite_width_arithmetic():
    k=t.Var('k','int32')
    term=t.Cast('int8',k*128)
    result,_=collect(loop(k,4,t.Evaluate(call('tl.named_barrier_arrive',term-term,32))))
    assert not result.decoded and result.effects[0].identity is None
    assert 'named_sync_identity_not_resolved' in [g.reason for g in result.gaps]


@pytest.mark.parametrize('position',['evaluate_add','store_index','store_predicate'])
def test_embedded_sync_in_all_evaluated_leaf_operands_is_visible(position):
    b=t.decl_buffer((1,),'int32',name='out')
    effect=t.Call('int32',tvm.ir.Op.get('tirx.tvm_storage_sync'),[t.StringImm('shared')])
    stmt=(t.Evaluate(effect+1) if position=='evaluate_add' else
          t.BufferStore(b,1,[effect]) if position=='store_index' else
          t.BufferStore(b,1,[0],predicate=effect==0))
    result,_=collect(stmt)
    assert not result.decoded
    assert 'embedded_sync_order_not_interpreted' in [g.reason for g in result.gaps]


def test_false_store_does_not_claim_unexecuted_rhs_or_index_effects():
    b=t.decl_buffer((1,),'int32',name='out')
    effect=t.call_extern('int32','opaque_effect')
    result,_=collect(t.BufferStore(b,effect,[effect],predicate=t.const(False,'bool')))
    assert result.decoded and not result.effects


def frozen_inventory(name):
    from conftest import example_request
    from tilesight_for_tilelang.entry import resolve
    from tilesight_for_tilelang.capture import capture
    from tilesight_for_tilelang.semantics.context import ExpressionContext
    request=example_request(name);source=resolve(request)
    captured=capture(source.prim_func,target_arch=request.target_arch,pass_configs=dict(source.pass_configs))
    variables=list(captured.planned.params)
    for b in captured.planned.buffer_map.values():
        for dim in b.shape:
            t.stmt_functor.post_order_visit(dim,lambda n:variables.append(n) if isinstance(n,t.Var) else None)
    ctx=ExpressionContext({v:request.bindings[str(v.name)] for v in variables if str(v.name) in request.bindings})
    root=interpret(extract_structure(captured.planned.body),lambda n,d:(Op('elementwise',n.source.node_id),),
                   domain=root_domain(ctx))
    participants=summarize_participants(root)
    return collect_sync_facts(participants),participants


@pytest.mark.parametrize('name,decl_count,waits,commits',[
    ('gemm',2,2,1),('gqa',5,12,8)])
def test_frozen_example_sync_inventory(name,decl_count,waits,commits):
    result,_=frozen_inventory(name)
    # Only addressed/group inventory is asserted, not ordinary work or closure.
    assert result.decoded,[g.reason for g in result.gaps]
    memory=[d for d in result.declarations if d.identity.kind=='mbarrier']
    assert len(memory)==decl_count
    counts=Counter(e.kind for e in result.effects)
    assert counts['wait']==waits and counts['commit']==commits
    assert all(e.owner_ids for e in result.effects if e.origin=='tile_implicit')
