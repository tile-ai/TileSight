"""Stream ordinals follow the recursive tree, never inventory list ordering."""
from dataclasses import replace

import pytest
pytest.importorskip('tilelang')
from tilelang import tvm
from tilesight_for_tilelang.semantics.dependencies.sync_streams import rank_sync_streams
from test_sync_facts import barrier,block,call,copy,collect,frozen_inventory
from test_recursive_kernel_context import binding
from test_recursive_scalar_state import loop

t=tvm.tirx


def arrive(b,index=0):
    return t.Evaluate(call('tirx.ptx_arrive_barrier',b[index]))


def ranked(buffers,stmt,threads=128):
    tx=t.Var('tx','int32')
    inventory,participants=collect(block(buffers,binding(tx,'threadIdx.x',threads,stmt)))
    return rank_sync_streams(inventory,participants)


def evaluate(value,**bindings):
    if type(value) is int:return value
    variables=[]
    t.stmt_functor.post_order_visit(value,lambda v:variables.append(v) if isinstance(v,t.Var) else None)
    mapped={v:t.IntImm(v.dtype,bindings[str(v.name)]) for v in variables if str(v.name) in bindings}
    return int(tvm.arith.Analyzer().simplify(t.stmt_functor.substitute(value,mapped)))


def rows(result):
    assert result.complete,([g.reason for g in result.gaps],
        [[g.reason for g in s.gaps] for s in result.summaries])
    return result.summaries[0].families


def test_two_arrivals_per_iteration_and_inventory_order_independence():
    b=barrier(slots=1);k=t.Var('k','int32')
    result=ranked([b],loop(k,8,t.SeqStmt([arrive(b),arrive(b)])))
    a,c=rows(result)
    assert [evaluate(a.rank,k=i) for i in range(8)]==list(range(0,16,2))
    assert [evaluate(c.rank,k=i) for i in range(8)]==list(range(1,16,2))
    reverse=rank_sync_streams(replace(result.inventory,effects=tuple(reversed(result.inventory.effects))),
                              result.participants)
    assert [evaluate(f.rank,k=4) for f in rows(reverse)]==[8,9]
    assert evaluate(result.summaries[0].totals[0].value)==16


def test_prologue_loop_epilogue_share_a_stream():
    b=barrier(slots=1);k=t.Var('k','int32')
    result=ranked([b],t.SeqStmt([arrive(b),loop(k,7,arrive(b),start=4),arrive(b)]))
    a,m,z=rows(result)
    assert evaluate(a.rank)==0
    assert [evaluate(m.rank,k=i) for i in range(4,11)]==list(range(1,8))
    assert evaluate(z.rank)==8


def test_ring_slots_have_independent_ranks_not_parity_numbers():
    b=barrier(slots=3);k=t.Var('k','int32')
    result=ranked([b],loop(k,128,arrive(b,k%3)))
    for f in rows(result):
        for i in range(f.slot,128,3):assert evaluate(f.rank,k=i)==i//3
    assert [evaluate(c.value) for c in result.summaries[0].totals]==[43,43,42]


@pytest.mark.parametrize('has_else',[False,True])
def test_disjoint_iteration_domains_use_clamped_prefix(has_else):
    b=barrier(slots=1);k=t.Var('k','int32')
    first=t.IfThenElse(k<3,arrive(b),arrive(b) if has_else else None)
    result=ranked([b],loop(k,8,t.SeqStmt([first,arrive(b)])))
    family=rows(result)[-1]
    expected=[2*i+1 if has_else or i<3 else i+3 for i in range(8)]
    assert [evaluate(family.rank,k=i) for i in range(8)]==expected
    assert evaluate(result.summaries[0].totals[0].value)==(16 if has_else else 11)


@pytest.mark.parametrize('slot_axis',['outer','inner'])
def test_nested_loops_keep_lexicographic_event_order(slot_axis):
    b=barrier(slots=2);i=t.Var('i','int32');j=t.Var('j','int32')
    expr=i%2 if slot_axis=='outer' else j%2
    result=ranked([b],loop(i,4,loop(j,3,arrive(b,expr),start=2),start=1))
    counts={0:0,1:0}
    by_slot={f.slot:f for f in rows(result)}
    for x in range(1,5):
        for y in range(2,5):
            slot=(x if slot_axis=='outer' else y)%2
            assert evaluate(by_slot[slot].rank,i=x,j=y)==counts[slot]
            counts[slot]+=1
    assert {c.slot:evaluate(c.value) for c in result.summaries[0].totals}==counts


def test_external_coherent_branch_is_indicator_not_sum():
    b=barrier(slots=1);bid=t.Var('bid','int32');tx=t.Var('tx','int32');k=t.Var('k','int32')
    body=t.SeqStmt([t.IfThenElse(bid<2,loop(k,3,arrive(b)),loop(k,5,arrive(b))),arrive(b)])
    inventory,participants=collect(block([b],binding(bid,'blockIdx.x',4,
        binding(tx,'threadIdx.x',128,body))))
    result=rank_sync_streams(inventory,participants)
    last=rows(result)[-1]
    assert [evaluate(last.rank,bid=i) for i in range(4)]==[3,3,5,5]
    assert [evaluate(result.summaries[0].totals[0].value,bid=i) for i in range(4)]==[4,4,6,6]


def test_role_branches_do_not_order_each_other_and_common_tail_keeps_ranks():
    b=barrier(slots=1);tx=t.Var('tx','int32');k=t.Var('k','int32')
    body=t.SeqStmt([t.IfThenElse(tx<64,loop(k,3,arrive(b)),loop(k,5,arrive(b))),arrive(b)])
    inventory,participants=collect(block([b],binding(tx,'threadIdx.x',128,body)))
    result=rank_sync_streams(inventory,participants)
    assert result.complete and len(result.summaries)==2
    assert [evaluate(s.families[-1].rank) for s in result.summaries]==[3,5]
    assert result.summaries[0].families[-1].effect is result.summaries[1].families[-1].effect


def test_transactions_reference_one_original_obligation_across_cells():
    b=barrier(slots=1);tx=t.Var('tx','int32')
    body=t.SeqStmt([t.Evaluate(copy(b,leader=128)),arrive(b),
        t.IfThenElse(tx<64,t.Evaluate(0),None)])
    inventory,participants=collect(block([b],binding(tx,'threadIdx.x',128,body)))
    result=rank_sync_streams(inventory,participants)
    assert result.complete and len(result.summaries)==2
    refs=[f for s in result.summaries for f in s.families if f.effect.kind=='transaction_complete']
    assert len(refs)==2 and refs[0].effect is refs[1].effect
    assert all(evaluate(f.rank)==0 and not f.advances for f in refs)
    assert [evaluate(s.totals[0].value) for s in result.summaries]==[1,1]


def test_named_sync_and_nonblocking_arrive_use_one_stream():
    result=ranked([],t.SeqStmt([
        t.Evaluate(call('tl.named_barrier_arrive',1,256)),
        t.Evaluate(call('tirx.tvm_storage_sync',t.StringImm('shared'),1,256)),
        t.Evaluate(call('tl.named_barrier_arrive',1,256))]))
    assert [evaluate(f.rank) for f in rows(result)]==[0,1,2]
    assert {f.channel for f in rows(result)}=={'arrival'}


def test_unranked_elected_arrival_keeps_incomplete_summary():
    b=barrier(slots=1)
    result=ranked([b],t.SeqStmt([t.Evaluate(copy(b,arrive=1)),arrive(b)]))
    assert not result.complete
    assert any(g.reason=='elected_arrival_stream_not_interpreted' for s in result.summaries for g in s.gaps)
    assert any(e.kind=='arrive' and e.origin=='tile_implicit' for e in result.inventory.effects)


def test_missing_physical_cells_is_not_empty_success():
    b=barrier(slots=1);result=ranked([b],arrive(b))
    empty=rank_sync_streams(result.inventory,replace(result.participants,cells=()))
    assert not empty.complete and empty.gaps


def test_no_thread_binding_and_parallel_element_do_not_rank_as_one_event():
    b=barrier(slots=1)
    inv,part=collect(block([b],arrive(b)))
    assert not rank_sync_streams(inv,part).complete
    k=t.Var('k','int32')
    result=ranked([b],loop(k,4,arrive(b),kind=t.ForKind.PARALLEL))
    assert not result.complete
    assert any(g.reason=='sync_element_axis_unranked' for s in result.summaries for g in s.gaps)


def test_distinct_arrays_and_identically_named_loop_vars_do_not_alias():
    a=barrier('bar',1);b=barrier('bar',1);i=t.Var('k','int32');j=t.Var('k','int32')
    result=ranked([a,b],t.SeqStmt([loop(i,3,arrive(a)),loop(j,4,arrive(b))]))
    first,last=rows(result)
    assert first.effect.identity is not last.effect.identity
    for f,var in ((first,i),(last,j)):
        for n in range(3):
            value=t.stmt_functor.substitute(f.rank,{var:t.IntImm('int32',n)})
            assert int(tvm.arith.Analyzer().simplify(value))==n


def test_frozen_gemm_three_slot_streams_are_ranked_without_unrolling():
    inv,part=frozen_inventory('gemm')
    result=rank_sync_streams(inv,part)
    assert result.complete,([g.reason for g in result.gaps],
                           [[g.reason for g in s.gaps] for s in result.summaries])
    names={id(d.identity):str(d.buffer.name) for d in inv.declarations if d.buffer is not None}
    found=[]
    for stream in result.summaries:
        for count in stream.totals:
            found.append((names[id(count.identity)],count.channel,count.slot,evaluate(count.value)))
        for f in stream.families:
            if f.advances and f.visit is not None:
                for n in range(f.slot,128,3):
                    value=t.stmt_functor.substitute(f.rank,{f.visit.axis.variable:t.IntImm('int32',n)})
                    assert int(tvm.arith.Analyzer().simplify(value))==n//3
    assert sorted(v for _,channel,_,v in found if channel=='arrival')==[42,42,43,43,43,43]
    assert sorted(v for _,channel,_,v in found if channel=='wait')==[42,42,43,43,43,43]


def test_frozen_gqa_named_initial_and_tail_arrivals_are_preserved():
    inv,part=frozen_inventory('gqa')
    result=rank_sync_streams(inv,part)
    assert result.complete,([g.reason for g in result.gaps],
                           [[g.reason for g in s.gaps] for s in result.summaries])
    counts={}
    for stream in result.summaries:
        begin=stream.participants.intervals[0][0]
        for count in stream.totals:
            if count.identity.kind=='named':
                counts[(begin,count.identity.named_id)]=evaluate(count.value)
    assert counts=={(0,1):64,(0,2):64,(128,1):65,(128,2):64}
    for stream in result.summaries:
        for count in stream.totals:
            if count.identity.kind=='mbarrier':
                assert evaluate(count.value) in (1,32)


@pytest.mark.parametrize('name',['gelu','sum'])
def test_frozen_non_ws_examples_do_not_acquire_barrier_streams(name):
    inv,part=frozen_inventory(name)
    result=rank_sync_streams(inv,part)
    assert not any(s.families for s in result.summaries)


def test_empty_loop_has_no_families_and_large_count_stays_symbolic():
    b=barrier(slots=1);k=t.Var('k','int32')
    empty=ranked([b],loop(k,0,arrive(b)))
    assert empty.complete and not any(s.families for s in empty.summaries)
    large=ranked([b],loop(k,1000000000,arrive(b)))
    assert len(rows(large))==1 and evaluate(large.summaries[0].totals[0].value)==1000000000


def test_derived_total_overflow_is_retained_as_gap():
    b=barrier(slots=1);i=t.Var('i','int64');j=t.Var('j','int64')
    result=ranked([b],loop(i,4000000000,loop(j,4000000000,arrive(b))))
    assert not result.complete
    assert any('int64' in g.reason for s in result.summaries for g in s.gaps)



def test_slot_selector_does_not_create_additional_rounds():
    b=barrier(slots=2);k=t.Var('k','int32');s=t.Var('slot','int32')
    body=loop(s,2,t.IfThenElse(s==k%2,arrive(b,s),None))
    result=ranked([b],loop(k,9,body))
    assert len(rows(result))==2
    for f in rows(result):
        for i in range(f.slot,9,2):assert evaluate(f.rank,k=i)==i//2
    assert sorted(evaluate(c.value) for c in result.summaries[0].totals)==[4,5]


def test_interval_union_and_missing_else_preserve_stream_rank():
    b=barrier(slots=1);k=t.Var('k','int32')
    result=ranked([b],loop(k,8,t.IfThenElse(k!=2,arrive(b),None)))
    a,z=rows(result)
    assert [evaluate(a.rank,k=i) for i in range(2)]==[0,1]
    assert [evaluate(z.rank,k=i) for i in range(3,8)]==[2,3,4,5,6]
    assert evaluate(result.summaries[0].totals[0].value)==7


def test_mixed_thread_iteration_branch_and_same_channel_sibling_loops():
    b=barrier(slots=1);tx=t.Var('tx','int32');k=t.Var('k','int32');other=t.Var('k','int32')
    body=t.SeqStmt([loop(k,8,t.IfThenElse(t.And(tx<64,k<3),arrive(b),None)),
                   loop(other,4,arrive(b))])
    inv,part=collect(block([b],binding(tx,'threadIdx.x',128,body)))
    result=rank_sync_streams(inv,part)
    assert result.complete
    for stream,offset in zip(result.summaries,(3,0)):
        last=stream.families[-1]
        assert [int(tvm.arith.Analyzer().simplify(t.stmt_functor.substitute(last.rank,
            {other:t.IntImm('int32',i)}))) for i in range(4)]==list(range(offset,offset+4))


def test_unknown_root_effect_preserves_gap_even_with_later_known_arrival():
    b=barrier(slots=1)
    result=ranked([b],t.SeqStmt([t.Evaluate(t.call_extern('int32','unknown_sync')),arrive(b)]))
    assert not result.complete and result.inventory.gaps
    assert any(f.effect.kind=='arrive' for s in result.summaries for f in s.families)


def test_same_thread_tree_with_different_inventory_is_not_silently_combined():
    b=barrier(slots=1)
    first=ranked([b],arrive(b));second=ranked([b],arrive(b))
    with pytest.raises(ValueError,match='share identity'):
        rank_sync_streams(first.inventory,second.participants)


def test_zero_elected_issuer_has_no_transaction_obligation_or_cursor_advance():
    b=barrier(slots=1);tx=t.Var('tx','int32')
    body=t.IfThenElse(t.And(tx>=33,tx<64),
        t.SeqStmt([t.Evaluate(copy(b,leader=128)),arrive(b)]),None)
    inv,part=collect(block([b],binding(tx,'threadIdx.x',128,body)))
    result=rank_sync_streams(inv,part)
    assert result.complete
    assert any(e.kind=='transaction_complete' for e in inv.effects)
    families=[f for s in result.summaries for f in s.families]
    assert len(families)==1 and families[0].effect.kind=='arrive'
    assert evaluate(families[0].rank)==0
