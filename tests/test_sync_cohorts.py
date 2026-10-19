"""Cohort count agreement is not hardware generation/completion proof."""
import pytest
pytest.importorskip('tilelang')
from tilelang import tvm
from tilesight_for_tilelang.semantics.dependencies.sync_streams import rank_sync_streams
from tilesight_for_tilelang.semantics.dependencies.sync_cohorts import build_cohort_candidates
from test_sync_facts import barrier, block, call, copy, collect, frozen_inventory
from test_sync_streams import arrive, evaluate
from test_recursive_kernel_context import binding
from test_recursive_scalar_state import loop

t = tvm.tirx


def candidates(stmt):
    inv, participants = collect(stmt)
    return build_cohort_candidates(rank_sync_streams(inv, participants))


def value(cohort, expression, g, **bindings):
    substituted = t.stmt_functor.substitute(expression, {cohort.ordinal:t.IntImm('int64',g)})
    return evaluate(substituted, **bindings)


def test_loop_local_initialization_resets_ranks_but_keeps_epoch_coordinates():
    b=barrier(slots=1); tx=t.Var('tx','int32'); i=t.Var('i','int32');j=t.Var('j','int32')
    result=candidates(binding(tx,'threadIdx.x',128,
        loop(i,4,block([b],loop(j,3,arrive(b)),{b.data:[128]}))))
    assert not result.gaps
    c,=result.cohorts
    assert len(c.epoch_axes)==1 and c.epoch_axes[0].variable.same_as(i)
    f=c.contributions[0].families[0]
    for x in range(4):
        assert [evaluate(f.rank,i=x,j=y) for y in range(3)]==[0,1,2]
    assert evaluate(c.contributions[0].total)==3
    assert value(c,c.count_satisfied,2)==1 and value(c,c.support,3)==0


def test_nested_initialization_epochs_do_not_multiply_generations():
    b=barrier(slots=1);tx=t.Var('tx','int32');i=t.Var('i','int32');j=t.Var('j','int32')
    result=candidates(binding(tx,'threadIdx.x',32,
        loop(i,7,loop(j,9,block([b],arrive(b))))))
    c,=result.cohorts
    assert len(c.epoch_axes)==2 and evaluate(c.contributions[0].total)==1
    assert evaluate(c.contributions[0].families[0].rank)==0


def test_coherent_branch_declaration_keeps_initialization_domain():
    b=barrier(slots=1);tx=t.Var('tx','int32');bid=t.Var('bid','int32')
    result=candidates(binding(bid,'blockIdx.x',4,binding(tx,'threadIdx.x',32,
        t.IfThenElse(bid<2,block([b],arrive(b)),None))))
    c,=result.cohorts
    assert [value(c,c.count_satisfied,0,bid=x) for x in range(4)]==[1,1,0,0]


def test_named_prime_and_pending_tail_have_finite_support():
    tx=t.Var('tx','int32'); k=t.Var('k','int32');j=t.Var('j','int32')
    sync=t.Evaluate(call('tirx.tvm_storage_sync',t.StringImm('shared'),1,256))
    nonblock=t.Evaluate(call('tl.named_barrier_arrive',1,256))
    result=candidates(binding(tx,'threadIdx.x',256,t.IfThenElse(tx<128,
        loop(k,3,sync),t.SeqStmt([nonblock,loop(j,3,nonblock)]))))
    assert not result.gaps
    c,=result.cohorts
    assert [value(c,c.count_satisfied,g) for g in range(6)]==[1,1,1,0,0,0]
    assert [value(c,c.pending,g) for g in range(6)]==[0,0,0,1,0,0]
    waits=[a for a in result.attachments if a.kind=='named_wait_candidate']
    assert len(waits)==1
    assert value(c,waits[0].relation,2,k=2)==1
    assert not c.generation_established


def test_oversized_union_cannot_become_aligned_in_its_suffix():
    tx=t.Var('tx','int32');k=t.Var('k','int32');b=barrier(slots=1)
    stmt=block([b],binding(tx,'threadIdx.x',192,t.IfThenElse(tx<128,
        loop(k,2,arrive(b)),arrive(b))),{b.data:[128]})
    c,=candidates(stmt).cohorts
    assert value(c,c.count,1)==128
    assert value(c,c.count_satisfied,1)==0 and value(c,c.unassociated,1)==1
    assert value(c,c.pending,2)==0 and value(c,c.unassociated,2)==0


def test_symbolic_coherent_counts_keep_alignment_predicate():
    b=barrier(slots=1);tx=t.Var('tx','int32');bid=t.Var('bid','int32')
    body=t.IfThenElse(t.Or(tx<64,bid<2),arrive(b),None)
    result=candidates(block([b],binding(bid,'blockIdx.x',4,
        binding(tx,'threadIdx.x',128,body)),{b.data:[128]}))
    c,=result.cohorts
    assert [value(c,c.count_satisfied,0,bid=x) for x in range(4)]==[1,1,0,0]
    assert [value(c,c.unassociated,0,bid=x) for x in range(4)]==[0,0,1,1]


def test_no_arrivals_does_not_fabricate_empty_cohorts():
    b=barrier(slots=1);tx=t.Var('tx','int32')
    result=candidates(block([b],binding(tx,'threadIdx.x',32,
        t.Evaluate(call('tl.mbarrier_wait_parity',b[0],0)))))
    assert not result.cohorts and len(result.unassociated)==1


def test_inconsistent_named_target_is_local_gap_not_guessed():
    tx=t.Var('tx','int32')
    result=candidates(binding(tx,'threadIdx.x',128,t.IfThenElse(tx<64,
        t.Evaluate(call('tl.named_barrier_arrive',1,128)),
        t.Evaluate(call('tl.named_barrier_arrive',1,64)))))
    assert not result.cohorts and len(result.unassociated)==2
    assert 'cohort_target_not_interpreted' in [g.reason for g in result.gaps]


@pytest.mark.parametrize('partial', [False, True])
def test_omitted_shared_sync_target_uses_launch_not_branch(partial):
    tx=t.Var('tx','int32')
    sync=t.Evaluate(call('tirx.tvm_storage_sync',t.StringImm('shared')))
    body=t.IfThenElse(tx<64,sync,None) if partial else sync
    result=candidates(binding(tx,'threadIdx.x',128,body))
    assert not result.gaps
    c,=result.cohorts
    assert c.target==128
    assert value(c,c.count_satisfied,0)==int(not partial)
    assert value(c,c.unassociated,0)==int(partial)


@pytest.mark.parametrize('kind', ['named_arrive', 'named_sync', 'mbarrier'])
def test_original_target_arithmetic_is_checked_before_captured_simplification(kind):
    tx=t.Var('tx','int32');k=t.Var('k','int32');b=barrier(slots=1)
    v=t.Cast('int8',k*128)
    target=t.Cast('int32',v-v)+128
    if kind=='mbarrier':
        body=block([b],arrive(b),{b.data:[target]})
    else:
        args=(1,target) if kind=='named_arrive' else (t.StringImm('shared'),1,target)
        name='tl.named_barrier_arrive' if kind=='named_arrive' else 'tirx.tvm_storage_sync'
        body=t.Evaluate(call(name,*args))
    result=candidates(binding(tx,'threadIdx.x',128,loop(k,4,body)))
    assert not result.cohorts
    assert 'cohort_target_not_interpreted' in [g.reason for g in result.gaps]


def test_unknown_event_keeps_ordinal_diagnostics_on_the_candidate_itself():
    b=barrier(slots=1);tx=t.Var('tx','int32')
    body=t.SeqStmt([t.Evaluate(t.call_extern('int32','unknown_sync')),arrive(b)])
    result=candidates(block([b],binding(tx,'threadIdx.x',32,body)))
    c,=result.cohorts
    assert result.gaps and c.ordinal_gaps and not c.generation_established


def test_common_transaction_is_one_obligation_and_distinct_copies_stay_distinct():
    b=barrier(slots=1);tx=t.Var('tx','int32')
    body=t.SeqStmt([t.Evaluate(copy(b)),t.Evaluate(copy(b)),arrive(b),
        t.IfThenElse(tx<64,t.Evaluate(0),None)])
    result=candidates(block([b],binding(tx,'threadIdx.x',128,body),{b.data:[128]}))
    assert not result.gaps
    completions=[a for a in result.attachments if a.kind=='transaction_complete']
    assert len(completions)==2 and all(len(a.families)==2 for a in completions)
    assert completions[0].families[0].effect is not completions[1].families[0].effect
    c,=result.cohorts
    assert value(c,c.count,0)==128


def test_same_transaction_in_disjoint_cells_cannot_have_different_cursors():
    b=barrier(slots=1);tx=t.Var('tx','int32')
    body=t.SeqStmt([t.IfThenElse(tx<64,arrive(b),None),t.Evaluate(copy(b)),arrive(b)])
    result=candidates(block([b],binding(tx,'threadIdx.x',128,body),{b.data:[128]}))
    assert 'transaction_cohort_cursor_mismatch' in [g.reason for g in result.gaps]
    assert not any(a.kind=='transaction_complete' for a in result.attachments)


def test_nonblocking_overtake_is_count_candidate_not_generation_proof():
    b=barrier(slots=1);tx=t.Var('tx','int32');k=t.Var('k','int32')
    result=candidates(block([b],binding(tx,'threadIdx.x',128,t.IfThenElse(tx<64,
        loop(k,2,arrive(b)),loop(k,2,arrive(b)))),{b.data:[128]}))
    c,=result.cohorts
    assert value(c,c.count_satisfied,0)==value(c,c.count_satisfied,1)==1
    assert not c.generation_established


def test_billion_rounds_keeps_one_candidate_and_one_attachment():
    b=barrier(slots=1);tx=t.Var('tx','int32');k=t.Var('k','int32')
    result=candidates(block([b],binding(tx,'threadIdx.x',32,loop(k,10**9,arrive(b)))))
    assert len(result.cohorts)==len(result.attachments)==1
    c,=result.cohorts
    assert value(c,c.support,10**9-1)==1 and value(c,c.support,10**9)==0


@pytest.mark.parametrize('name',['gemm','gqa','gelu','sum'])
def test_frozen_protocol_candidates(name):
    inv,part=frozen_inventory(name)
    result=build_cohort_candidates(rank_sync_streams(inv,part))
    assert not result.gaps,[g.reason for g in result.gaps]
    if name in ('gelu','sum'):
        assert not result.cohorts
        return
    assert len(result.cohorts)==(6 if name=='gemm' else 11)
    assert all(not c.generation_established for c in result.cohorts)
    for c in result.cohorts:
        n=max(evaluate(x.total) for x in c.contributions)
        assert value(c,c.support,n)==0 and value(c,c.pending,n)==0
        pending=c.identity.kind=='named' and c.identity.named_id==1
        for g in range(n):
            assert value(c,c.count_satisfied,g)==int(not(pending and g==n-1))
            assert value(c,c.pending,g)==int(pending and g==n-1)
        if name=='gemm':assert n in (42,43) and c.target==128
        elif c.identity.kind=='named':assert n==(65 if pending else 64)
    assert any(f.effect.kind=='wait' for f in result.unassociated)
