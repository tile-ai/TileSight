"""Named source progression, not async completion or GPU liveness."""
import random
import pytest
pytest.importorskip('tilelang')
from tilelang import tvm
from tilesight_for_tilelang.semantics.dependencies.named_generations import resolve_named_generations
from tilesight_for_tilelang.semantics.dependencies.named_sources import extract_named_sources
from tilesight_for_tilelang.semantics.dependencies.sync_streams import rank_sync_streams
from tilesight_for_tilelang.semantics.dependencies.sync_cohorts import build_cohort_candidates
from test_named_sources import sync,arrive,alternating,result as source_result
from test_sync_facts import frozen_inventory
from test_sync_streams import evaluate
from test_recursive_kernel_context import binding
from test_recursive_scalar_state import loop

t=tvm.tirx


def result(stmt):
    return resolve_named_generations(source_result(stmt))


@pytest.mark.parametrize('rounds',[1,4,10**9])
def test_blocking_all_participants_progress_without_expanding_rounds(rounds):
    tx=t.Var('tx','int32');k=t.Var('k','int32')
    output=result(binding(tx,'threadIdx.x',64,loop(k,rounds,sync())))
    assert not output.gaps,[g.reason for g in output.gaps]
    assert len(output.certificates)==1 and len(output.assignments)==1
    assert len(output.certificates[0].witnesses)==1
    assert not output.assignments[0].cohort.generation_established


@pytest.mark.parametrize('start',[-5,0,7])
def test_alternating_feedback_closes_pending_nonblocking_tail(start):
    output=result(alternating(rounds=4,start=start))
    assert not output.gaps,[g.reason for g in output.gaps]
    assert len(output.certificates)==1 and len(output.certificates[0].cohorts)==2
    assert len(output.assignments)==5
    assert all(a.basis=='named_source_progression' for a in output.assignments)


def test_repeated_nonblocking_arrivals_do_not_invent_completion_feedback():
    tx=t.Var('tx','int32');k=t.Var('k','int32')
    output=result(binding(tx,'threadIdx.x',64,loop(k,4,arrive())))
    assert not output.certificates and output.unassociated
    assert {g.reason for g in output.gaps}=={'named_next_arrival_without_prior_completion'}


def test_one_good_contributor_does_not_certify_uncontrolled_peer():
    tx=t.Var('tx','int32');k=t.Var('k','int32');j=t.Var('j','int32')
    output=result(binding(tx,'threadIdx.x',64,t.IfThenElse(tx<32,
        loop(k,4,sync()),loop(j,4,arrive()))))
    assert not output.certificates and len(output.unassociated)==2


def test_missing_prime_cross_role_cycle_is_not_erased_by_disjoint_thread_cells():
    tx=t.Var('tx','int32');k=t.Var('k','int32');j=t.Var('j','int32')
    output=result(binding(tx,'threadIdx.x',64,t.IfThenElse(tx<32,
        loop(k,4,t.SeqStmt([sync(1),arrive(2)])),
        loop(j,4,t.SeqStmt([sync(2),arrive(1)])))))
    assert not output.certificates
    assert any(g.reason=='named_initial_or_interior_cycle' for g in output.gaps)


def test_coherent_mutually_exclusive_orders_are_not_a_cross_role_cycle():
    tx=t.Var('tx','int32');bid=t.Var('bid','int32');k=t.Var('k','int32')
    body=t.IfThenElse(bid<2,t.SeqStmt([sync(1),sync(2)]),t.SeqStmt([sync(2),sync(1)]))
    output=result(binding(bid,'blockIdx.x',4,binding(tx,'threadIdx.x',64,loop(k,4,body))))
    assert not output.gaps,[g.reason for g in output.gaps]
    assert output.assignments


@pytest.mark.parametrize('participants',[3,4])
def test_longer_feedback_ring_uses_finite_cohort_shift_paths(participants):
    tx=t.Var('tx','int32');branches=[]
    for role in range(participants):
        k=t.Var('k','int32')  # Distinct axes deliberately share a printed name.
        next_id=(role+1)%participants+1
        body=loop(k,5,t.SeqStmt([sync(role+1),arrive(next_id)]))
        if role==participants-1:body=t.SeqStmt([arrive(1),body])
        branches.append(body)
    body=branches[-1]
    for role in reversed(range(participants-1)):
        body=t.IfThenElse(tx<(role+1)*32,branches[role],body)
    output=result(binding(tx,'threadIdx.x',participants*32,body))
    assert not output.gaps,[g.reason for g in output.gaps]
    assert len(output.certificates)==1
    assert len(output.certificates[0].cohorts)==participants
    assert len(output.assignments)==participants*2+1


def test_feedback_shift_does_not_borrow_a_missing_final_completion():
    tx=t.Var('tx','int32');k=t.Var('k','int32');j=t.Var('j','int32')
    # C2 has only three full generations. The other participant's fourth
    # blocking C2 cannot release; its following C1 cannot use C2(3).
    left=loop(k,3,t.SeqStmt([sync(1),arrive(2)]))
    right=t.SeqStmt([arrive(1),loop(j,4,t.SeqStmt([sync(2),arrive(1)]))])
    output=result(binding(tx,'threadIdx.x',64,t.IfThenElse(tx<32,left,right)))
    assert not output.certificates and output.unassociated
    assert any(g.reason=='named_prior_release_outside_count_support' for g in output.sources.gaps)


def test_nonblocking_component_does_not_borrow_an_unclosed_aligned_completion():
    tx=t.Var('tx','int32');k=t.Var('k','int32');j=t.Var('j','int32')
    # Counts align, but one C1 participant can run ahead without feedback.
    # C2's good local waits must not turn C1 into an externally satisfied node.
    left=loop(k,4,t.SeqStmt([sync(1),sync(2)]))
    right=loop(j,4,t.SeqStmt([arrive(1),arrive(2)]))
    output=result(binding(tx,'threadIdx.x',64,t.IfThenElse(tx<32,left,right)))
    assert not output.certificates and len(output.unassociated)==4


def test_pending_blocking_tail_is_not_certified_as_nonblocking_tail():
    output=result(alternating(blocking_tail=True))
    assert output.unassociated and not output.certificates
    assert any(g.reason=='named_blocking_release_outside_count_support' for g in output.sources.gaps)


def test_invalid_borrowed_cohort_does_not_invalidate_independent_prefix():
    tx=t.Var('tx','int32');k=t.Var('k','int32');j=t.Var('j','int32')
    # Independent barrier 3 is valid. Barrier 1 starts with too many participants
    # for target 32, and barrier 2 subsequently depends on its release.
    bad=t.IfThenElse(tx<32,loop(k,3,t.SeqStmt([sync(1,32),arrive(2)])),
                    loop(j,3,t.SeqStmt([sync(1,32),sync(2)])))
    output=result(binding(tx,'threadIdx.x',64,t.SeqStmt([sync(3),bad])))
    assert output.assignments
    assert {a.cohort.identity.named_id for a in output.assignments}=={3}
    assert {f.effect.identity.named_id for f in output.unassociated}=={1,2}


@pytest.mark.parametrize('name',['gemm','gqa','gelu','sum'])
def test_frozen_named_components(name):
    inv,p=frozen_inventory(name)
    sources=extract_named_sources(build_cohort_candidates(rank_sync_streams(inv,p)))
    output=resolve_named_generations(sources)
    assert not output.gaps,[g.reason for g in output.gaps]
    assert output.sources.candidates.streams.inventory is inv
    if name!='gqa':
        assert not output.certificates and not output.assignments
        return
    assert len(output.certificates)==1 and len(output.certificates[0].cohorts)==2
    assert len(output.assignments)==9
    assert len(output.sources.blocking)==4
    assert all(not c.generation_established for c in output.certificates[0].cohorts)


def execute_named(programs, target, seed):
    """Independent physical-generation/count executor; no symbolic parser data."""
    rng=random.Random(seed)
    pcs=[0]*len(programs); blocked={}; counts={}; generations={}; observed=[]
    while blocked or any(pc<len(programs[i]) for i,pc in enumerate(pcs)):
        ready=[i for i,pc in enumerate(pcs) if pc<len(programs[i]) and i not in blocked]
        assert ready,'physical protocol cannot progress'
        participant=rng.choice(ready)
        number,wait,coordinate=programs[participant][pcs[participant]]
        generation=generations.get(number,0)
        observed.append((participant,number,generation,coordinate))
        pcs[participant]+=1
        counts[number]=counts.get(number,0)+32
        if wait:blocked[participant]=(number,generation)
        assert counts[number]<=target[number]
        if counts[number]==target[number]:
            counts[number]=0;generations[number]=generation+1
            blocked={p:b for p,b in blocked.items() if b!=(number,generation)}
    return observed,counts,generations


@pytest.mark.parametrize('seed',range(8))
def test_random_physical_named_execution_matches_symbolic_assignments(seed):
    rounds=2+seed;start=seed-4
    output=result(alternating(rounds=rounds,start=start))
    assert not output.gaps,[g.reason for g in output.gaps]
    left=[event for k in range(start,start+rounds) for event in [(1,True,k),(2,False,k)]]
    right=[(1,False,None)]+[event for j in range(start,start+rounds)
                           for event in [(2,True,j),(1,False,j)]]
    observed,counts,generations=execute_named([left,right],{1:64,2:64},seed)
    for participant,number,generation,coordinate in observed:
        matches=[]
        for assignment in output.assignments:
            if assignment.cohort.identity.named_id!=number:continue
            if assignment.family.participants.intervals[0][0]//32!=participant:continue
            temporal=[a for a in assignment.family.domain.axes if a.execution=='temporal']
            if bool(temporal)!=(coordinate is not None):continue
            matches.append(evaluate(assignment.generation,k=coordinate or 0,j=coordinate or 0))
        assert matches==[generation]
    assert generations=={1:rounds,2:rounds} and counts=={1:32,2:0}
