"""Source release relations are not yet hardware generation certificates."""
import pytest
pytest.importorskip('tilelang')
from tilelang import tvm
from tilesight_for_tilelang.semantics.dependencies.sync_streams import rank_sync_streams
from tilesight_for_tilelang.semantics.dependencies.sync_cohorts import build_cohort_candidates
from tilesight_for_tilelang.semantics.dependencies.named_sources import (
    extract_named_sources, _constant_distance)
from test_sync_facts import call, collect, frozen_inventory
from test_sync_streams import evaluate
from test_recursive_kernel_context import binding
from test_recursive_scalar_state import loop

t = tvm.tirx


def sync(number=1, count=64):
    return t.Evaluate(call('tirx.tvm_storage_sync', t.StringImm('shared'), number, count))


def arrive(number=1, count=64):
    return t.Evaluate(call('tl.named_barrier_arrive', number, count))


def result(stmt):
    inv, participants = collect(stmt)
    return extract_named_sources(build_cohort_candidates(rank_sync_streams(inv, participants)))


def at(row, expr, q, **bindings):
    return evaluate(t.stmt_functor.substitute(expr, {row.ordinal:t.IntImm('int64',q)}), **bindings)


def alternating(rounds=4, start=0, blocking_tail=False):
    tx=t.Var('tx','int32'); k=t.Var('k','int32'); j=t.Var('j','int32')
    left=loop(k,rounds,t.SeqStmt([sync(1),arrive(2)]),start=start)
    last=sync(1) if blocking_tail else arrive(1)
    right=t.SeqStmt([arrive(1),loop(j,rounds,t.SeqStmt([sync(2),last]),start=start)])
    return binding(tx,'threadIdx.x',64,t.IfThenElse(tx<32,left,right))


@pytest.mark.parametrize('rounds',[1,4,10**9])
def test_blocking_loop_precedes_next_arrival_not_its_own(rounds):
    tx=t.Var('tx','int32');k=t.Var('k','int32')
    output=result(binding(tx,'threadIdx.x',64,loop(k,rounds,sync())))
    assert not output.gaps
    assert len(output.blocking)==1
    assert len(output.relations)==int(rounds>1)
    if rounds>1:
        edge,=output.relations
        assert edge.source is edge.target and edge.distance==1
        assert at(edge,edge.domain,0)==0
        assert at(edge,edge.domain,rounds-1)==1
        assert at(edge,edge.source_generation,rounds-1)==rounds-2


@pytest.mark.parametrize('start',[-4,0,7])
def test_alternating_prime_and_pending_nonblocking_tail(start):
    output=result(alternating(start=start))
    assert not output.gaps,[g.reason for g in output.gaps]
    pairs={(e.source_cohort.identity.named_id,e.target_cohort.identity.named_id,e.distance)
           for e in output.relations}
    assert pairs=={(1,1,1),(1,2,0),(2,1,1),(2,2,1)}
    assert len(output.relations)==4 and len(output.blocking)==2
    tail=next(e for e in output.relations if e.source_cohort.identity.named_id==2
              and e.target_cohort.identity.named_id==1)
    assert at(tail,tail.domain,4)==1 and at(tail,tail.source_generation,4)==3
    assert at(tail,tail.count_supported,4)==1
    c=tail.target_cohort
    assert evaluate(t.stmt_functor.substitute(c.pending,{c.ordinal:t.IntImm('int64',4)}))==1
    assert output.candidates.streams.inventory.root is not None


def test_pending_blocking_endpoint_and_its_successor_are_not_dropped():
    tx=t.Var('tx','int32');k=t.Var('k','int32');j=t.Var('j','int32')
    left=loop(k,2,sync(1))
    right=t.SeqStmt([loop(j,3,sync(1)),arrive(2,count=32)])
    output=result(binding(tx,'threadIdx.x',64,t.IfThenElse(tx<32,left,right)))
    reasons={g.reason for g in output.gaps}
    assert 'named_blocking_release_outside_count_support' in reasons
    assert 'named_prior_release_outside_count_support' in reasons
    edge,= [e for e in output.relations if e.target_cohort.identity.named_id==2]
    assert at(edge,edge.domain,0)==1 and at(edge,edge.count_supported,0)==0
    assert any(f is edge.target for f in output.unresolved)
    endpoints=[b for b in output.blocking if at(b,b.domain,2)]
    assert len(endpoints)==1 and at(endpoints[0],endpoints[0].count_supported,2)==0


def test_interleaved_nonblocking_arrivals_use_release_inverse_not_rank_minus_one():
    tx=t.Var('tx','int32')
    body=t.SeqStmt([sync(),arrive(),arrive(),sync(),arrive(),arrive(2)])
    output=result(binding(tx,'threadIdx.x',64,body))
    edge,=[e for e in output.relations if e.target_cohort.identity.named_id==2]
    assert at(edge,edge.source_generation,0)==3
    assert at(edge,edge.domain,0)==1
    assert edge.distance is None  # Future ordinal relative to this different ID.
    assert any(f is edge.target for f in output.unresolved)


def test_all_prior_named_releases_are_retained_not_only_latest_id():
    tx=t.Var('tx','int32')
    output=result(binding(tx,'threadIdx.x',64,t.SeqStmt([sync(1),sync(2),arrive(3)])))
    assert not output.gaps
    edges=[e for e in output.relations if e.target_cohort.identity.named_id==3]
    assert {e.source_cohort.identity.named_id for e in edges}=={1,2}
    assert all(e.distance==0 for e in edges)


def test_coherent_branch_pieces_keep_shared_coordinate_predicates():
    tx=t.Var('tx','int32');bid=t.Var('bid','int32')
    body=t.SeqStmt([t.IfThenElse(bid<2,sync(1),sync(2)),arrive(3)])
    output=result(binding(bid,'blockIdx.x',4,binding(tx,'threadIdx.x',64,body)))
    assert not output.gaps,[g.reason for g in output.gaps]
    edges=[e for e in output.relations if e.target_cohort.identity.named_id==3]
    assert len(edges)==2
    for b in range(4):
        active=[e.source_cohort.identity.named_id for e in edges if at(e,e.domain,0,bid=b)]
        assert active==[1 if b<2 else 2]


def test_uncounted_prior_release_does_not_make_successor_an_initial_seed():
    tx=t.Var('tx','int32')
    first=t.IfThenElse(tx<32,sync(1,64),sync(1,32))
    output=result(binding(tx,'threadIdx.x',64,t.SeqStmt([first,arrive(2)])))
    assert any(g.reason=='named_prior_release_cohort_not_interpreted' for g in output.gaps)
    targets=[f for s in output.candidates.streams.summaries for f in s.families
             if f.effect.identity.named_id==2]
    assert targets and all(any(f is u for u in output.unresolved) for f in targets)


@pytest.mark.parametrize('point',[1,5,31])
def test_guarded_singleton_distance_uses_source_image_not_sampling(point):
    from types import SimpleNamespace
    from test_conditional_domains import domain_for
    q=t.Var('q','int64');domain=domain_for(q,extent=64)
    frame=SimpleNamespace(q=q,context=domain.expression_context,
                          parameters=lambda:(),view=SimpleNamespace(image=t.const(True,'bool')))
    guard=t.Cast('int64',t.Cast('int32',q))==point
    assert _constant_distance(frame,t.IntImm('int64',0),guard)==point
    assert _constant_distance(frame,t.IntImm('int64',0),q<=point) is None


def test_affine_normalization_cannot_cancel_wrapped_intermediates():
    from types import SimpleNamespace
    from test_conditional_domains import domain_for
    q=t.Var('q','int64');domain=domain_for(q,extent=64)
    frame=SimpleNamespace(q=q,context=domain.expression_context,
                          parameters=lambda:(),view=SimpleNamespace(image=t.const(True,'bool')))
    wrapped=t.Cast('int8',q+128)
    generation=q+t.Cast('int64',wrapped-wrapped)-1
    assert _constant_distance(frame,generation,q>0) is None
    safe=q+t.Cast('int64',t.Cast('int8',q))-q-1
    assert _constant_distance(frame,safe,q>0)==1


def test_source_relations_keep_independent_protocol_when_other_counts_unknown():
    tx=t.Var('tx','int32');k=t.Var('k','int32')
    bad=t.IfThenElse(tx<32,sync(1,64),sync(1,32))
    # The valid component precedes the uncounted release: no dependency on it.
    output=result(binding(tx,'threadIdx.x',64,t.SeqStmt([loop(k,4,sync(2)),bad])))
    edges=[e for e in output.relations if e.target_cohort.identity.named_id==2]
    assert edges and all(e.distance==1 for e in edges)
    assert all(not any(e.target is f for f in output.unresolved) for e in edges)


@pytest.mark.parametrize('name',['gemm','gqa','gelu','sum'])
def test_frozen_inventory_is_preserved_and_only_gqa_has_named_relations(name):
    inv,participants=frozen_inventory(name)
    candidates=build_cohort_candidates(rank_sync_streams(inv,participants))
    output=extract_named_sources(candidates)
    assert output.candidates is candidates and output.candidates.streams.inventory is inv
    assert not output.gaps,[g.reason for g in output.gaps]
    if name!='gqa':
        assert not output.relations and not output.blocking
        return
    assert len(output.blocking)==4
    pairs={(e.source_cohort.identity.named_id,e.target_cohort.identity.named_id,e.distance)
           for e in output.relations}
    assert pairs=={(1,1,1),(1,2,0),(2,1,1),(2,2,1)}
    tail=[e for e in output.relations if e.source_cohort.identity.named_id==2
          and e.target_cohort.identity.named_id==1 and at(e,e.domain,64,bx=0,by=0,bz=0)]
    assert len(tail)==1 and at(tail[0],tail[0].source_generation,64)==63
    assert at(tail[0],tail[0].count_supported,64)==1
