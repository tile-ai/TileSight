"""Fast admission stays fast; failed admission gets a shared-ID ledger."""
import pytest
from conftest import needs_tilelang
from tilesight_for_tilelang.frontend.dependency.named_fallback import solve


def action(ref,warps,count=64):return dict(event_ref=ref,warps=warps,threshold=count)


def test_separate_source_calls_contribute_to_the_same_generation():
    result=solve([action('a',(0,)),action('b',(1,)),action('c',(0,)),action('d',(1,))])
    assert result['status']=='closed'
    assert [g['contributors'] for g in result['generations']]==[((0,'a'),(1,'b')),((0,'c'),(1,'d'))]


def test_excess_contributors_are_not_arbitrarily_partitioned():
    result=solve([action('entry',tuple(range(8)),128),action('later',(0,1,2,3),128)])
    assert result['reason']=='named_barrier_generation_ambiguous'
    assert not result['generations'] and len(result['frontier'])==8


def test_missing_credit_retains_pending_frontier():
    result=solve([action('a',(0,))])
    assert result['reason']=='named_barrier_generation_incomplete'
    assert result['frontier']==(dict(warp=0,event_ref='a',credit=32),)


@needs_tilelang
@pytest.mark.parametrize('split',[False,True])
def test_actual_ordinary_sync_fast_and_fallback(split):
    from test_frontend_s3 import api
    from test_frontend_call_effects import intrin
    from test_frontend_s5 import bind
    from tilesight_for_tilelang.frontend.dependency import analyze_dependencies
    from tilesight_for_tilelang.frontend.assembly.operations import bind as bind_operation
    tvm,t=api();tx=t.Var('tx','int32')
    sync=lambda:t.Evaluate(intrin(t,'int32','tirx.tvm_storage_sync',t.StringImm('shared'),3,64))
    # Distinct arithmetic keeps both source calls after normalization without
    # introducing unrelated cross-actor address comparisons into this test.
    branch=lambda value:t.SeqStmt([t.Evaluate(tx+value),sync()])
    body=t.IfThenElse(tx<32,branch(1),branch(2)) if split else sync()
    iv=t.IterVar(tvm.ir.Range(0,64),tx,t.IterVar.ThreadIndex,'threadIdx.x')
    module=analyze_dependencies(bind(t.AttrStmt(iv,'thread_extent',64,body)))
    plan=module.dependency_plan
    regions=[r for r in plan.regions.values() if r.events]
    assert not [q for r in regions for q in r.requirements]
    ledgers=[l for r in regions for l in r.boundary.get('named_barrier_ledgers',())]
    if split:
        assert ledgers and all(l['status']=='closed' for l in ledgers)
        arrivals=[e for r in regions for e in r.events.values()
                  if e.work_allocation.get('internal_named_arrival')]
        assert len(arrivals)==2
        for event in arrivals:
            row,issues=bind_operation(plan.model,event,())
            assert not issues and row.family=='control' and not row.quantities
        assert any('named_generation_release' in e.reasons for r in regions for e in r.constraints)
    else:
        assert not ledgers
