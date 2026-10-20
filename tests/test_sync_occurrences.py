"""Source occurrence channels do not assign named hardware generations."""
import pytest
pytest.importorskip('tilelang')
from tilelang import tvm
from tilesight_for_tilelang.semantics.dependencies.sync_streams import rank_sync_streams
from tilesight_for_tilelang.semantics.dependencies.sync_cohorts import build_cohort_candidates
from tilesight_for_tilelang.semantics.dependencies.sync_occurrences import _Index, _project
from test_sync_facts import call, collect, frozen_inventory
from test_sync_streams import evaluate
from test_recursive_kernel_context import binding
from test_recursive_scalar_state import loop

t=tvm.tirx


@pytest.mark.parametrize('prime',[0,1,2])
def test_named_release_inverse_is_not_arrival_inverse(prime):
    tx=t.Var('tx','int32');k=t.Var('k','int32')
    arrive=lambda:t.Evaluate(call('tl.named_barrier_arrive',1,32))
    sync=t.Evaluate(call('tirx.tvm_storage_sync',t.StringImm('shared'),1,32))
    body=loop(k,4,sync)
    if prime:body=t.SeqStmt([arrive() for _ in range(prime)]+[body])
    inv,p=collect(binding(tx,'threadIdx.x',32,body))
    candidates=build_cohort_candidates(rank_sync_streams(inv,p));index=_Index(candidates)
    cohort,=candidates.cohorts;summary,=index.streams.summaries
    family,=index.rows(summary,cohort,'release')
    arrival=index.frame(summary,family,'arrival');release=index.frame(summary,family,'release')
    assert arrival is not release
    assert index.frame(summary,family) is arrival
    assert index.frame(summary,family,'release') is release
    for q in range(4):
        piece=(release,t.IntImm('int64',q),t.const(True,'bool'))
        assert evaluate(_project(piece,family.rank))==q+prime
    assert all(f.effect.kind=='arrive_wait' for f in index.rows(summary,cohort,'release'))


def test_latest_named_release_is_projected_to_its_own_arrival_rank():
    tx=t.Var('tx','int32');k=t.Var('k','int32')
    prime=t.Evaluate(call('tl.named_barrier_arrive',1,32))
    sync=t.Evaluate(call('tirx.tvm_storage_sync',t.StringImm('shared'),1,32))
    inv,p=collect(binding(tx,'threadIdx.x',32,t.SeqStmt([prime,loop(k,4,sync)])))
    candidates=build_cohort_candidates(rank_sync_streams(inv,p));index=_Index(candidates)
    cohort,=candidates.cohorts;summary,=index.streams.summaries
    family,=index.rows(summary,cohort,'release');frame=index.frame(summary,family)
    before=frame.expr(frame.cursor(cohort,'release'))
    pieces=index.locate(frame,cohort,'release',before-1,before>0)
    assert len(pieces)==1
    assert frame.proves(_project(pieces[0],family.rank)==frame.q-1,pieces[0][2])


def test_frozen_named_release_frames_keep_distinct_channels():
    inv,p=frozen_inventory('gqa')
    candidates=build_cohort_candidates(rank_sync_streams(inv,p));index=_Index(candidates)
    checked=0
    for cohort in candidates.cohorts:
        if cohort.identity.kind!='named':continue
        for summary in index.streams.summaries:
            for family in index.rows(summary,cohort,'release'):
                arrival=index.frame(summary,family,'arrival')
                release=index.frame(summary,family,'release')
                assert arrival is not release
                assert not arrival.view.gaps and not release.view.gaps
                assert release.view.channel=='release'
                checked+=1
    assert checked==4
