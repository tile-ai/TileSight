"""A masked election joins execution without publishing memory or choosing lane 0."""
import pytest
from conftest import needs_tilelang


@needs_tilelang
@pytest.mark.parametrize('ws', [False, True])
def test_full_masks_join_per_warp_and_preserve_source_facts(ws):
    from test_frontend_s3 import api
    from test_frontend_s5 import bind
    from test_frontend_call_effects import intrin
    from tilesight_for_tilelang.frontend.contracts import payload
    from tilesight_for_tilelang.frontend.dependency import analyze_dependencies
    from tilesight_for_tilelang.frontend.pipeline import validate
    tvm,t=api();tx=t.Var('tx','int32')
    out=t.decl_buffer((64,), 'int32', name='out')
    body=t.SeqStmt([
        t.IfThenElse(tx == 0,t.BufferStore(out,1,[tx]),None),
        t.IfThenElse(intrin(t,'bool','tl.tl_shuffle_elect',32),t.BufferStore(out,2,[tx]),None),
        t.Evaluate(tx+3)])
    if ws:body=t.AttrStmt(tvm.runtime.convert([64]),'kWarpSpecializationScope',0,body)
    iv=t.IterVar(tvm.ir.Range(0,64),tx,t.IterVar.ThreadIndex,'threadIdx.x')
    source=bind(t.AttrStmt(iv,'thread_extent',64,body),(out,))
    before=payload(source)
    result=analyze_dependencies(source)
    assert payload(source)==before and not validate(result)
    if ws:
        graph=next(iter(result.dependency_plan.preparations.values())).graph_analysis
        events=graph['events']
        rows=[(r['source_domain_ref'],r['target_domain_ref'],r['source_event'],r['reasons'])
              for r in graph['relations']]
    else:
        region=next(r for r in result.dependency_plan.regions.values()
                    if any(result.operations[e.operation_ref].semantics.get('thread_election') for e in r.events.values()))
        events=region.events
        rows=[(r.source,r.target,r.source_event,r.reasons) for r in region.constraints]
    elections={ref:e for ref,e in events.items()
               if result.operations[e.operation_ref].semantics.get('thread_election')}
    assert len(elections)==2
    assert {e.work_allocation['election_warp'] for e in elections.values()}=={0,1}
    arrivals=[r for r in rows if 'election_arrival' in r[3] and events[r[0]].accesses]
    assert arrivals and all(r[2]=='start' for r in arrivals)
    assert all(elections[r[1]].work_allocation['election_warp']==0 for r in arrivals)
    assert any('election_release' in r[3] and r[2]=='done' for r in rows)
    # The following full-domain operation (split into actor cells in WS)
    # consumes completion from both warp elections, not only their START.
    assert {a for a,b,phase,reasons in rows if 'election_release' in reasons
            and phase=='done' and not events[b].accesses} == set(elections)
    assert not any(a in elections and b in elections and a!=b for a,b,_,_ in rows)


def test_read_endpoint_projection_does_not_mutate_protocol_evidence():
    from tilesight_for_tilelang.frontend.dependency.endpoints import source_endpoint
    assert source_endpoint('source_read_done')==('done',('source_read_uses_whole_transfer_done',))
    assert source_endpoint('start')==('start',())
    assert source_endpoint('done')==('done',())
